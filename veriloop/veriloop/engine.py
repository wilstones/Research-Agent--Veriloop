# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""VeriLoop engine: report + references -> per-claim verdicts, through the calibrated cascade.

    engine = VeriLoop(cascade, fetcher, retriever)
    result = await engine.verify(report_markdown, [{"n": 1, "url": "https://..."}, ...])

Steps: extract cited claims (optionally decompose compound sentences into atomic claims) -> fetch each cited
page once -> split into passages -> retrieve the best passages per claim -> Tier 0 rules -> cascade.
A claim citing several sources is supported if the evidence of any source supports it; if one source supports
and another refutes, the verdict carries ``conflict=True``.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import rules as rules_mod
from .cascade import Cascade, Item, describe_decisions
from .claims import extract_claims
from .retrieval import Retriever, passages
from .types import REF, SUP, Claim, Page, Passage, Verdict

log = logging.getLogger(__name__)
Emit = Callable[[str, dict], Awaitable[None]]


@dataclass
class VerificationResult:
    verdicts: list[Verdict]
    claims: list[Claim]
    pages: dict[str, Page]
    seconds: float
    cascade: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.verdicts)

    @property
    def faithfulness(self) -> float | None:
        top = [v for v in self.verdicts]
        return sum(v.supported for v in top) / len(top) if top else None

    def summary(self) -> dict:
        labels = {l: sum(v.label == l for v in self.verdicts) for l in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")}
        pol = self.cascade.get("policy", {})
        return {
            "claims": self.n, "supported": sum(v.supported for v in self.verdicts),
            "faithfulness": round(self.faithfulness, 4) if self.faithfulness is not None else None,
            "labels": labels, "conflicts": sum(v.conflict for v in self.verdicts),
            "sources": len(self.pages), "unreadable_sources": sum(not p.readable for p in self.pages.values()),
            **describe_decisions(self.verdicts), "seconds": round(self.seconds, 2),
            "guarantee": {"alpha": pol.get("alpha"), "delta": pol.get("delta"), "certified": pol.get("certified", False),
                          "n_calibration": pol.get("n_calibration", 0), "reference": pol.get("reference", "gold")},
        }

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "verdicts": [v.to_dict() for v in self.verdicts],
                "claims": [c.to_dict() for c in self.claims],
                "sources": {u: {"status": p.status, "title": p.title, "error": p.error} for u, p in self.pages.items()},
                "cascade": self.cascade}


class VeriLoop:
    def __init__(self, cascade: Cascade, fetcher, retriever: Retriever | None = None, top_k: int = 4,
                 decomposer=None):
        self.cascade, self.fetcher = cascade, fetcher
        self.retriever = retriever or Retriever()
        self.top_k = top_k
        self.decomposer = decomposer

    async def prepare(self, claims: list[Claim], snippets: dict[str, list[str]] | None = None,
                      pages: dict[str, Page] | None = None) -> tuple[list[Item], dict[str, Page]]:
        snippets = snippets or {}
        urls = list(dict.fromkeys(u for c in claims for u in c.urls))
        if pages is None:
            pages = await self.fetcher.get_many(urls)
        all_passages: dict[str, list[str]] = {}
        for u in urls:
            p = pages.get(u)
            # two-sentence windows: the trained model saw one evidence sentence per example and reads 128 tokens,
            # so short windows keep the evidence inside what it reads (measured: +2.5 points on long pages)
            plist = passages(p.text, window=2, stride=1, max_words=70) if p is not None and p.readable else []
            if not plist and snippets.get(u):
                plist = [s for s in snippets[u] if len(s.split()) >= 5]
            all_passages[u] = plist
        items = []
        for c in claims:
            ranked: dict[str, list[Passage]] = {}
            pooled: list[Passage] = []
            for u in c.urls:
                plist = all_passages.get(u, [])
                top = await asyncio.to_thread(self.retriever.top_k, c.text, plist, self.top_k)
                index = {t: i for i, t in enumerate(plist)}
                ranked[u] = [Passage(u, t, index.get(t, 0), s) for t, s in top]
                pooled += ranked[u]
            pooled.sort(key=lambda p: -p.score)
            pooled = pooled[: max(self.top_k, 2 * len(c.urls))]
            sig = rules_mod.evaluate(c.text, {u: pages[u] for u in c.urls if u in pages}, [p.text for p in pooled])
            items.append(Item(claim=c, pages={u: pages[u] for u in c.urls if u in pages}, passages=pooled,
                              ranked=ranked, all_passages=all_passages, snippets=snippets, rules=sig))
        return items, pages

    async def verify_claims(self, claims: list[Claim], snippets: dict[str, list[str]] | None = None,
                            emit: Emit | None = None, pages: dict[str, Page] | None = None,
                            originals: list[Claim] | None = None) -> VerificationResult:
        t0 = time.time()
        items, pages = await self.prepare(claims, snippets, pages)
        if emit:
            await emit("verify_prepared", {"claims": len(claims), "sources": len(pages),
                                           "unreadable": sum(not p.readable for p in pages.values())})
        verdicts = await self.cascade.run(items, emit)
        self._mark_conflicts(items, verdicts)
        verdicts = self._merge_subclaims(claims, verdicts, originals or claims)
        return VerificationResult(verdicts, originals or claims, pages, time.time() - t0, self.cascade.description)

    async def verify(self, report: str, references: list[dict], snippets: dict[str, list[str]] | None = None,
                     emit: Emit | None = None) -> VerificationResult:
        originals = extract_claims(report, references)
        claims = originals
        if self.decomposer is not None:
            try:
                claims = await self.decomposer.expand(originals)
            except Exception as e:  # decomposition is an optimization; never block verification on it
                log.warning("decomposition skipped: %s", e)
        if emit:
            await emit("verify_started", {"claims": len(originals), "atomic_claims": len(claims)})
        res = await self.verify_claims(claims, snippets, emit, originals=originals)
        if emit:
            await emit("verify_completed", res.summary())
        return res

    @staticmethod
    def _mark_conflicts(items: list[Item], verdicts: list[Verdict]) -> None:
        for it, v in zip(items, verdicts):
            loc = next((p for p in v.path if p.tier == "local"), None)
            if loc and len(it.claim.urls) > 1:
                # conflict = strong support from one source and strong refutation in another source's passage
                if v.label == SUP and loc.probs.get(REF, 0) > 0.6 or v.label == REF and loc.probs.get(SUP, 0) > 0.6:
                    v.conflict = True
            num = it.rules.numeric.get("best_passage", {})
            if v.label == SUP and num.get("status") == "conflict" and len(it.claim.urls) > 1:
                v.conflict = True

    @staticmethod
    def _merge_subclaims(claims: list[Claim], verdicts: list[Verdict], originals: list[Claim]) -> list[Verdict]:
        """A decomposed sentence is supported only if all its atomic claims are; one verdict per sentence."""
        if not any(c.parent is not None for c in claims):
            return verdicts
        by_parent: dict[int, list[Verdict]] = {}
        out = []
        for c, v in zip(claims, verdicts):
            if c.parent is None:
                out.append(v)
            else:
                by_parent.setdefault(c.parent, []).append(v)
        for pid, subs in by_parent.items():
            worst = min(subs, key=lambda v: (v.supported, v.label != REF, v.confidence))
            parent = next(c for c in originals if c.id == pid)
            merged = Verdict(claim_id=pid, claim=parent.text, urls=parent.urls, label=worst.label,
                             confidence=worst.confidence, supported=all(v.supported for v in subs),
                             decided_by=worst.decided_by, path=worst.path, evidence=worst.evidence,
                             evidence_url=worst.evidence_url, quote=worst.quote, rules=worst.rules,
                             source_status=worst.source_status, conflict=any(v.conflict for v in subs),
                             cost_usd=sum(v.cost_usd for v in subs))
            merged.repair = "; ".join(f"[{v.label}] {v.claim}" for v in subs)
            out.append(merged)
        out.sort(key=lambda v: v.claim_id)
        return out
