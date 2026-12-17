# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Blame-aware repair: find where an unsupported claim went wrong, then apply the cheapest fix that works.

Multi-agent research systems make citation errors in different places (Hirsch et al., 2026, "Who is the Agent
to Blame?"): a subagent can misread a page, the lead can distort a correct finding while writing, and the
citation step can attach the wrong source to a correct sentence. Each needs a different fix, with very
different cost:

| origin       | test                                                            | fix                                  |
|--------------|-----------------------------------------------------------------|--------------------------------------|
| citation     | another source the agents saw supports the sentence             | re-attribute: swap the marker (free) |
| synthesis    | the subagent finding behind the sentence IS supported by source | rewrite from that finding (no search)|
| subagent     | the finding itself is NOT supported by its source               | targeted re-research                 |
| unreadable   | no cited source could be read                                   | re-attribute, else research or flag  |
| unsupported  | no finding behind the sentence at all                           | re-attribute, else research or flag  |

Re-attribution and localization reuse the same calibrated cascade, so a repair is never accepted on weaker
evidence than an original claim.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from .claims import MARKER
from .retrieval import BM25, tokenize
from .types import Claim, Verdict

log = logging.getLogger(__name__)


@dataclass
class RepairAction:
    claim_id: int
    claim: str
    origin: str  # citation | synthesis | subagent | unreadable | unsupported
    kind: str  # reattribute | rewrite | research | flag
    verdict: str
    new_url: str | None = None
    finding: str | None = None
    finding_sources: list[str] = field(default_factory=list)
    evidence: str | None = None
    source: str | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def best_finding(claim: str, findings: list[dict], min_overlap: float = 0.45) -> dict | None:
    if not findings:
        return None
    docs = [tokenize(f.get("claim", "")) for f in findings]
    scores = BM25(docs).scores(tokenize(claim))
    i = max(range(len(findings)), key=lambda k: scores[k])
    q = set(tokenize(claim))
    overlap = len(q & set(docs[i])) / max(1, len(q))
    return findings[i] if scores[i] > 0 and overlap >= min_overlap else None


async def plan_repairs(engine, verdicts: list[Verdict], claims: list[Claim], findings: list[dict],
                       candidate_urls: list[str], snippets: dict[str, list[str]] | None = None,
                       max_candidates: int = 6) -> list[RepairAction]:
    """Localize each unsupported claim and choose a fix. ``engine`` is a VeriLoop instance."""
    by_id = {c.id: c for c in claims}
    bad = [v for v in verdicts if not v.supported and v.claim_id in by_id]
    actions: list[RepairAction] = []
    if not bad:
        return actions

    # 1) can another source the agents saw support the sentence as written? (re-attribution)
    reattr: dict[int, str] = {}
    probes: list[Claim] = []
    for v in bad:
        c = by_id[v.claim_id]
        others = [u for u in candidate_urls if u not in c.urls]
        if not others:
            continue
        # rank candidate sources by how well their excerpts/findings match the claim
        texts = [" ".join((snippets or {}).get(u, [])) + " " + u for u in others]
        sc = BM25([tokenize(t) for t in texts]).scores(tokenize(c.text))
        for u in [others[i] for i in sorted(range(len(others)), key=lambda i: -sc[i])[:max_candidates] if sc[i] > 0]:
            probes.append(Claim(id=10_000 + len(probes), text=c.text, urls=[u], context=c.context, parent=None))
            probes[-1].markers = [c.id]  # remember the original claim id
    if probes:
        try:
            res = await engine.verify_claims(probes, snippets)
            for p, pv in zip(probes, res.verdicts):
                orig = p.markers[0]
                if pv.supported and pv.label == "SUPPORTS" and orig not in reattr:
                    reattr[orig] = p.urls[0]
        except Exception as e:  # repair must never break the job
            log.warning("re-attribution probe failed: %s", e)

    # 2) localize the rest using the subagent findings
    finding_checks: list[tuple[Verdict, dict, Claim]] = []
    for v in bad:
        c = by_id[v.claim_id]
        if v.claim_id in reattr:
            actions.append(RepairAction(v.claim_id, c.text, "citation", "reattribute", v.label, new_url=reattr[v.claim_id],
                                        note="another source the agents found supports the sentence as written"))
            continue
        f = best_finding(c.text, findings)
        if f and f.get("sources"):
            finding_checks.append((v, f, Claim(id=20_000 + len(finding_checks), text=f["claim"], urls=list(f["sources"]))))
        else:
            origin = "unreadable" if not any(s in ("ok", "provided", "snippets") for s in v.source_status.values()) \
                else "unsupported"
            actions.append(RepairAction(v.claim_id, c.text, origin, "research", v.label, evidence=v.evidence,
                                        source=v.evidence_url or (c.urls[0] if c.urls else None),
                                        note="no subagent finding behind this sentence"))
    if finding_checks:
        try:
            res = await engine.verify_claims([x[2] for x in finding_checks], snippets)
            fverd = res.verdicts
        except Exception as e:
            log.warning("finding check failed: %s", e)
            fverd = [None] * len(finding_checks)
        for (v, f, _), fv in zip(finding_checks, fverd):
            c = by_id[v.claim_id]
            if fv is not None and fv.supported:
                actions.append(RepairAction(v.claim_id, c.text, "synthesis", "rewrite", v.label, finding=f["claim"],
                                            finding_sources=list(f["sources"]), evidence=fv.quote or fv.evidence,
                                            source=fv.evidence_url,
                                            note="the subagent finding is supported; the report sentence departs from it"))
            else:
                actions.append(RepairAction(v.claim_id, c.text, "subagent", "research", v.label, finding=f["claim"],
                                            finding_sources=list(f["sources"]), evidence=v.evidence,
                                            source=v.evidence_url,
                                            note="the subagent finding itself is not supported by its source"))
    actions.sort(key=lambda a: a.claim_id)
    return actions


def apply_reattributions(report: str, references: list[dict], claims: list[Claim], actions: list[RepairAction],
                         titles: dict[str, str] | None = None) -> tuple[str, list[dict], int]:
    """Swap the citation markers of re-attributed sentences in place; add new references at the end."""
    refs = [dict(r) for r in references]
    by_url = {r["url"]: int(r["n"]) for r in refs}
    by_id = {c.id: c for c in claims}
    done = 0
    for a in sorted((a for a in actions if a.kind == "reattribute" and a.new_url), key=lambda a: -by_id[a.claim_id].span[0]):
        c = by_id[a.claim_id]
        if a.new_url not in by_url:
            n = max([int(r["n"]) for r in refs] or [0]) + 1
            refs.append({"n": n, "title": (titles or {}).get(a.new_url) or a.new_url, "url": a.new_url})
            by_url[a.new_url] = n
        s, e = c.span
        sent = report[s:e]
        ms = list(MARKER.finditer(sent))
        if ms:
            first = ms[0]
            new_sent = sent[: first.start()] + f" [{by_url[a.new_url]}]" + MARKER.sub("", sent[first.end():])
            report = report[:s] + new_sent + report[e:]
            done += 1
    report = re.sub(r"\s*\n## Sources\n[\s\S]*$", "", report.rstrip())
    report += "\n\n## Sources\n\n" + "\n".join(f"{r['n']}. [{r.get('title') or r['url']}]({r['url']})" for r in refs)
    return report, refs, done


def repair_brief(actions: list[RepairAction]) -> list[dict]:
    """What the lead agent receives: one targeted instruction per sentence that still needs work."""
    out = []
    for a in actions:
        if a.kind == "reattribute":
            continue
        item = {"sentence": a.claim, "verdict": a.verdict, "origin": a.origin}
        if a.kind == "rewrite":
            item["instruction"] = ("Rewrite this sentence so it states exactly what the supported finding says. "
                                   "Do not research.")
            item["supported_finding"] = a.finding
            item["source_quote"] = (a.evidence or "")[:600]
        else:
            item["instruction"] = ("Re-research this point with a targeted search and correct the sentence; "
                                   "if no source supports it, remove it or state that it could not be confirmed.")
            if a.evidence:
                item["what_the_cited_source_says"] = a.evidence[:600]
            if a.source:
                item["cited_source"] = a.source
        out.append(item)
    return out
