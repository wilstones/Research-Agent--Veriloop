# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Tier 0: deterministic checks that run before any model.

Rules never declare a claim supported. They do three things:

1. **Settle unverifiable claims.** If no cited source could be read and the search API returned no excerpt for
   it, no model can check the claim; it is marked NOT ENOUGH INFO with the reason (dead link, blocked, page needs
   JavaScript), instead of spending model calls.
2. **Veto confident acceptance.** If a number, year or date in the claim contradicts the same quantity in the
   best evidence, or the claim is negated relative to the evidence, the local verifier may not accept the claim
   as SUPPORTED on its own: the claim is escalated to a stronger tier. This targets the exact error the trained
   model is weakest at (refuted claims accepted as true).
3. **Explain.** The numeric comparison is shown to the user and passed to the LLM tier as a hint.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .textnum import check_numbers
from .types import Page

NEGATIONS = re.compile(r"\b(not|no|never|none|neither|nor|without|cannot|can't|didn't|doesn't|isn't|wasn't|"
                       r"aren't|weren't|won't|hasn't|haven't|failed to|denied|refused)\b", re.I)
_PROPER = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")


@dataclass
class RuleSignals:
    source_status: dict[str, str] = field(default_factory=dict)
    readable: bool = True
    numeric: dict = field(default_factory=dict)
    negation_mismatch: bool = False
    missing_entities: list[str] = field(default_factory=list)
    veto_support: bool = False
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _entities(text: str) -> set[str]:
    ents = set()
    for m in _PROPER.finditer(text):
        e = m.group(1)
        if m.start() == 0 or text[max(0, m.start() - 2): m.start()].strip() in (".", "!", "?"):
            if " " not in e:
                continue  # sentence-initial single capitalized word is usually not a name
        ents.add(e.lower())
    return ents


def evaluate(claim: str, pages: dict[str, Page], evidence: list[str]) -> RuleSignals:
    sig = RuleSignals(source_status={u: p.status for u, p in pages.items()})
    sig.readable = any(p.readable for p in pages.values()) or bool(evidence)
    if not sig.readable:
        bad = ", ".join(sorted({p.status for p in pages.values()})) or "no source"
        sig.reasons.append(f"no cited source could be read ({bad})")
        return sig
    joined = "\n".join(evidence)
    # numeric check against the single best-matching passage, then against all passages
    per_passage = [check_numbers(claim, e) for e in evidence] or [check_numbers(claim, "")]
    best = min(per_passage, key=lambda r: ({"match": 0, "none": 0, "missing": 1, "conflict": 2}[r.status],
                                           len(r.missing)))
    overall = check_numbers(claim, joined)
    sig.numeric = {"best_passage": best.to_dict(), "all_evidence": overall.to_dict()}
    if best.status == "conflict" and overall.status != "match":
        sig.veto_support = True
        c, e = best.conflicts[0]
        sig.reasons.append(f"number conflict: claim says {c}, source says {e}")
    elif overall.status == "missing" and best.status == "missing":
        sig.reasons.append("claim numbers not found in source: " + ", ".join(overall.missing[:3]))
    c_neg = bool(NEGATIONS.search(claim))
    if evidence:
        top = evidence[0]
        e_neg = bool(NEGATIONS.search(top))
        if c_neg != e_neg and len(set(claim.lower().split()) & set(top.lower().split())) >= 4:
            sig.negation_mismatch = True
            sig.veto_support = True
            sig.reasons.append("negation differs between claim and source")
    ents = _entities(claim)
    low = joined.lower()
    sig.missing_entities = sorted(e for e in ents if e not in low)
    if sig.missing_entities and len(sig.missing_entities) >= max(1, len(ents) // 2 + 1):
        sig.reasons.append("names in the claim not found in source: " + ", ".join(sig.missing_entities[:3]))
    return sig
