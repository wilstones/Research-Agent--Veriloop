# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Split compound sentences into atomic, self-contained claims (only where it pays off).

A sentence like "Revenue rose 14% to $9.8 billion in 2024, and the firm hired 2,000 people" mixes three facts;
a verifier that sees all at once tends to accept it if most of it matches. Following decomposition-then-verify
work (FActScore, VeriScore, DnDScore), such sentences are split into atomic claims, each made self-contained
(decontextualized: "the firm" -> its name), verified separately, and the sentence is supported only if every
part is. To keep cost low, only sentences that look compound (several quantities, or long with "and"/";")
are sent to the model, and Structured Outputs guarantee parseable JSON.
"""
from __future__ import annotations

import json
import logging
import re

from .claude import Claude
from .textnum import extract_quantities
from .types import Claim

log = logging.getLogger(__name__)

SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "string"}}},
    "required": ["claims"],
    "additionalProperties": False,
}
SYSTEM = """Split the sentence into the smallest set of atomic factual claims that together say everything the \
sentence says. Each claim must be self-contained: replace pronouns and vague references ("it", "the company", \
"this") with what they refer to, using the context. Keep every number, date, name and qualifier exactly as \
written. Do not add facts. If the sentence is already atomic, return it unchanged as the only claim."""


def looks_compound(text: str) -> bool:
    q = [x for x in extract_quantities(text) if x.kind != "year"]
    words = len(text.split())
    return len(q) >= 2 or (words >= 22 and bool(re.search(r"\b(and|while|whereas|but)\b|;", text)))


class Decomposer:
    def __init__(self, claude: Claude, model: str = "claude-haiku-5-5", max_parts: int = 5):
        self.claude, self.model, self.max_parts = claude, model, max_parts

    async def split(self, claim: Claim) -> list[str]:
        resp = await self.claude.create(
            model=self.model, max_tokens=4000, system=SYSTEM,
            messages=[{"role": "user", "content": f"Context: {claim.context or '(none)'}\nSentence: {claim.text}"}],
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "low"},
        )
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        parts = [p.strip() for p in json.loads(text).get("claims", []) if isinstance(p, str) and p.strip()]
        return parts[: self.max_parts]

    async def expand(self, claims: list[Claim]) -> list[Claim]:
        import asyncio

        targets = [c for c in claims if looks_compound(c.text)]
        if not targets:
            return claims
        results = await asyncio.gather(*(self.split(c) for c in targets), return_exceptions=True)
        parts_by_id = {}
        for c, r in zip(targets, results):
            if isinstance(r, Exception):
                log.warning("decomposition failed for claim %d: %s", c.id, r)
                continue
            if len(r) > 1:
                parts_by_id[c.id] = r
        out: list[Claim] = list(claims)
        next_id = max((c.id for c in claims), default=-1) + 1
        for c in claims:
            for p in parts_by_id.get(c.id, []):
                out.append(Claim(id=next_id, text=p, urls=c.urls, context=c.context, span=c.span, markers=c.markers,
                                 parent=c.id))
                next_id += 1
        # the parent sentence itself is replaced by its parts
        return [c for c in out if c.id not in parts_by_id]
