# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
"""A scripted stand-in for the Anthropic client that can play every role, including the Claude verifier tiers."""
from __future__ import annotations

import re
from types import SimpleNamespace as NS

from veriloop.llm_tier import VERIFY_SYSTEM
from veriloop.retrieval import tokenize
from veriloop.textnum import check_numbers


def usage(inp=1000, out=200):
    return NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=0,
              server_tool_use=None)


def judge_blocks(claim: str, docs: list[dict], verdict: str | None = None, quote_override: str | None = None):
    best = None
    for di, d in enumerate(docs):
        text = d["source"]["data"]
        for m in re.finditer(r"[^.]+\.", text):
            s = m.group(0).strip()
            ov = len(set(tokenize(claim)) & set(tokenize(s))) / max(1, len(set(tokenize(claim))))
            if best is None or ov > best[0]:
                best = (ov, di, s, text.find(s))
    if verdict is None:
        if not best or best[0] < 0.3:
            verdict = "NOT ENOUGH INFO"
        elif check_numbers(claim, best[2]).status == "conflict":
            verdict = "REFUTES"
        elif best[0] >= 0.5:
            verdict = "SUPPORTS"
        else:
            verdict = "NOT ENOUGH INFO"
    blocks = [NS(type="text", text=f"verdict: {verdict}\nconfidence: 0.92\nevidence: ", citations=None)]
    if best and verdict != "NOT ENOUGH INFO":
        _, di, s, i = best
        q = quote_override or s
        blocks.append(NS(type="text", text=q, citations=[NS(type="char_location", cited_text=q, document_index=di,
                                                             start_char_index=i, end_char_index=i + len(q))]))
    else:
        blocks.append(NS(type="text", text="none", citations=None))
    blocks.append(NS(type="text", text="\nreason: compared.", citations=None))
    return blocks


class FakeVerifierClient:
    """Plays only the verifier tiers; records calls."""

    def __init__(self, fail: bool = False, verdict: str | None = None, quote_override: str | None = None):
        self.calls: list[dict] = []
        self.fail, self.verdict, self.quote_override = fail, verdict, quote_override
        self.messages = self

    async def create(self, **kw):
        self.calls.append(kw)
        if self.fail:
            err = RuntimeError("overloaded")
            err.status_code = 400  # not retryable
            raise err
        assert kw.get("system") == VERIFY_SYSTEM
        content = kw["messages"][0]["content"]
        docs = [b for b in content if b.get("type") == "document"]
        claim = content[-1]["text"].split("\n")[0].replace("CLAIM: ", "")
        return NS(content=judge_blocks(claim, docs, self.verdict, self.quote_override), stop_reason="end_turn",
                  usage=usage(1500, 80))
