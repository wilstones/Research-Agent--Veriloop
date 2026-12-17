# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
import asyncio

from veriloop.cascade import Cascade, Policy, VerdictCache
from veriloop.claude import Claude
from veriloop.engine import VeriLoop
from veriloop.fetch import StaticPages
from veriloop.llm_tier import LLMTier, parse_cited_fields
from veriloop.local import LexicalBackend
from veriloop.repair import apply_reattributions, plan_repairs

from .fakes import FakeVerifierClient, judge_blocks

A, B, C = "https://a.example/rel", "https://b.example/prod", "https://c.example/budget"
PAGES = {A: "Studio news. Columbia Pictures will release the film on November 20, 2015. A trailer comes in summer.",
         B: "Production notes. Good Universe and Point Grey Pictures are producing the film. Shooting took eight weeks.",
         C: "Trade report. The film had a production budget of $35 million, people familiar with it said."}
REPORT = ("# Film\n\nThe movie will be released on 25 November 2015 [1]. Good Universe and Point Grey Pictures are "
          "producing the film [2]. The film's production budget was $35 million [2].\n\n## Sources\n\n1. [a](%s)\n2. [b](%s)\n" % (A, B))
REFS = [{"n": 1, "url": A}, {"n": 2, "url": B}]


def engine():
    claude = Claude(client=FakeVerifierClient())
    tiers = [LLMTier("haiku", "claude-haiku-5-5", claude), LLMTier("sonnet", "claude-sonnet-5-5", claude)]
    casc = Cascade(LexicalBackend(), tiers, Policy(local_support=0.99, local_refute=0.99, llm={"haiku": 0.9}),
                   cache=VerdictCache(":memory:"))
    return VeriLoop(casc, StaticPages(PAGES))


def test_parse_cited_fields_multiblock():
    docs = [{"source": {"data": "Alpha beta. Gamma 12 delta."}, "context": "Cited source URL: https://x"}]
    blocks = judge_blocks("Gamma 12 delta", docs)
    f = parse_cited_fields(blocks)
    assert f["verdict"]["value"] == "SUPPORTS" and f["evidence"]["cites"][0].cited_text == "Gamma 12 delta."


def test_engine_and_blame_aware_repair():
    eng = engine()
    res = asyncio.run(eng.verify(REPORT, REFS))
    labels = [v.label for v in res.verdicts]
    assert labels == ["REFUTES", "SUPPORTS", "NOT ENOUGH INFO"]
    s = res.summary()
    assert s["claims"] == 3 and s["supported"] == 1 and "cost_usd" in s
    findings = [{"claim": "Columbia Pictures will release the film on November 20, 2015.", "sources": [A]},
                {"claim": "The production budget was $35 million.", "sources": [C]}]
    actions = asyncio.run(plan_repairs(eng, res.verdicts, res.claims, findings, [A, B, C]))
    by = {a.claim_id: a for a in actions}
    assert by[0].origin == "synthesis" and by[0].kind == "rewrite"
    assert by[2].origin == "citation" and by[2].new_url == C
    new, refs, n = apply_reattributions(REPORT, REFS, res.claims, actions, {C: "Trade report"})
    assert n == 1 and "$35 million [3]" in new and refs[-1]["url"] == C and "[Trade report]" in new
