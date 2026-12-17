# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
import asyncio
import random

from veriloop.cascade import NEVER, Cascade, Item, Policy, VerdictCache, decide
from veriloop.conformal import ltt_calibrate, metrics, simulate, to_arrays, validity_check
from veriloop.llm_tier import LLMTier
from veriloop.local import LexicalBackend
from veriloop.claude import Claude
from veriloop.rules import RuleSignals
from veriloop.types import LABELS, Claim, Page, Passage, TierOutput

from .fakes import FakeVerifierClient


def synthetic(n=1200, seed=1):
    rng = random.Random(seed)
    recs = []
    for _ in range(n):
        gold = rng.choices(LABELS, [0.55, 0.3, 0.15])[0]
        base = {l: rng.random() * 0.5 for l in LABELS}
        base[gold] += rng.random() * 1.2
        z = sum(base.values())

        def llm(acc, cost):
            lab = gold if rng.random() < acc else rng.choice(LABELS)
            return {"label": lab, "confidence": rng.uniform(0.6, 1) if lab == gold else rng.uniform(0.4, 0.9),
                    "grounded": (rng.random() < 0.95) if lab == "SUPPORTS" else None, "cost_usd": cost, "error": None}

        recs.append({"gold": gold, "readable": rng.random() > 0.03, "veto": rng.random() < 0.05,
                     "outputs": {"local": {"probs": {l: v / z for l, v in base.items()}},
                                 "haiku": llm(0.88, 0.0006), "sonnet": llm(0.96, 0.012)}})
    return recs


def test_decide_matches_vectorized_simulation():
    recs = synthetic(300)
    tiers = ["local", "haiku", "sonnet"]
    a = to_arrays(recs, tiers)
    rng = random.Random(0)
    from veriloop.conformal import grid

    for pol in rng.sample(grid(tiers), 60):
        sim = simulate(a, pol)
        for i, r in enumerate(recs):
            outs = {}
            for t in tiers:
                o = r["outputs"][t]
                if t == "local":
                    lab = max(LABELS, key=lambda l: o["probs"][l])
                    outs[t] = TierOutput(tier=t, label=lab, confidence=o["probs"][lab], probs=o["probs"])
                else:
                    outs[t] = TierOutput(tier=t, label=o["label"], confidence=o["confidence"], grounded=o["grounded"])
            lab, _ = decide(r["readable"], r["veto"], outs, tiers, pol)
            assert LABELS.index(lab) == sim["label"][i]


def test_ltt_certifies_and_is_valid():
    recs = synthetic(1500)
    tiers = ["local", "haiku", "sonnet"]
    res = ltt_calibrate(recs, tiers, alpha=0.05, delta=0.1)
    pol = Policy.from_dict(res["policy"])
    assert pol.certified
    cal = pol.stats["calibration"]
    assert cal["llm_rate"] < res["all_to_last_tier"]["llm_rate"]  # cheaper than sending everything up
    v = validity_check(recs, tiers, 0.05, 0.1, trials=15)
    assert v["violation_rate"] <= 0.25  # ~delta, with finite-sample noise


def _item(text, evidence, readable=True, veto=False):
    url = "https://x.example/p"
    page = Page(url, text=evidence, status="ok" if readable else "dead")
    sig = RuleSignals(source_status={url: page.status}, readable=readable, veto_support=veto)
    return Item(claim=Claim(0, text, [url]), pages={url: page}, passages=[Passage(url, evidence, 0, 1.0)],
                ranked={url: [Passage(url, evidence, 0, 1.0)]}, all_passages={url: [evidence]}, snippets={}, rules=sig)


def test_cascade_routes_budget_and_degradation():
    fake = FakeVerifierClient()
    tiers = [LLMTier("haiku", "claude-haiku-5-5", Claude(client=fake)), LLMTier("sonnet", "claude-sonnet-5-5", Claude(client=fake))]
    c = Cascade(LexicalBackend(), tiers, Policy(local_support=0.99, local_refute=0.99, llm={"haiku": 0.9}),
                cache=VerdictCache(":memory:"))
    items = [_item("The film will be released on 25 November 2015.", "The film will be released on November 20, 2015."),
             _item("A claim about an unreadable page here.", "", readable=False)]
    v = asyncio.run(c.run(items))
    assert v[0].label == "REFUTES" and v[0].decided_by == "haiku"
    assert v[1].label == "NOT ENOUGH INFO" and v[1].decided_by == "rules"
    # second run hits the verdict cache: no new calls
    n = len(fake.calls)
    asyncio.run(c.run(items[:1]))
    assert len(fake.calls) == n
    # budget exhausted -> conservative decision, flagged as outside the guarantee
    c2 = Cascade(LexicalBackend(), tiers, Policy(local_support=NEVER, local_refute=NEVER), max_llm_calls=0)
    v2 = asyncio.run(c2.run([_item("Columbia Pictures will release the film.", "Columbia Pictures will release the film.")]))
    assert v2[0].degraded and v2[0].decided_by == "budget"
    # API failure -> degraded, never silently supported unless the local model is near-certain
    bad = [LLMTier("sonnet", "claude-sonnet-5-5", Claude(client=FakeVerifierClient(fail=True), max_retries=0))]
    c3 = Cascade(LexicalBackend(), bad, Policy(local_support=NEVER, local_refute=NEVER))
    v3 = asyncio.run(c3.run([_item("The company has 120 employees in total.", "The company has 90 staff.")]))
    assert v3[0].degraded and not v3[0].supported


def test_ungrounded_support_is_not_accepted():
    # final tier says SUPPORTS but quotes a sentence whose number contradicts the claim -> downgraded
    fake = FakeVerifierClient(verdict="SUPPORTS", quote_override="The film will be released on November 20, 2015.")
    tiers = [LLMTier("sonnet", "claude-sonnet-5-5", Claude(client=fake))]
    c = Cascade(None, tiers, Policy())
    v = asyncio.run(c.run([_item("The film will be released on 25 November 2015.", "The film will be released on November 20, 2015.")]))
    assert v[0].label == "NOT ENOUGH INFO" and v[0].path[-1].grounded is False
