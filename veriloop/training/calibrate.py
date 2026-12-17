# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Calibrate the cascade: collect every tier's verdict on labelled claims, then pick certified thresholds.

    # 1. labelled claims -> records (runs rules, the local model and EVERY Claude tier on every claim)
    python -m training.calibrate collect --claims data/labels/calibration.jsonl --out data/calibration/records.jsonl
    #    (--batch uses the Message Batches API at half price; --no_llm records the local tier only)

    # 2. records -> policy with a finite-sample guarantee (Learn-then-Test), plus a validity check and the
    #    cost / miss-rate Pareto frontier for the paper
    python -m training.calibrate fit --records data/calibration/records.jsonl --alpha 0.05 --delta 0.1

    # 3. after retraining the local model (e.g. distillation), refresh only its outputs and refit
    python -m training.calibrate refresh-local --records data/calibration/records.jsonl

    # proxy set when no labelled agent claims exist yet: VitaminC dev claims with their evidence as the "page"
    python -m training.calibrate from-vitaminc --n 2000 --out data/labels/vitaminc_calibration.jsonl

Claim files are jsonl: {"claim", "gold": SUPPORTS|REFUTES|NOT ENOUGH INFO, "urls": [...]} (pages are fetched)
or {"claim", "gold", "evidence": "source text"} (the text is used as the cited page). Optional: "context".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

from veriloop.cascade import Policy
from veriloop.claude import Claude
from veriloop.conformal import load_records, ltt_calibrate, pareto, validity_check
from veriloop.engine import VeriLoop
from veriloop.factory import VerifierSettings, build_engine, build_local, parse_tiers
from veriloop.fetch import PageFetcher, StaticPages
from veriloop.llm_tier import DocBuilder, build_request, interpret
from veriloop.types import Claim, TierOutput


def read_claims(path: str) -> tuple[list[Claim], list[str], dict[str, str]]:
    claims, gold, texts = [], [], {}
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        urls = r.get("urls") or ([r["url"]] if r.get("url") else [])
        if r.get("evidence"):
            u = urls[0] if urls else f"provided://claim/{i}"
            texts[u] = r["evidence"]
            urls = [u]
        claims.append(Claim(id=len(claims), text=r["claim"], urls=urls, context=r.get("context", "")))
        gold.append(r["gold"])
    return claims, gold, texts


class _Mixed:
    def __init__(self, texts, live):
        self.s, self.live, self.texts = StaticPages(texts), live, texts

    async def get_many(self, urls):
        mine = [u for u in urls if u in self.texts]
        rest = [u for u in urls if u not in self.texts]
        out = await self.s.get_many(mine)
        if rest:
            out.update(await self.live.get_many(rest))
        return out


async def collect(a) -> None:
    vs = VerifierSettings.from_env()
    claims, gold, texts = read_claims(a.claims)
    fetcher = _Mixed(texts, PageFetcher(vs.page_cache_dir, timeout_s=vs.fetch_timeout_s))
    engine: VeriLoop = build_engine(vs, None, fetcher=fetcher, use_llm=False)
    print(f"preparing {len(claims)} claims", file=sys.stderr)
    items, _ = await engine.prepare(claims)
    local = engine.cascade.local
    loc = await engine.cascade._local(items) if local else {}
    tiers = (["local"] if local else []) + ([] if a.no_llm else [t[0] for t in parse_tiers(vs.llm_tiers)])
    outputs: list[dict[str, dict]] = [{} for _ in items]
    for k in range(len(items)):
        if local:
            outputs[k]["local"] = loc[k][0].to_dict()
    if not a.no_llm:
        import anthropic

        client = anthropic.AsyncAnthropic(max_retries=0)
        claude = Claude(client=client, max_concurrency=a.concurrency)
        builder = DocBuilder(max_doc_chars=vs.max_doc_chars)
        specs = parse_tiers(vs.llm_tiers)
        for ti, (name, model, think) in enumerate(specs):
            final = ti == len(specs) - 1
            docs = [builder.build(it.claim, it.pages, it.ranked, it.all_passages, it.snippets) for it in items]
            reqs = {f"{name}-{k}": build_request(model, it.claim, docs[k], None, thinking_budget=think)
                    for k, it in enumerate(items) if docs[k] and it.rules.readable}
            if a.batch:
                from veriloop.batch import run_batch

                resps = await run_batch(client, reqs)
            else:
                async def one(cid, req):
                    try:
                        return cid, await claude.create(**req)
                    except Exception as e:
                        return cid, e
                resps = dict(await asyncio.gather(*(one(c, r) for c, r in reqs.items())))
            for k, it in enumerate(items):
                r = resps.get(f"{name}-{k}")
                if r is None:
                    out = TierOutput(tier=name, label="NOT ENOUGH INFO", confidence=0.9, reason="no readable source")
                elif isinstance(r, Exception):
                    out = TierOutput(tier=name, label="NOT ENOUGH INFO", confidence=0.0, error=str(r)[:200])
                else:
                    out = interpret(it.claim, docs[k], r, name, model, final)
                    if a.batch:
                        out.cost_usd *= 0.5
                outputs[k][name] = out.to_dict()
            print(f"tier {name}: {len(reqs)} claims", file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for it, g, o in zip(items, gold, outputs):
            fh.write(json.dumps({"claim": it.claim.text, "urls": it.claim.urls, "gold": g, "readable": it.rules.readable,
                                 "veto": it.rules.veto_support, "rules": it.rules.reasons, "tiers": tiers,
                                 "passages": [p.text for p in it.passages[:3]], "outputs": o}) + "\n")
    print(json.dumps({"records": len(items), "tiers": tiers, "out": a.out}))


def fit(a) -> None:
    recs = load_records(a.records)
    tiers = recs[0]["tiers"] if not a.tiers else a.tiers.split(",")
    res = ltt_calibrate(recs, tiers, a.alpha, a.delta, a.tune_frac, a.max_false_alarm, a.seed)
    pol = Policy.from_dict(res["policy"])
    pol.save(a.out)
    report = {"calibration": res}
    if a.validity_trials:
        report["validity"] = validity_check(recs, tiers, a.alpha, a.delta, a.validity_trials)
    report["pareto"] = pareto(recs, tiers)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2))
    st = pol.stats.get("calibration", {})
    print(json.dumps({"certified": pol.certified, "alpha": a.alpha, "delta": a.delta,
                      "thresholds": {"local_support": pol.local_support, "local_refute": pol.local_refute,
                                     "local_nei": pol.local_nei, "llm": pol.llm},
                      "calibration_miss_rate": st.get("miss_rate"), "llm_rate": st.get("llm_rate"),
                      "cost_per_claim": st.get("cost_per_claim"),
                      "all_to_last_tier": {k: res.get("all_to_last_tier", {}).get(k) for k in ("miss_rate", "llm_rate", "cost_per_claim")},
                      "validity": report.get("validity"), "policy": a.out}, indent=2))


async def refresh_local(a) -> None:
    vs = VerifierSettings.from_env()
    local = build_local(vs)
    recs = load_records(a.records)
    pairs, owner = [], []
    for k, r in enumerate(recs):
        for p in r.get("passages") or []:
            pairs.append((r["claim"], p))
            owner.append(k)
    probs = await local.score(pairs)
    from veriloop.cascade import local_claim_probs

    per: dict[int, list] = {}
    for k, pr in zip(owner, probs):
        per.setdefault(k, []).append(pr)
    for k, r in enumerate(recs):
        cp, _ = local_claim_probs(per.get(k, []))
        lab = max(cp, key=cp.get)
        r["outputs"]["local"] = TierOutput(tier="local", label=lab, confidence=cp[lab], probs=cp).to_dict()
    out = a.out or a.records
    Path(out).write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(json.dumps({"refreshed": len(recs), "local": local.version, "out": out}))


def from_vitaminc(a) -> None:
    rows = [json.loads(l) for l in open(Path(a.data) / "dev.jsonl") if l.strip()]
    rng = random.Random(a.seed)
    rows = rows[a.skip:]
    rng.shuffle(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for r in rows[: a.n]:
            fh.write(json.dumps({"claim": r["claim"], "gold": r["label"], "evidence": r["evidence"]}) + "\n")
    print(json.dumps({"claims": min(a.n, len(rows)), "out": a.out}))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--claims", required=True)
    c.add_argument("--out", default="data/calibration/records.jsonl")
    c.add_argument("--batch", action="store_true")
    c.add_argument("--no_llm", action="store_true")
    c.add_argument("--concurrency", type=int, default=8)
    f = sub.add_parser("fit")
    f.add_argument("--records", default="data/calibration/records.jsonl")
    f.add_argument("--tiers", default=None)
    f.add_argument("--alpha", type=float, default=0.05)
    f.add_argument("--delta", type=float, default=0.1)
    f.add_argument("--tune_frac", type=float, default=0.3)
    f.add_argument("--max_false_alarm", type=float, default=None)
    f.add_argument("--validity_trials", type=int, default=100)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--out", default="models/cascade_policy.json")
    f.add_argument("--report", default="results/calibration/report.json")
    r = sub.add_parser("refresh-local")
    r.add_argument("--records", default="data/calibration/records.jsonl")
    r.add_argument("--out", default=None)
    v = sub.add_parser("from-vitaminc")
    v.add_argument("--data", default="data/vitaminc")
    v.add_argument("--n", type=int, default=2000)
    v.add_argument("--skip", type=int, default=15000, help="skip dev rows used for checkpointing and temperature")
    v.add_argument("--seed", type=int, default=5)
    v.add_argument("--out", default="data/labels/vitaminc_calibration.jsonl")
    a = p.parse_args()
    if a.cmd == "collect":
        asyncio.run(collect(a))
    elif a.cmd == "fit":
        fit(a)
    elif a.cmd == "refresh-local":
        asyncio.run(refresh_local(a))
    else:
        from_vitaminc(a)


if __name__ == "__main__":
    main()
