# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""VeriInject: a benchmark of planted citation errors with known ground truth.

Starting from claim/evidence pairs where the evidence supports the claim, it creates realistic agent errors:

| type        | how                                                   | gold            |
|-------------|-------------------------------------------------------|-----------------|
| number      | one number / percent / amount changed                 | REFUTES         |
| year, date  | one year or calendar date changed                     | REFUTES         |
| entity      | one name swapped for another real name                | REFUTES         |
| comparison  | more/less, rose/fell, largest/smallest flipped        | REFUTES         |
| negation    | negation added or removed                             | REFUTES         |
| wrong_source| the claim paired with another claim's source          | NOT ENOUGH INFO |
| addition    | an unsupported clause appended to a supported claim   | NOT ENOUGH INFO |
| original    | unchanged (to measure false alarms)                   | SUPPORTS        |

    python -m evaluation.inject build --source vitaminc --n 600 --out data/inject/vitaminc.jsonl
    python -m evaluation.inject build --source agent --results results/eval/runs.jsonl --out data/inject/agent.jsonl
    python -m evaluation.inject run --bench data/inject/vitaminc.jsonl --checkers local,cascade --out results/inject/vitaminc.json

``agent`` uses sentences of real agent reports that the strongest tier verified as supported, with their cited
passages, so the planted errors look exactly like the agent's own writing.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from training.hard_negatives import entity_pool, perturb
from veriloop.cascade import NEVER, Policy
from veriloop.conformal import clopper_pearson_upper
from veriloop.factory import VerifierSettings, build_engine
from veriloop.fetch import StaticPages
from veriloop.types import Claim

ADDITIONS = [", making it the largest such deal in the company's history", ", a record for the region",
             " after a two-year delay", ", according to an independent audit", " despite strong opposition from regulators",
             ", which was later confirmed by the government", " and doubled its workforce the same year"]
HEDGES = ("more than", "less than", "over", "under", "about", "around", "approximately", "at least", "nearly")


def build_items(pairs: list[dict], n: int, seed: int, pool: list[str]) -> list[dict]:
    rng = random.Random(seed)
    rng.shuffle(pairs)
    kinds = ["number", "date", "entity", "comparison", "negation"]
    items: list[dict] = []
    per_type = max(1, n // 8)
    counts: dict[str, int] = defaultdict(int)
    for i, p in enumerate(pairs):
        c, e = p["claim"], p["evidence"]
        if any(h in c.lower() for h in HEDGES):
            continue
        if counts["original"] < per_type:
            items.append({"claim": c, "evidence": e, "gold": "SUPPORTS", "type": "original"})
            counts["original"] += 1
        for k in rng.sample(kinds, len(kinds)):
            if counts[k] >= per_type:
                continue
            out = perturb(c, e, rng, [k], pool)
            if out:
                t = "year" if out[1] == "year" else ("number" if out[1] in ("number", "percent", "money") else out[1])
                if counts[t] < per_type:
                    items.append({"claim": out[0], "evidence": e, "gold": "REFUTES", "type": t, "original": c})
                    counts[t] += 1
                break
        if counts["wrong_source"] < per_type and i + 7 < len(pairs):
            other = pairs[(i + 7) % len(pairs)]["evidence"]
            items.append({"claim": c, "evidence": other, "gold": "NOT ENOUGH INFO", "type": "wrong_source"})
            counts["wrong_source"] += 1
        if counts["addition"] < per_type and c.rstrip().endswith("."):
            items.append({"claim": c.rstrip(" .") + rng.choice(ADDITIONS) + ".", "evidence": e,
                          "gold": "NOT ENOUGH INFO", "type": "addition", "original": c})
            counts["addition"] += 1
        if len(items) >= n:
            break
    return items


def source_vitaminc(data: str, split: str) -> list[dict]:
    rows = [json.loads(l) for l in open(Path(data) / f"{split}.jsonl") if l.strip()]
    return [{"claim": r["claim"], "evidence": r["evidence"]} for r in rows if r["label"] == "SUPPORTS"]


def source_agent(results: str) -> list[dict]:
    pairs = []
    for line in Path(results).read_text().splitlines():
        r = json.loads(line)
        ver = (r.get("result") or r).get("verification") or {}
        for v in ver.get("verdicts", []):
            if v.get("label") == "SUPPORTS" and v.get("decided_by") not in ("local", "rules") and (v.get("quote") or v.get("evidence")):
                pairs.append({"claim": v["claim"], "evidence": v.get("evidence") or v.get("quote")})
    return pairs


def build(a) -> None:
    if a.source == "vitaminc":
        pairs = source_vitaminc(a.data, a.split)
        rows = [json.loads(l) for l in open(Path(a.data) / "train.jsonl") if l.strip()][:60000]
        pool = entity_pool(rows)
    else:
        pairs = source_agent(a.results)
        pool = entity_pool([{"evidence": p["evidence"]} for p in pairs])
    items = build_items(pairs, a.n, a.seed, pool)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(i) for i in items) + "\n")
    by = defaultdict(int)
    for i in items:
        by[i["type"]] += 1
    print(json.dumps({"items": len(items), "by_type": by, "out": a.out}))


async def run_checker(name: str, items: list[dict], vs: VerifierSettings) -> list[dict]:
    texts = {f"bench://{k}": it["evidence"] for k, it in enumerate(items)}
    fetcher = StaticPages(texts)
    claude = None
    if name != "local":
        from veriloop.claude import Claude

        claude = Claude(max_concurrency=8)
    if name == "local":
        eng = build_engine(vs, None, fetcher=fetcher, use_llm=False)
    elif name == "cascade":
        eng = build_engine(vs, claude, fetcher=fetcher)
    else:  # one Claude tier alone, e.g. "llm:sonnet"
        from dataclasses import replace

        from veriloop.factory import parse_tiers

        tier = name.split(":", 1)[1]
        spec = next(t for t in parse_tiers(vs.llm_tiers) if t[0] == tier)
        vs2 = replace(vs, local_verifier="none", llm_tiers=f"{spec[0]}={spec[1]}", audit_rate=0.0)
        eng = build_engine(vs2, claude, fetcher=fetcher, policy=Policy(local_support=NEVER, local_refute=NEVER))
    eng.decomposer = None
    eng.cascade.max_llm_calls, eng.cascade.max_cost = 10**9, 10**9
    eng.cascade.trace_path = None
    claims = [Claim(id=k, text=it["claim"], urls=[f"bench://{k}"]) for k, it in enumerate(items)]
    t0 = time.time()
    res = await eng.verify_claims(claims)
    secs = time.time() - t0
    out = []
    for it, v in zip(items, res.verdicts):
        out.append({"type": it["type"], "gold": it["gold"], "pred": v.label, "decided_by": v.decided_by,
                    "cost": v.cost_usd})
    out.append({"_seconds": secs, "_cost": claude.total_cost if claude else 0.0})
    return out


def summarize(rows: list[dict]) -> dict:
    meta = rows[-1]
    rows = rows[:-1]
    by = defaultdict(list)
    for r in rows:
        by[r["type"]].append(r)
    caught = {}
    for t, rs in sorted(by.items()):
        if t == "original":
            continue
        k = sum(r["pred"] != "SUPPORTS" for r in rs)
        exact = sum(r["pred"] == r["gold"] for r in rs)
        caught[t] = {"n": len(rs), "caught": round(k / len(rs), 4), "exact_label": round(exact / len(rs), 4)}
    errs = [r for r in rows if r["gold"] != "SUPPORTS"]
    miss = sum(r["pred"] == "SUPPORTS" for r in errs)
    orig = by.get("original", [])
    fa = sum(r["pred"] != "SUPPORTS" for r in orig)
    dec = defaultdict(int)
    for r in rows:
        dec[r["decided_by"].split("(")[0]] += 1
    return {"n": len(rows), "errors_planted": len(errs), "caught_overall": round(1 - miss / max(1, len(errs)), 4),
            "miss_rate": round(miss / max(1, len(errs)), 4),
            "miss_rate_upper_95": round(clopper_pearson_upper(miss, len(errs)), 4),
            "false_alarm_rate": round(fa / max(1, len(orig)), 4), "by_type": caught,
            "decided_by": dict(dec), "cost_per_claim": round(meta["_cost"] / max(1, len(rows)), 6),
            "ms_per_claim": round(1000 * meta["_seconds"] / max(1, len(rows)), 1)}


async def run(a) -> None:
    items = [json.loads(l) for l in Path(a.bench).read_text().splitlines() if l.strip()]
    if a.limit:
        items = items[: a.limit]
    vs = VerifierSettings.from_env()
    if a.policy:
        vs.policy_path = vs.local_policy_path = a.policy
    report = {"bench": a.bench, "items": len(items)}
    for name in a.checkers.split(","):
        rows = await run_checker(name, items, vs)
        report[name] = summarize(rows)
        print(name, json.dumps(report[name]), file=sys.stderr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", choices=["vitaminc", "agent"], default="vitaminc")
    b.add_argument("--data", default="data/vitaminc")
    b.add_argument("--split", default="test")
    b.add_argument("--results", default="results/eval/runs.jsonl")
    b.add_argument("--n", type=int, default=800)
    b.add_argument("--seed", type=int, default=3)
    b.add_argument("--out", default="data/inject/vitaminc.jsonl")
    r = sub.add_parser("run")
    r.add_argument("--bench", default="data/inject/vitaminc.jsonl")
    r.add_argument("--checkers", default="local,cascade", help="local | cascade | llm:<tier name>, comma separated")
    r.add_argument("--policy", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--out", default="results/inject/report.json")
    a = p.parse_args()
    build(a) if a.cmd == "build" else asyncio.run(run(a))


if __name__ == "__main__":
    main()
