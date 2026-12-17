# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""Semi-synthetic study of the cascade: REAL local-tier outputs, SIMULATED Claude tiers.

Used to study the calibration procedure before API runs exist: how many claims must go to Claude to certify a
given miss rate, and whether the certified bound holds on held-out claims. The Claude tiers are simulated with
stated accuracies and confidence behaviour; their numbers are assumptions, not measurements, and must be
replaced by `training/calibrate.py collect` records from real API calls.

    python -m evaluation.simulate_cascade --records data/calibration/records_local.jsonl --out results/sim/cascade_sim.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from veriloop.conformal import load_records, ltt_calibrate, pareto, validity_check
from veriloop.pricing import price
from veriloop.types import LABELS


def per_claim_cost(model: str, in_tokens: int = 6000, out_tokens: int = 120) -> float:
    p = price(model)
    return (in_tokens * p.input + out_tokens * p.output) / 1e6


def add_tier(recs: list[dict], name: str, acc: float, cost: float, rng: random.Random, ground_rate: float = 0.97) -> None:
    for r in recs:
        g = r["gold"]
        right = rng.random() < acc
        lab = g if right else rng.choice([l for l in LABELS if l != g])
        conf = rng.betavariate(8, 1.6) if right else rng.betavariate(3, 2.2)
        grounded = (rng.random() < ground_rate) if (lab == "SUPPORTS" and g == "SUPPORTS") else (
            (rng.random() < 0.5) if lab == "SUPPORTS" else None)  # wrong SUPPORTS are often caught as ungrounded
        r["outputs"][name] = {"label": lab, "confidence": round(conf, 4), "grounded": grounded, "cost_usd": cost,
                              "error": None}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--records", required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--out", default="results/sim/cascade_sim.json")
    a = p.parse_args()
    base = load_records(a.records)
    c_h, c_s = per_claim_cost("claude-haiku-5-5"), per_claim_cost("claude-sonnet-5-5")
    scenarios = [("weaker Claude tiers", 0.80, 0.90), ("stronger Claude tiers", 0.88, 0.95)]
    out = {"note": "local tier = real model outputs; Claude tiers SIMULATED with the stated accuracies",
           "cost_per_claim_assumed": {"haiku": c_h, "sonnet": c_s}, "alpha": a.alpha, "delta": a.delta, "scenarios": []}
    for name, ah, as_ in scenarios:
        rng = random.Random(7)
        recs = json.loads(json.dumps(base))
        add_tier(recs, "haiku", ah, c_h, rng)
        add_tier(recs, "sonnet", as_, c_s, rng)
        tiers = ["local", "haiku", "sonnet"]
        res = ltt_calibrate(recs, tiers, a.alpha, a.delta)
        pol = res["policy"]
        val = validity_check(recs, tiers, a.alpha, a.delta, a.trials)
        two = ltt_calibrate(recs, ["local", "sonnet"], a.alpha, a.delta)
        out["scenarios"].append({
            "name": name, "haiku_acc": ah, "sonnet_acc": as_, "certified": pol["certified"],
            "thresholds": {k: pol[k] for k in ("local_support", "local_refute", "local_nei", "llm")},
            "cascade": pol["stats"].get("calibration"), "all_to_sonnet": res.get("all_to_last_tier"),
            "two_tier_local_sonnet": two["policy"]["stats"].get("calibration"),
            "validity": val, "pareto": pareto(recs, tiers)[:40]})
        print(name, json.dumps({k: out["scenarios"][-1][k] for k in ("certified", "thresholds")}),
              json.dumps(out["scenarios"][-1]["cascade"]), json.dumps(val))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
