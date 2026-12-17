# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""Statistics for the A-E comparison: per-query means, bootstrap CIs, paired Wilcoxon tests with Holm correction.

    python -m evaluation.stats --scores results/eval/scores.jsonl --out results/eval/stats.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ["trusted_error", "faithfulness", "flagged", "sentences", "completeness", "cost_total", "cost_verification"]


def bootstrap_ci(x: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not x:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(x) for _ in x) / len(x) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, prev = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k], prev = adj, adj
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores", default="results/eval/scores.jsonl")
    p.add_argument("--proposed", default="E")
    p.add_argument("--out", default="results/eval/stats.json")
    a = p.parse_args()
    from scipy.stats import wilcoxon

    rows = [json.loads(l) for l in Path(a.scores).read_text().splitlines() if l.strip()]
    per = defaultdict(lambda: defaultdict(list))  # config -> query -> values (one metric at a time below)
    res: dict = {"n_runs": len(rows), "metrics": {}}
    for metric in METRICS:
        per = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r.get(metric) is not None:
                per[r["config"]][r["query_id"]].append(r[metric])
        qmeans = {c: {q: float(np.mean(v)) for q, v in d.items()} for c, d in per.items()}
        summary = {}
        for c, d in sorted(qmeans.items()):
            vals = list(d.values())
            lo, hi = bootstrap_ci(vals)
            summary[c] = {"mean": float(np.mean(vals)) if vals else None, "ci95": [lo, hi], "queries": len(vals)}
        pv = {}
        if a.proposed in qmeans:
            for c in qmeans:
                if c == a.proposed:
                    continue
                common = sorted(set(qmeans[c]) & set(qmeans[a.proposed]))
                x = [qmeans[a.proposed][q] for q in common]
                y = [qmeans[c][q] for q in common]
                if len(common) >= 6 and any(abs(i - j) > 1e-12 for i, j in zip(x, y)):
                    pv[c] = float(wilcoxon(x, y).pvalue)
        res["metrics"][metric] = {"by_config": summary, "wilcoxon_vs_" + a.proposed: pv, "holm": holm(pv) if pv else {}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({m: {c: round(v["mean"], 4) if v["mean"] is not None else None for c, v in d["by_config"].items()}
                      for m, d in res["metrics"].items()}, indent=2))


if __name__ == "__main__":
    main()
