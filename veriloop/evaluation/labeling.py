# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""Human labels: the ground truth for calibration and for validating the judge.

    python -m evaluation.labeling export --runs results/eval/runs.jsonl --n 300 --out data/labels/to_label.csv
    # two people fill columns label_a and label_b independently with S (supported), R (refuted), N (not enough info)
    python -m evaluation.labeling agree --csv data/labels/labeled.csv
    # after resolving disagreements in a column "gold":
    python -m evaluation.labeling to-calibration --csv data/labels/labeled.csv --out data/labels/calibration.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

MAP = {"S": "SUPPORTS", "R": "REFUTES", "N": "NOT ENOUGH INFO"}


def export(a) -> None:
    rows = []
    for line in Path(a.runs).read_text().splitlines():
        r = json.loads(line)
        ver = (r.get("result") or {}).get("verification") or {}
        for v in ver.get("verdicts", []):
            for u in v.get("urls", [])[:1]:
                rows.append({"run": f"{r['query_id']}-{r['config']}-{r['repeat']}", "claim": v["claim"], "url": u,
                             "evidence_hint": (v.get("quote") or v.get("evidence") or "")[:400],
                             "label_a": "", "label_b": ""})
    random.Random(a.seed).shuffle(rows)
    seen, out = set(), []
    for r in rows:
        if r["claim"] not in seen:
            seen.add(r["claim"])
            out.append(r)
        if len(out) >= a.n:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["claim"])
        w.writeheader()
        w.writerows(out)
    print(json.dumps({"exported": len(out), "out": a.out,
                      "note": "label from the page at the URL; the evidence hint may be wrong or incomplete"}))


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree(a) -> None:
    rows = [r for r in csv.DictReader(open(a.csv)) if r.get("label_a") and r.get("label_b")]
    la = [r["label_a"].strip().upper()[:1] for r in rows]
    lb = [r["label_b"].strip().upper()[:1] for r in rows]
    print(json.dumps({"pairs": len(rows), "raw_agreement": round(sum(x == y for x, y in zip(la, lb)) / max(1, len(rows)), 4),
                      "cohens_kappa": round(kappa(la, lb), 4) if rows else None,
                      "binary_kappa_supported_vs_not": round(kappa([x == "S" for x in la], [y == "S" for y in lb]), 4) if rows else None}))


def to_calibration(a) -> None:
    n = 0
    with open(a.out, "w") as fh:
        for r in csv.DictReader(open(a.csv)):
            g = (r.get("gold") or (r["label_a"] if r.get("label_a") == r.get("label_b") else "")).strip().upper()[:1]
            if g in MAP:
                fh.write(json.dumps({"claim": r["claim"], "urls": [r["url"]], "gold": MAP[g]}) + "\n")
                n += 1
    print(json.dumps({"claims": n, "out": a.out}))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--runs", default="results/eval/runs.jsonl")
    e.add_argument("--n", type=int, default=300)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", default="data/labels/to_label.csv")
    g = sub.add_parser("agree")
    g.add_argument("--csv", required=True)
    t = sub.add_parser("to-calibration")
    t.add_argument("--csv", required=True)
    t.add_argument("--out", default="data/labels/calibration.jsonl")
    a = p.parse_args()
    {"export": export, "agree": agree, "to-calibration": to_calibration}[a.cmd](a)


if __name__ == "__main__":
    main()
