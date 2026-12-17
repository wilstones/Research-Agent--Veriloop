# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
"""Trained model on long, page-like evidence: does it still find the evidence sentence?

VitaminC gives one evidence sentence per claim; web pages have many. Each test claim's evidence sentence is hidden
among 8-15 sentences from other articles, the page is cut into passages, the retriever picks the top 4, and the
trained model decides from them (as in the cascade). Reports accuracy and, at several thresholds, how many claims
the model would settle alone and how many of those were wrong.

    python scripts/eval_long_pages.py --models models/pilot models/pilot-v2 --n 1500 --out results/long_pages.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from veriloop.cascade import local_claim_probs  # noqa: E402
from veriloop.local import PilotBackend  # noqa: E402
from veriloop.retrieval import Retriever, passages  # noqa: E402
from veriloop.types import LABELS  # noqa: E402

PASSAGES = {
    "gold_sentence_only": None,
    "3_sentences_140_words": dict(window=3, stride=2, max_words=140),
    "2_sentences_70_words": dict(window=2, stride=1, max_words=70),
    "1_sentence": dict(window=1, stride=1, max_words=80),
}


def _fix(s: str) -> str:
    s = s.strip()
    return s if s[-1:] in ".!?" else s + "."


async def evaluate(model: str, rows: list[dict], pages: list[str]) -> dict:
    be, ret, out = PilotBackend(model, threads=2), Retriever(), {}
    for name, cfg in PASSAGES.items():
        pairs, owner = [], []
        for i, (r, pg) in enumerate(zip(rows, pages)):
            top = [(r["evidence"], 1.0)] if cfg is None else ret.top_k(r["claim"], passages(pg, **cfg), 4)
            for t, _ in top:
                pairs.append((r["claim"], t))
                owner.append(i)
        probs = await be.score(pairs)
        per: list[list[dict]] = [[] for _ in rows]
        for i, p in zip(owner, probs):
            per[i].append(p)
        res = []
        for r, pp in zip(rows, per):
            cp = local_claim_probs(pp)[0]
            res.append((r["label"], max(LABELS, key=lambda l: cp[l]), cp))
        m = {"accuracy": round(sum(g == t for g, t, _ in res) / len(res), 4)}
        for tau in (0.9, 0.8, 0.7):
            dec = [(g, t) for g, t, cp in res if t != "NOT ENOUGH INFO" and cp[t] >= tau]
            m[f"settles_alone@{tau}"] = round(len(dec) / len(res), 3)
            m[f"wrong_when_settling@{tau}"] = round(sum(g != t for g, t in dec) / max(1, len(dec)), 3)
            m[f"false_accepts@{tau}"] = sum(1 for g, t in dec if t == "SUPPORTS" and g != "SUPPORTS")
        out[name] = m
        print(json.dumps({"model": model, "passages": name, **m}), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["models/pilot"])
    ap.add_argument("--data", default="data/vitaminc/test.jsonl")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results/long_pages.json")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    pool = [r["evidence"] for r in rows[a.n: a.n + 20000]]
    rows = rows[: a.n]
    pages = []
    for r in rows:
        d = [_fix(x) for x in rng.sample(pool, rng.randint(8, 15))]
        d.insert(rng.randint(0, len(d)), _fix(r["evidence"]))
        pages.append(" ".join(d))
    result = {"n": a.n, "seed": a.seed, "models": {m: asyncio.run(evaluate(m, rows, pages)) for m in a.models}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
