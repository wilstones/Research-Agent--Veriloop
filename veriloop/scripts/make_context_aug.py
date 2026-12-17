# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
"""Training data for local model v2: VitaminC pairs whose evidence sentence sits among 1-2 sentences from other
articles (at most ~75 words), so the 128-token model learns to find evidence inside page-like passages.

    python scripts/make_context_aug.py --out data/aug_context.jsonl
    python -m verifier.train --init models/pilot --out models/pilot-v2 --tokenizer models/pilot/tokenizer.json \\
        --extra data/aug_context.jsonl:1 --extra data/hard_negatives/train.jsonl:1 --replay 0.35 \\
        --max_steps 3000 --lr 2e-4 --warmup 0.02 --eval_every 500 --threads 2
"""
import argparse
import json
import random


def fix(s: str) -> str:
    s = s.strip()
    return s if s[-1:] in ".!?" else s + "."


def build_window(evidence: str, pool: list[str], rng: random.Random, max_words: int = 75) -> str:
    """Place the evidence sentence among 1-2 sentences from other rows, in a random position.

    The evidence sentence is always kept whole; filler sentences are dropped if the window would exceed
    max_words. The label of the pair does not change, because the evidence is still present and the filler
    comes from unrelated articles.
    """
    ev, filler = fix(evidence), fix(rng.choice(pool))
    window = [ev, filler] if rng.random() < 0.5 else [filler, ev]
    if rng.random() < 0.3:
        window.insert(rng.randint(0, 2), fix(rng.choice(pool)))
    text = " ".join(window)
    if len(text.split()) > max_words:
        n_ev = len(ev.split())
        text = ev if n_ev > max_words - 15 else " ".join(w for w in window if w == ev or n_ev + len(w.split()) <= max_words)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vitaminc/train.jsonl")
    ap.add_argument("--out", default="data/aug_context.jsonl")
    ap.add_argument("--n", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    pool = [r["evidence"] for r in rng.sample(rows, 50000)]
    with open(a.out, "w", encoding="utf-8") as out:
        for r in rng.sample(rows, a.n):
            text = build_window(r["evidence"], pool, rng)
            out.write(json.dumps({"claim": r["claim"], "evidence": text, "label": r["label"]}) + "\n")

if __name__ == "__main__":
    main()
