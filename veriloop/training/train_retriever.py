# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Fine-tune the dense retriever (bi-encoder) that finds the evidence passage for a claim.

In-batch negatives (MultipleNegativesRankingLoss): each claim must rank its own evidence sentence above the
other evidence sentences in the batch. Training pairs are VitaminC claims with the evidence that SUPPORTS or
REFUTES them (both are "the relevant passage"). Evaluation: recall@1/@3 of the gold evidence among the
sentences of the same Wikipedia page (hard, realistic distractors), compared with BM25.

    python -m training.train_retriever --out models/retriever-veriloop
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from veriloop.retrieval import BM25, tokenize

from .data import load_vitaminc


def page_eval(rows: list[dict], scorer, k_list=(1, 3), max_q: int = 2000, seed: int = 0) -> dict:
    by_page: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.get("page") and r["evidence"] not in by_page[r["page"]]:
            by_page[r["page"]].append(r["evidence"])
    qs = [r for r in rows if r["label"] != "NOT ENOUGH INFO" and len(by_page.get(r.get("page"), [])) >= 5]
    random.Random(seed).shuffle(qs)
    qs = qs[:max_q]
    hits = {k: 0 for k in k_list}
    for r in qs:
        docs = by_page[r["page"]]
        order = scorer(r["claim"], docs)
        rank = order.index(docs.index(r["evidence"]))
        for k in k_list:
            hits[k] += rank < k
    return {f"recall@{k}": round(hits[k] / max(1, len(qs)), 4) for k in k_list} | {"queries": len(qs)}


def bm25_scorer(q, docs):
    s = BM25([tokenize(d) for d in docs]).scores(tokenize(q))
    return sorted(range(len(docs)), key=lambda i: -s[i])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--out", default="models/retriever-veriloop")
    p.add_argument("--max_pairs", type=int, default=150000)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64)
    a = p.parse_args()
    from sentence_transformers import InputExample, SentenceTransformer, losses
    from torch.utils.data import DataLoader

    import json as _j

    def with_page(split):
        rows = []
        for line in open(Path("data/vitaminc") / f"{split}.jsonl"):
            if line.strip():
                rows.append(_j.loads(line))
        return rows

    train = [r for r in with_page("train") if r["label"] != "NOT ENOUGH INFO"]
    random.Random(13).shuffle(train)
    train = train[: a.max_pairs]
    dev = with_page("dev")
    model = SentenceTransformer(a.base)

    def dense_scorer(q, docs):
        e = model.encode([q] + docs, normalize_embeddings=True, convert_to_numpy=True)
        s = (e[1:] @ e[0]).tolist()
        return sorted(range(len(docs)), key=lambda i: -s[i])

    before = {"bm25": page_eval(dev, bm25_scorer), "dense_base": page_eval(dev, dense_scorer)}
    print(json.dumps(before), flush=True)
    data = DataLoader([InputExample(texts=[r["claim"], r["evidence"]]) for r in train], shuffle=True,
                      batch_size=a.batch_size)
    model.fit(train_objectives=[(data, losses.MultipleNegativesRankingLoss(model))], epochs=a.epochs,
              warmup_steps=int(0.06 * len(data)), show_progress_bar=True)
    model.save(a.out)
    after = page_eval(dev, dense_scorer)
    res = {**before, "dense_finetuned": after, "pairs": len(train)}
    Path("results/retriever").mkdir(parents=True, exist_ok=True)
    Path("results/retriever/eval.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
