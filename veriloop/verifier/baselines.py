# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Classical baselines on VitaminC: always-SUPPORTS, TF-IDF claim-only, TF-IDF claim + evidence (+ overlap).

    python -m verifier.baselines --data data/vitaminc --out results/pilot/baselines.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .data import LABEL2ID, load_jsonl


def overlap_features(rows):
    """Hand-built claim/evidence overlap: word coverage, Jaccard, unmatched claim words, number agreement, negation."""
    from scipy.sparse import csr_matrix

    from veriloop.retrieval import tokenize
    from veriloop.rules import NEGATIONS
    from veriloop.textnum import check_numbers

    feats = []
    for r in rows:
        c, e = set(tokenize(r["claim"])), set(tokenize(r["evidence"]))
        num = check_numbers(r["claim"], r["evidence"])
        neg = bool(NEGATIONS.search(r["claim"])) != bool(NEGATIONS.search(r["evidence"]))
        feats.append([len(c & e) / max(1, len(c)), len(c & e) / max(1, len(c | e)), min(len(c - e), 10) / 10,
                      num.status == "match", num.status == "missing", num.status == "conflict", num.n_claim > 0, neg])
    return csr_matrix(np.array(feats, dtype=float))


def _y(rows):
    return np.array([LABEL2ID[r["label"]] for r in rows])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/vitaminc")
    p.add_argument("--out", default="results/pilot/baselines.json")
    p.add_argument("--max_features", type=int, default=200000)
    a = p.parse_args()
    tr = load_jsonl(Path(a.data) / "train.jsonl")
    te = load_jsonl(Path(a.data) / "test.jsonl")
    ytr, yte = _y(tr), _y(te)
    res = {}
    always = np.zeros_like(yte)
    res["always_supports"] = {"accuracy": accuracy_score(yte, always), "macro_f1": f1_score(yte, always, average="macro")}

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=a.max_features, sublinear_tf=True)
    vec.fit([r["claim"] for r in tr] + [r["evidence"] for r in tr])
    c_tr, c_te = vec.transform([r["claim"] for r in tr]), vec.transform([r["claim"] for r in te])
    e_tr, e_te = vec.transform([r["evidence"] for r in tr]), vec.transform([r["evidence"] for r in te])

    o_tr, o_te = overlap_features(tr), overlap_features(te)
    for name, xtr, xte in (
        ("tfidf_claim_only", c_tr, c_te),
        ("tfidf_claim_evidence", hstack([c_tr, e_tr, c_tr.multiply(e_tr), o_tr]).tocsr(),
         hstack([c_te, e_te, c_te.multiply(e_te), o_te]).tocsr()),
    ):
        clf = LogisticRegression(max_iter=1000, C=4.0)
        clf.fit(xtr, ytr)
        pr = clf.predict(xte)
        res[name] = {"accuracy": accuracy_score(yte, pr), "macro_f1": f1_score(yte, pr, average="macro")}
        print(name, res[name], flush=True)
    res = {k: {m: round(float(v), 4) for m, v in d.items()} for k, d in res.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
