# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Find the passages of a page that bear on a claim.

Pages are split into overlapping windows of sentences (table rows and list items stay intact). Passages are
ranked by three signals fused with reciprocal rank fusion (RRF):

1. BM25 over words (always available, no model);
2. a dense bi-encoder (sentence-transformers; our fine-tuned retriever from ``training/train_retriever.py``),
   when installed and configured;
3. numeric overlap: passages that contain the claim's numbers, years or dates, in any normalized form. A
   claim's numbers are what most often goes wrong, so the passage that holds the conflicting number must be
   found even when the surrounding words differ.
"""
from __future__ import annotations

import logging
import math
import re
from functools import lru_cache

from .textnum import numeric_keys

log = logging.getLogger(__name__)
_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("a an the of in on at to for by with from and or as is was were be been are it its this that these those "
            "which who has have had not no but than then into over under about also".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def split_sentences(text: str) -> list[str]:
    out = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        if block.count("|") >= 2 or len(block) < 300:
            out.append(block)
            continue
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", block) if s.strip()]
    return out


def passages(text: str, window: int = 3, stride: int = 2, max_words: int = 140) -> list[str]:
    sents = split_sentences(text)
    if not sents:
        return []
    out, i = [], 0
    while i < len(sents):
        chunk, words = [], 0
        for s in sents[i: i + window]:
            n = len(s.split())
            if chunk and words + n > max_words:
                break
            chunk.append(s)
            words += n
        p = " ".join(chunk)
        if len(p.split()) > max_words * 2:  # a giant single "sentence": cut it
            ws = p.split()
            out += [" ".join(ws[k: k + max_words]) for k in range(0, len(ws), max_words)]
        else:
            out.append(p)
        i += max(1, min(stride, len(chunk)))
    return list(dict.fromkeys(out))


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.N = len(docs)
        self.avgdl = sum(len(d) for d in docs) / self.N if self.N else 0.0
        df: dict[str, int] = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [{t: d.count(t) for t in set(d)} for d in docs]

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for d, tf in zip(self.docs, self.tf):
            s, dl = 0.0, len(d)
            for q in query:
                f = tf.get(q)
                if f:
                    s += self.idf[q] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out.append(s)
        return out


@lru_cache(maxsize=2)
def _load_dense(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    fused: dict[int, float] = {}
    for r in rankings:
        for rank, idx in enumerate(r):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return fused


class Retriever:
    def __init__(self, dense_model: str | None = None):
        self.dense_name = dense_model
        self._dense = None
        if dense_model:
            try:
                self._dense = _load_dense(dense_model)
            except Exception as e:  # missing package or weights: degrade to BM25 + numeric
                log.warning("dense retriever %s unavailable (%s); using BM25 + numeric overlap", dense_model, e)

    @property
    def name(self) -> str:
        return "bm25+num" + ("+dense" if self._dense is not None else "")

    def top_k(self, claim: str, docs: list[str], k: int = 3) -> list[tuple[str, float]]:
        if not docs:
            return []
        q = tokenize(claim)
        bm = BM25([tokenize(d) for d in docs]).scores(q)
        rankings = [sorted(range(len(docs)), key=lambda i: -bm[i])]
        keys = {x for x in numeric_keys(claim) if len(x) > 1}
        if keys:
            overlap = [len(keys & numeric_keys(d)) for d in docs]
            if any(overlap):
                rankings.append([i for i in sorted(range(len(docs)), key=lambda i: -overlap[i]) if overlap[i] > 0])
        if self._dense is not None:
            emb = self._dense.encode([claim] + docs, normalize_embeddings=True, convert_to_numpy=True)
            sims = (emb[1:] @ emb[0]).tolist()
            rankings.append(sorted(range(len(docs)), key=lambda i: -sims[i]))
        fused = rrf(rankings)
        best = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [(docs[i], fused[i]) for i in best]
