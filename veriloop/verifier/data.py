# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Data loading and input encoding for the from-scratch pilot verifier.

Each (claim, evidence) pair becomes ``[CLS] claim [SEP] evidence [SEP]`` plus two per-token feature rows:

* segment ids (0 = claim, 1 = evidence);
* match features, one of five values per token: special token, word also in the other text, word not in the
  other text, number also in the other text, number not in the other text. Numbers are compared after
  normalization ("9.8 million" = "9,800,000"; "25 November 2015" = "November 25, 2015"), using
  ``veriloop.textnum``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from veriloop.textnum import split_words, text_number_keys, word_number_keys

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
M_SPECIAL, M_WORD_IN, M_WORD_OUT, M_NUM_IN, M_NUM_OUT = range(5)


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def _match_rows(words: list[str], other_text: str, other_words: list[str]) -> list[int]:
    other_lower = {w.lower() for w in other_words}
    other_nums = text_number_keys(other_text)
    out = []
    for w, keys in zip(words, word_number_keys(words)):
        if keys is not None:
            out.append(M_NUM_IN if keys & other_nums else M_NUM_OUT)
        elif not any(ch.isalnum() for ch in w):
            out.append(M_WORD_IN)  # punctuation carries no signal
        else:
            out.append(M_WORD_IN if w.lower() in other_lower else M_WORD_OUT)
    return out


@dataclass
class Encoded:
    ids: list[int]
    seg: list[int]
    match: list[int]


class PairEncoder:
    def __init__(self, tokenizer, max_len: int = 128, claim_frac: float = 1 / 3):
        self.tok = tokenizer
        self.max_len = max_len
        self.claim_frac = claim_frac
        self.cls = tokenizer.token_to_id("[CLS]")
        self.sep = tokenizer.token_to_id("[SEP]")
        self.pad = tokenizer.token_to_id("[PAD]")

    def _pieces(self, words: list[str], feats: list[int]) -> tuple[list[int], list[int]]:
        if not words:
            return [], []
        enc = self.tok.encode(words, is_pretokenized=True, add_special_tokens=False)
        ids, match = [], []
        for tid, wid in zip(enc.ids, enc.word_ids):
            ids.append(tid)
            match.append(feats[wid] if wid is not None else M_SPECIAL)
        return ids, match

    def encode(self, claim: str, evidence: str) -> Encoded:
        cw, ew = split_words(claim), split_words(evidence)
        c_ids, c_m = self._pieces(cw, _match_rows(cw, evidence, ew))
        e_ids, e_m = self._pieces(ew, _match_rows(ew, claim, cw))
        budget = self.max_len - 3
        if len(c_ids) + len(e_ids) > budget:
            c_max = max(int(budget * self.claim_frac), budget - len(e_ids))
            c_ids, c_m = c_ids[:c_max], c_m[:c_max]
            e_ids, e_m = e_ids[: budget - len(c_ids)], e_m[: budget - len(c_ids)]
        ids = [self.cls] + c_ids + [self.sep] + e_ids + [self.sep]
        seg = [0] * (len(c_ids) + 2) + [1] * (len(e_ids) + 1)
        match = [M_SPECIAL] + c_m + [M_SPECIAL] + e_m + [M_SPECIAL]
        return Encoded(ids, seg, match)
