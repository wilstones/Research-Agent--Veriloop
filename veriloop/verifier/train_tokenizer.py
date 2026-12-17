# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Train a WordPiece tokenizer (16,000 pieces, lowercase) on the claims and evidence of the training split only.

    python -m verifier.train_tokenizer --data data/vitaminc --out models/pilot/tokenizer.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

from .data import SPECIALS


def iter_texts(path: Path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                yield r["claim"]
                yield r["evidence"]


def build(train_path: Path, vocab_size: int = 16000) -> Tokenizer:
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True, clean_text=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.decoder = decoders.WordPiece()
    trainer = trainers.WordPieceTrainer(vocab_size=vocab_size, special_tokens=SPECIALS, min_frequency=2)
    tok.train_from_iterator(iter_texts(train_path), trainer=trainer)
    return tok


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/vitaminc")
    p.add_argument("--out", default="models/pilot/tokenizer.json")
    p.add_argument("--vocab_size", type=int, default=16000)
    a = p.parse_args()
    tok = build(Path(a.data) / "train.jsonl", a.vocab_size)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(a.out)
    print(json.dumps({"vocab_size": tok.get_vocab_size(), "out": a.out}))


if __name__ == "__main__":
    main()
