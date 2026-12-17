# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Load the trained pilot verifier and score (claim, evidence) pairs. This is what VeriLoop's Tier 1 calls.

    from verifier.predict import Verifier
    v = Verifier("models/pilot")
    v.check("The movie will be released on 25 November 2015.", "Columbia Pictures will release it on November 20, 2015.")
    # {'label': 'REFUTES', 'confidence': 0.61, 'probs': {...}}
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .data import LABELS, PairEncoder
from .model import ModelConfig, PilotVerifierModel
from .train import collate


class Verifier:
    def __init__(self, art_dir: str | Path = "models/pilot", threads: int | None = None):
        art = Path(art_dir)
        cfg = json.loads((art / "config.json").read_text())
        self.config = cfg
        self.tok = Tokenizer.from_file(str(art / "tokenizer.json"))
        mcfg = ModelConfig(**cfg["model"])
        self.enc = PairEncoder(self.tok, mcfg.max_len)
        self.model = PilotVerifierModel(mcfg)
        self.model.load_state_dict(torch.load(art / "model.pt", map_location="cpu"))
        self.model.eval()
        self.temperature = float(cfg.get("temperature", 1.0))
        self._lock = threading.Lock()  # torch modules are not re-entrant across threads
        if threads:
            torch.set_num_threads(threads)

    @torch.no_grad()
    def probs(self, pairs: list[tuple[str, str]], batch_size: int = 128) -> list[list[float]]:
        items = []
        for c, e in pairs:
            x = self.enc.encode(c, e)
            items.append((x.ids, x.seg, x.match, 0))
        out: list[list[float]] = [None] * len(items)  # type: ignore[list-item]
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        with self._lock:
            for k in range(0, len(order), batch_size):
                b = order[k: k + batch_size]
                ids, seg, mask, match, _ = collate([items[i] for i in b])
                p = (self.model(ids, seg, mask, match).float() / self.temperature).softmax(-1).tolist()
                for i, row in zip(b, p):
                    out[i] = row
        return out

    def check_many(self, pairs: list[tuple[str, str]]) -> list[dict]:
        res = []
        for row in self.probs(pairs):
            k = max(range(len(LABELS)), key=lambda i: row[i])
            res.append({"label": LABELS[k], "confidence": round(row[k], 4),
                        "probs": {l: round(v, 4) for l, v in zip(LABELS, row)}})
        return res

    def check(self, claim: str, evidence: str) -> dict:
        return self.check_many([(claim, evidence)])[0]
