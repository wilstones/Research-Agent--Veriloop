# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Tier 1: trained verifiers that run locally (no API calls).

* ``PilotBackend``: the 7.4M-parameter transformer trained from scratch on CPU (``verifier/``).
* ``HFBackend``: a Hugging Face cross-encoder, e.g. our transfer-learned DeBERTa-v3 (``training/``), or a
  zero-shot NLI checkpoint. NLI label names (entailment / contradiction / neutral) are mapped automatically.

Both return, for each (claim, passage) pair, probabilities over SUPPORTS / REFUTES / NOT ENOUGH INFO.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol

from .textnum import mark_missing_numbers
from .types import LABELS


class LocalBackend(Protocol):
    name: str
    version: str

    async def score(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]: ...


def label_index_map(id2label: dict) -> list[int]:
    names = {int(i): str(n).lower() for i, n in id2label.items()}

    def find(*keys):
        for i, n in names.items():
            if any(k in n for k in keys):
                return i
        raise ValueError(f"cannot map labels {names}")

    return [find("support", "entail"), find("refute", "contradict"), find("not enough", "neutral", "nei")]


class PilotBackend:
    def __init__(self, art_dir: str = "models/pilot", threads: int | None = None):
        from verifier.predict import Verifier

        self.v = Verifier(art_dir, threads=threads)
        self.name = "local:pilot"
        cfg = self.v.config
        self.version = f"pilot-step{cfg.get('best_step')}-T{cfg.get('temperature', 1.0)}"

    async def score(self, pairs):
        if not pairs:
            return []
        rows = await asyncio.to_thread(self.v.probs, pairs)
        return [dict(zip(LABELS, r)) for r in rows]


class HFBackend:
    def __init__(self, model_dir: str, device: str | None = None, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        cfg_path = Path(model_dir) / "veriloop_config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        self.pair_order = cfg.get("pair_order", "evidence_first")  # NLI convention: premise first
        self.mark_numbers = cfg.get("mark_numbers", False)
        self.temperature = float(cfg.get("temperature", 1.0))
        self.max_length = int(cfg.get("max_length", 320))
        self.idx = label_index_map(self.model.config.id2label)
        self.batch_size = batch_size
        self.name = f"local:{Path(model_dir).name}"
        self.version = f"{Path(model_dir).name}-T{self.temperature}"
        import threading

        self._lock = threading.Lock()

    def _score_sync(self, pairs):
        out = []
        with self._lock:
            for i in range(0, len(pairs), self.batch_size):
                chunk = pairs[i: i + self.batch_size]
                claims = [mark_missing_numbers(c, e) if self.mark_numbers else c for c, e in chunk]
                evid = [e for _, e in chunk]
                first, second = (evid, claims) if self.pair_order == "evidence_first" else (claims, evid)
                enc = self.tok(first, second, max_length=self.max_length, padding=True, return_tensors="pt",
                               truncation="only_first" if self.pair_order == "evidence_first" else "only_second"
                               ).to(self.device)
                with self.torch.no_grad():
                    logits = self.model(**enc).logits.float() / self.temperature
                p = logits.softmax(-1)[:, self.idx]
                p = (p / p.sum(-1, keepdim=True)).cpu().tolist()
                out += [dict(zip(LABELS, row)) for row in p]
        return out

    async def score(self, pairs):
        if not pairs:
            return []
        return await asyncio.to_thread(self._score_sync, pairs)


class LexicalBackend:
    """A model-free fallback used only when no trained model is available (tests, first start)."""

    name = "local:lexical"
    version = "lexical-1"

    async def score(self, pairs):
        from .retrieval import tokenize
        from .textnum import check_numbers

        out = []
        for c, e in pairs:
            ct, et = set(tokenize(c)), set(tokenize(e))
            cov = len(ct & et) / max(1, len(ct))
            num = check_numbers(c, e).status
            if num == "conflict":
                p = {"SUPPORTS": 0.1, "REFUTES": 0.6 * cov + 0.2, "NOT ENOUGH INFO": 0.0}
            else:
                s = cov * (0.95 if num in ("match", "none") else 0.5)
                p = {"SUPPORTS": s, "REFUTES": 0.05, "NOT ENOUGH INFO": 0.0}
            p["NOT ENOUGH INFO"] = max(0.0, 1 - p["SUPPORTS"] - p["REFUTES"])
            z = sum(p.values())
            out.append({k: v / z for k, v in p.items()})
        return out


def load_local(kind: str, path: str | None = None) -> LocalBackend:
    if kind == "pilot":
        return PilotBackend(path or "models/pilot")
    if kind == "hf":
        return HFBackend(path or "models/deberta-stage2")
    if kind == "lexical":
        return LexicalBackend()
    raise ValueError(f"unknown local verifier {kind!r} (pilot | hf | lexical)")
