# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Training data for the transfer-learned verifier.

All sets are converted to rows {"claim", "evidence", "label"} with labels SUPPORTS / REFUTES / NOT ENOUGH INFO.

* vitaminc   : local jsonl (data/vitaminc) or Hugging Face ``tals/vitaminc``
* fever      : Hugging Face ``copenlu/fever_gold_evidence`` (claims with gold evidence sentences)
* hardneg    : data/hard_negatives/train.jsonl (training/hard_negatives.py)
* jsonl:PATH : any file in the same format, e.g. distilled agent claims (training/distill.py)
"""
from __future__ import annotations

import json
import random
from pathlib import Path

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
_FEVER_MAP = {"SUPPORTS": "SUPPORTS", "REFUTES": "REFUTES", "NOT ENOUGH INFO": "NOT ENOUGH INFO",
              "SUPPORTED": "SUPPORTS", "REFUTED": "REFUTES", "NEI": "NOT ENOUGH INFO"}


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if r.get("label") in LABELS and r.get("claim") and r.get("evidence"):
                    out.append({"claim": r["claim"], "evidence": r["evidence"], "label": r["label"],
                                **{k: r[k] for k in ("kind", "revision_type", "case_id") if k in r}})
                if limit and len(out) >= limit:
                    break
    return out


def load_vitaminc(split: str, root: str = "data/vitaminc", limit: int | None = None) -> list[dict]:
    p = Path(root) / f"{split}.jsonl"
    if p.exists():
        return read_jsonl(p, limit)
    from datasets import load_dataset  # pragma: no cover - network path

    ds = load_dataset("tals/vitaminc", split={"dev": "validation"}.get(split, split))
    rows = [{"claim": r["claim"], "evidence": r["evidence"], "label": r["label"]} for r in ds]
    return rows[:limit] if limit else rows


def load_fever(split: str, limit: int | None = None) -> list[dict]:
    from datasets import load_dataset  # pragma: no cover - network path

    name = {"train": "train", "dev": "validation", "test": "test"}[split]
    ds = load_dataset("copenlu/fever_gold_evidence", split=name)
    rows = []
    for r in ds:
        ev = r.get("evidence") or []
        text = " ".join(e[2] if isinstance(e, (list, tuple)) and len(e) > 2 else str(e) for e in ev)[:2000]
        lab = _FEVER_MAP.get(str(r.get("label", "")).upper())
        if lab and text.strip():
            rows.append({"claim": r["claim"], "evidence": text, "label": lab})
        if limit and len(rows) >= limit:
            break
    return rows


def load_set(name: str, split: str, limit: int | None = None) -> list[dict]:
    if name == "vitaminc":
        return load_vitaminc(split, limit=limit)
    if name == "fever":
        return load_fever(split, limit)
    if name == "hardneg":
        p = Path("data/hard_negatives") / f"{split}.jsonl"
        return read_jsonl(p, limit) if p.exists() else []
    if name.startswith("jsonl:"):
        return read_jsonl(name.split(":", 1)[1], limit)
    raise ValueError(f"unknown training set {name!r}")


def mixture(spec: str, split: str, seed: int = 13, limit_each: int | None = None) -> list[dict]:
    """'vitaminc:1.0,fever:0.5,hardneg:1.0' -> shuffled rows; weights below 1 subsample, above 1 repeat."""
    rng = random.Random(seed)
    rows: list[dict] = []
    for part in spec.split(","):
        name, _, w = part.strip().rpartition(":") if part.count(":") > (1 if part.startswith("jsonl:") else 0) else (part.strip(), "", "1")
        name = name or part.strip()
        weight = float(w or 1)
        data = load_set(name, split, limit_each)
        k = int(len(data) * weight)
        if weight <= 1:
            pick = rng.sample(data, k) if k < len(data) else list(data)
        else:
            pick = data * int(weight) + rng.sample(data, k - len(data) * int(weight))
        for r in pick:
            r.setdefault("source", name)
        rows += pick
    rng.shuffle(rows)
    return rows
