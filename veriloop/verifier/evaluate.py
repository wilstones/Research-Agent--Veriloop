# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Evaluate the pilot verifier on the full VitaminC test set.

    python -m verifier.evaluate --art models/pilot --data data/vitaminc --out results/pilot

Reports accuracy, macro F1, per-class recall, confusion matrix, real vs synthetic revisions, calibration (ECE)
before and after temperature scaling fitted on held-out validation examples, and two stress tests:

* contrastive: claims that appear with several evidence sentences leading to different labels; a model that
  ignores the evidence scores 0% here by construction;
* changed numbers: correctly supported claims whose number also appears in the evidence get that number
  changed (years +3, other values x1.5); a good verifier must stop saying SUPPORTS.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from veriloop.textnum import extract_quantities, fmt_value, numeric_keys

from .data import LABELS, load_jsonl
from .predict import Verifier
from .train import encode_split, predict_logits


def macro_f1(y: list[int], p: list[int], k: int = 3) -> tuple[float, list[float], list[float]]:
    f1s, recalls, precisions = [], [], []
    for c in range(k):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        recalls.append(rec)
        precisions.append(prec)
    return sum(f1s) / k, recalls, precisions


def ece(probs: torch.Tensor, y: torch.Tensor, bins: int = 15) -> float:
    conf, pred = probs.max(-1)
    correct = (pred == y).float()
    total = 0.0
    edges = torch.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return total


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    t = torch.zeros(1, requires_grad=True)  # log temperature
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp().item())


HEDGE_WORDS = ("more than", "less than", "over", "under", "about", "around", "approximately", "at least", "at most",
               "nearly", "almost", "up to", "fewer than", "roughly", "between", "some")


def change_number(claim: str, evidence: str, rng: random.Random) -> str | None:
    """Change one claim number that also appears in the evidence. Skips hedged claims and ranges."""
    low = claim.lower()
    if any(h in low for h in HEDGE_WORDS):
        return None
    ev_keys = numeric_keys(evidence)
    cands = [q for q in extract_quantities(claim) if q.kind in ("number", "percent", "money", "year")
             and q.canonical in ev_keys and q.hedge == "="]
    if not cands:
        return None
    q = rng.choice(cands)
    num_txt = q.raw
    import re
    m = re.search(r"\d[\d,]*(?:\.\d+)?", num_txt)
    if not m:
        return None
    digits = m.group(0)
    v = float(digits.replace(",", ""))
    if q.kind == "year":
        new = str(int(v) + 3)
    else:
        nv = v * 1.5
        new = fmt_value(round(nv)) if v == int(v) else f"{nv:.{len(digits.split('.')[-1])}f}"
        if "," in digits and nv >= 1000:
            new = f"{int(round(nv)):,}"
    if new == digits:
        return None
    return claim[: q.start] + num_txt.replace(digits, new, 1) + claim[q.end:]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--art", default="models/pilot")
    p.add_argument("--data", default="data/vitaminc")
    p.add_argument("--out", default="results/pilot")
    p.add_argument("--cache", default="data/cache/pilot")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--calib_n", type=int, default=10000)
    p.add_argument("--write_temperature", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v = Verifier(a.art)
    tok_path = str(Path(a.art) / "tokenizer.json")
    max_len = v.model.cfg.max_len

    test_rows = load_jsonl(Path(a.data) / "test.jsonl")
    test = encode_split(test_rows, tok_path, max_len, Path(a.cache) / "test.pt")
    logits = predict_logits(v.model, test)
    y = torch.tensor([t[3] for t in test])
    pred = logits.argmax(-1)
    acc = (pred == y).float().mean().item()
    f1, rec, prec = macro_f1(y.tolist(), pred.tolist())
    conf = [[int(((y == i) & (pred == j)).sum()) for j in range(3)] for i in range(3)]
    by_type = defaultdict(list)
    for r, ok in zip(test_rows, (pred == y).tolist()):
        by_type[r.get("revision_type", "?")].append(ok)

    # calibration: fit T on validation rows after the checkpoint-selection subset
    dev_rows = load_jsonl(Path(a.data) / "dev.jsonl")
    sel = int(v.config.get("dev_limit", 3000))
    calib_rows = dev_rows[sel: sel + a.calib_n]
    calib = encode_split(calib_rows, tok_path, max_len, Path(a.cache) / f"calib_{sel}_{a.calib_n}.pt")
    c_logits = predict_logits(v.model, calib)
    c_y = torch.tensor([t[3] for t in calib])
    temp = fit_temperature(c_logits, c_y)
    probs_raw = logits.softmax(-1)
    probs_t = (logits / temp).softmax(-1)
    calibration = {"temperature": round(temp, 4), "ece_test_raw": round(ece(probs_raw, y), 4),
                   "ece_test_scaled": round(ece(probs_t, y), 4),
                   "ece_calib_raw": round(ece(c_logits.softmax(-1), c_y), 4),
                   "ece_calib_scaled": round(ece((c_logits / temp).softmax(-1), c_y), 4)}

    # contrastive groups
    groups = defaultdict(list)
    for i, r in enumerate(test_rows):
        groups[r["claim"]].append(i)
    contrast = [ix for ix in groups.values() if len({test_rows[i]["label"] for i in ix}) > 1]
    all_right = sum(all(pred[i] == y[i] for i in ix) for ix in contrast)

    # changed numbers
    rng = random.Random(7)
    pert_src, pert_pairs = [], []
    for i, r in enumerate(test_rows):
        if r["label"] == "SUPPORTS" and pred[i].item() == 0:
            new = change_number(r["claim"], r["evidence"], rng)
            if new:
                pert_src.append(i)
                pert_pairs.append((new, r["evidence"]))
    pert = v.probs(pert_pairs) if pert_pairs else []
    pert_pred = [max(range(3), key=lambda k: row[k]) for row in pert]
    caught = sum(1 for k in pert_pred if k != 0)
    examples = []
    for (c, e), k in list(zip(pert_pairs, pert_pred))[:8]:
        examples.append({"claim": c, "evidence": e, "prediction": LABELS[k]})

    res = {
        "test_size": len(test), "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
        "recall": dict(zip(LABELS, [round(x, 4) for x in rec])),
        "precision": dict(zip(LABELS, [round(x, 4) for x in prec])),
        "confusion_matrix": {"rows_true_cols_pred": LABELS, "counts": conf},
        "errors": int((pred != y).sum()), "refutes_predicted_supports": conf[1][0],
        "accuracy_by_revision_type": {k: round(sum(v_) / len(v_), 4) for k, v_ in by_type.items()},
        "calibration": calibration,
        "contrastive": {"groups": len(contrast), "all_correct": all_right,
                        "rate": round(all_right / len(contrast), 4) if contrast else None},
        "changed_numbers": {"n": len(pert_pairs), "caught": caught,
                            "to_refutes": sum(1 for k in pert_pred if k == 1),
                            "to_nei": sum(1 for k in pert_pred if k == 2),
                            "rate": round(caught / len(pert_pairs), 4) if pert_pairs else None,
                            "examples": examples},
    }
    (out / "eval_results.json").write_text(json.dumps(res, indent=2))
    if a.write_temperature:
        cfgp = Path(a.art) / "config.json"
        cfg = json.loads(cfgp.read_text())
        cfg["temperature"] = round(temp, 4)
        cfgp.write_text(json.dumps(cfg, indent=2))
    print(json.dumps({k: res[k] for k in ("accuracy", "macro_f1", "recall", "calibration", "contrastive")}, indent=2))
    print(json.dumps({k: v_ for k, v_ in res["changed_numbers"].items() if k != "examples"}))


if __name__ == "__main__":
    main()
