# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Evaluate a transfer-learned verifier (any folder HFBackend can load) the same way as the pilot.

    python -m training.eval_verifier --model models/deberta-stage2 --out results/verifier/stage2.json \
        --write_temperature

Reports VitaminC test accuracy / macro F1 / per-class recall, real vs synthetic revisions, FEVER dev accuracy (if
available), hard-negative detection by error type, contrastive consistency, changed-number detection,
calibration (ECE before/after temperature scaling fitted on held-out VitaminC dev rows) and throughput.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from veriloop.local import HFBackend
from verifier.evaluate import change_number, ece, fit_temperature, macro_f1

from .data import LABELS, load_set, read_jsonl

L2I = {l: i for i, l in enumerate(LABELS)}


def predict(backend: HFBackend, rows: list[dict]) -> torch.Tensor:
    probs = backend._score_sync([(r["claim"], r["evidence"]) for r in rows])
    return torch.tensor([[p[l] for l in LABELS] for p in probs])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--test_limit", type=int, default=None)
    p.add_argument("--calib_n", type=int, default=10000)
    p.add_argument("--skip_fever", action="store_true")
    p.add_argument("--write_temperature", action="store_true")
    a = p.parse_args()
    be = HFBackend(a.model, batch_size=64)
    be.temperature = 1.0
    res: dict = {"model": a.model}

    test = load_set("vitaminc", "test", a.test_limit)
    t0 = time.time()
    P = predict(be, test)
    res["throughput_pairs_per_s"] = round(len(test) / (time.time() - t0), 1)
    y = torch.tensor([L2I[r["label"]] for r in test])
    pred = P.argmax(-1)
    f1, rec, _ = macro_f1(y.tolist(), pred.tolist())
    res["vitaminc_test"] = {"n": len(test), "accuracy": round((pred == y).float().mean().item(), 4), "macro_f1": round(f1, 4),
                            "recall": dict(zip(LABELS, [round(x, 4) for x in rec]))}
    by = defaultdict(list)
    for r, ok in zip(test, (pred == y).tolist()):
        by[r.get("revision_type", "?")].append(ok)
    res["vitaminc_by_revision_type"] = {k: round(sum(v) / len(v), 4) for k, v in by.items()}

    groups = defaultdict(list)
    for i, r in enumerate(test):
        groups[r["claim"]].append(i)
    contrast = [ix for ix in groups.values() if len({test[i]["label"] for i in ix}) > 1]
    res["contrastive"] = {"groups": len(contrast),
                          "rate": round(sum(all(pred[i] == y[i] for i in ix) for ix in contrast) / max(1, len(contrast)), 4)}

    rng = random.Random(7)
    pairs = []
    for i, r in enumerate(test):
        if r["label"] == "SUPPORTS" and pred[i].item() == 0:
            c = change_number(r["claim"], r["evidence"], rng)
            if c:
                pairs.append({"claim": c, "evidence": r["evidence"], "label": "REFUTES"})
    if pairs:
        pp = predict(be, pairs).argmax(-1)
        res["changed_numbers"] = {"n": len(pairs), "caught": round((pp != 0).float().mean().item(), 4),
                                  "to_refutes": round((pp == 1).float().mean().item(), 4)}

    hn_path = Path("data/hard_negatives/test.jsonl")
    if hn_path.exists():
        hn = read_jsonl(hn_path)
        kinds = [json.loads(l).get("kind", "?") for l in hn_path.read_text().splitlines() if l.strip()]
        hp = predict(be, hn).argmax(-1).tolist()
        per = defaultdict(list)
        for k, pr in zip(kinds, hp):
            per[k].append(pr != 0)
        res["hard_negatives_caught"] = {k: round(sum(v) / len(v), 4) for k, v in per.items()}

    if not a.skip_fever:
        try:
            fever = load_set("fever", "dev", 5000)
            fp = predict(be, fever).argmax(-1)
            fy = torch.tensor([L2I[r["label"]] for r in fever])
            res["fever_dev"] = {"n": len(fever), "accuracy": round((fp == fy).float().mean().item(), 4)}
        except Exception as e:  # dataset not reachable offline
            res["fever_dev"] = {"skipped": str(e)[:200]}

    dev = load_set("vitaminc", "dev")
    calib = dev[5000: 5000 + a.calib_n]
    cl = predict(be, calib).clamp_min(1e-9).log()
    cy = torch.tensor([L2I[r["label"]] for r in calib])
    T = fit_temperature(cl, cy)
    tl = P.clamp_min(1e-9).log()
    res["calibration"] = {"temperature": round(T, 4), "ece_test_raw": round(ece(P, y), 4),
                          "ece_test_scaled": round(ece((tl / T).softmax(-1), y), 4)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    if a.write_temperature:
        cp = Path(a.model) / "veriloop_config.json"
        cfg = json.loads(cp.read_text()) if cp.exists() else {}
        cfg["temperature"] = round(T, 4)
        cp.write_text(json.dumps(cfg, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
