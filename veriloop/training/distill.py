# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""The distillation flywheel: Claude's verdicts on escalated claims become training data for the local model.

Every claim the local model was unsure about is escalated to Claude, and the cascade logs it with Claude's
verdict (``data/traces/escalations.jsonl``). These are exactly the claims the small model needs to learn
(active learning), and they come from our own agent's reports, not Wikipedia (domain adaptation). Periodically:

    python -m training.distill build --traces data/traces/escalations.jsonl --out data/distill/train.jsonl
    python -m training.distill train --data data/distill/train.jsonl --local hf --init models/deberta-stage2 \
        --out models/deberta-distill          # or --local pilot for the CPU model
    python -m training.calibrate refresh-local --records data/calibration/records.jsonl  # with the new model
    python -m training.calibrate fit ...      # re-certify: the guarantee must hold for the new model too

Label quality controls: only last-tier verdicts with confidence >= --min_conf are used; SUPPORTS must be
grounded (backed by a quote the Citations API extracted); when two Claude tiers saw the claim and disagree, the
claim is dropped. The evidence paired with the label is the passage that contains Claude's quote, so the local
model learns from the text that actually decided the verdict. Calibration records are never used for training.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from veriloop.retrieval import tokenize


def _best_passage(quote: str | None, passages: list[str]) -> str | None:
    if not passages:
        return quote
    if not quote:
        return passages[0]
    q = " ".join(quote.split())
    for p in passages:
        if q[:60] in " ".join(p.split()):
            return p
    qt = set(tokenize(q))
    return max(passages, key=lambda p: len(qt & set(tokenize(p)))) if qt else passages[0]


def build(a) -> None:
    exclude = set()
    if a.exclude and Path(a.exclude).exists():
        exclude = {json.loads(l)["claim"] for l in Path(a.exclude).read_text().splitlines() if l.strip()}
    rows, stats = [], {"traces": 0, "kept": 0, "low_conf": 0, "ungrounded": 0, "disagree": 0, "excluded": 0}
    seen = set()
    for line in Path(a.traces).read_text().splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        stats["traces"] += 1
        if t["claim"] in exclude:
            stats["excluded"] += 1
            continue
        llm = [t["outputs"][n] for n in t.get("tiers", []) if n != "local" and n in t["outputs"]
               and not t["outputs"][n].get("error")]
        if not llm:
            continue
        top = llm[-1]
        if top["confidence"] < a.min_conf:
            stats["low_conf"] += 1
            continue
        if top["label"] == "SUPPORTS" and top.get("grounded") is False:
            stats["ungrounded"] += 1
            continue
        if len(llm) > 1 and llm[0]["label"] != top["label"] and llm[0]["confidence"] >= a.min_conf:
            stats["disagree"] += 1
            continue
        ev = _best_passage(top.get("quote"), t.get("passages") or [])
        key = (t["claim"], ev)
        if not ev or key in seen:
            continue
        seen.add(key)
        rows.append({"claim": t["claim"], "evidence": ev, "label": top["label"], "teacher": top.get("tier"),
                     "teacher_conf": top["confidence"]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))
    stats["kept"] = len(rows)
    stats["labels"] = {l: sum(r["label"] == l for r in rows) for l in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")}
    print(json.dumps(stats, indent=2))


def train(a) -> None:
    n = sum(1 for _ in open(a.data, encoding="utf-8")) if Path(a.data).exists() else 0
    if n == 0:
        sys.exit(f"no distillation examples in {a.data}: run `build` first, after a few Cascade runs")
    if n < 200:
        print(f"note: only {n} distillation examples; 300+ gives a clearer effect", file=sys.stderr)
    if not Path("data/vitaminc/train.jsonl").exists():  # replay data + dev set guard against forgetting
        print("VitaminC not found; downloading it once (about 100 MB) ...", file=sys.stderr)
        from training.download_data import main as download

        download()
    if a.local == "pilot":
        cmd = [sys.executable, "-m", "verifier.train", "--init", a.init or "models/pilot", "--out", a.out,
               "--tokenizer", str(Path(a.init or "models/pilot") / "tokenizer.json"), "--extra", f"{a.data}:{a.weight}",
               "--replay", str(a.replay), "--max_steps", str(a.steps or 1500), "--lr", str(a.lr or 1e-4),
               "--eval_every", "250", "--warmup", "0.02"]
    else:
        cmd = [sys.executable, "-m", "training.train_verifier", "--init", a.init or "models/deberta-stage2",
               "--out", a.out, "--train_sets", f"jsonl:{a.data}:{a.weight},vitaminc:{a.replay},hardneg:0.2",
               "--lr", str(a.lr or 8e-6), "--epochs", "1"] + (["--max_steps", str(a.steps)] if a.steps else [])
    print(" ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--traces", default="data/traces/escalations.jsonl")
    b.add_argument("--out", default="data/distill/train.jsonl")
    b.add_argument("--min_conf", type=float, default=0.8)
    b.add_argument("--exclude", default="data/calibration/records.jsonl", help="never train on calibration claims")
    t = sub.add_parser("train")
    t.add_argument("--data", default="data/distill/train.jsonl")
    t.add_argument("--local", choices=["hf", "pilot"], default="hf")
    t.add_argument("--init", default=None)
    t.add_argument("--out", required=True)
    t.add_argument("--weight", type=float, default=3.0, help="repeat distilled rows (they are few)")
    t.add_argument("--replay", type=float, default=0.1, help="share of VitaminC kept to avoid forgetting")
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--lr", type=float, default=None)
    a = p.parse_args()
    build(a) if a.cmd == "build" else train(a)


if __name__ == "__main__":
    main()
