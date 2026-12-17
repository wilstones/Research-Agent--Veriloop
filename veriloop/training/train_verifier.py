# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Transfer-learn the Tier-1 verifier from a pretrained NLI cross-encoder (GPU recommended).

Stage 0  zero-shot: the pretrained NLI head (entailment / contradiction / neutral) is reused as
         SUPPORTS / REFUTES / NOT ENOUGH INFO, so the model works before any training.
Stage 1  fine-tune on VitaminC + FEVER          (--train_sets vitaminc,fever:0.5)
Stage 1b + number markers: claim numbers missing from the evidence are wrapped <<...>>   (--mark_numbers)
Stage 1c LoRA instead of full fine-tuning                                                 (--lora)
Stage 1d ablation: random classifier head instead of the reused NLI head                 (--random_head)
Stage 2  continue on hard negatives + replay   (--init models/deberta-stage1 --train_sets hardneg,vitaminc:0.15)
Stage 3  distillation from Claude verdicts on our own agent's claims (training/distill.py calls this script)

    python -m training.train_verifier --base MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli \
        --train_sets vitaminc,fever:0.5 --out models/deberta-stage1 --epochs 1

The saved folder loads directly as VeriLoop's local tier (LOCAL_VERIFIER=hf, LOCAL_VERIFIER_PATH=<out>).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from veriloop.local import label_index_map
from veriloop.textnum import mark_missing_numbers

from .data import LABELS, mixture

DEFAULT_BASE = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def build(base: str, random_head: bool, lora: bool, lora_r: int):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base)
    if model.config.num_labels != 3:
        raise ValueError(f"{base} has {model.config.num_labels} labels; an NLI checkpoint with 3 labels is expected")
    try:
        idx = label_index_map(model.config.id2label)  # our label k -> model output idx[k]
    except ValueError:
        idx = [0, 1, 2]
    # Rename the head's labels to ours without moving weights: output idx[k] now means LABELS[k].
    model.config.id2label = {idx[k]: LABELS[k] for k in range(3)}
    model.config.label2id = {LABELS[k]: idx[k] for k in range(3)}
    if random_head:
        head = getattr(model, "classifier", None)
        for m in (head.modules() if head is not None else []):
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, std=0.02)
                torch.nn.init.zeros_(m.bias)
    if lora:
        from peft import LoraConfig, get_peft_model

        targets = [n for n in ("query_proj", "key_proj", "value_proj", "dense", "query", "key", "value")
                   if any(n in name.split(".")[-1] for name, _ in model.named_modules())]
        cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.1, target_modules=targets or None,
                         modules_to_save=["classifier", "pooler"], task_type="SEQ_CLS")
        model = get_peft_model(model, cfg)
    return tok, model, idx


def encode(tok, rows: list[dict], mark: bool, max_length: int):
    claims = [mark_missing_numbers(r["claim"], r["evidence"]) if mark else r["claim"] for r in rows]
    return tok([r["evidence"] for r in rows], claims, truncation="only_first", max_length=max_length,
               padding=True, return_tensors="pt")


@torch.no_grad()
def evaluate(model, tok, rows, idx, mark, max_length, device, bs=64) -> dict:
    model.eval()
    correct, n = 0, 0
    for i in range(0, len(rows), bs):
        b = rows[i: i + bs]
        enc = encode(tok, b, mark, max_length).to(device)
        logits = model(**enc).logits.float()[:, idx]
        pred = logits.argmax(-1).tolist()
        correct += sum(int(LABELS[p] == r["label"]) for p, r in zip(pred, b))
        n += len(b)
    model.train()
    return {"accuracy": correct / max(1, n), "n": n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=DEFAULT_BASE)
    p.add_argument("--init", default=None, help="continue from a saved stage (overrides --base)")
    p.add_argument("--train_sets", default="vitaminc,fever:0.5")
    p.add_argument("--dev_set", default="vitaminc")
    p.add_argument("--out", required=True)
    p.add_argument("--mark_numbers", action="store_true")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--random_head", action="store_true")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--dev_limit", type=int, default=5000)
    p.add_argument("--train_limit", type=int, default=None, help="per-set row limit (QUICK runs)")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true", help="half precision for GPUs without bfloat16 (Colab/Kaggle T4)")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base = a.init or a.base
    tok, model, idx = build(base, a.random_head, a.lora, a.lora_r)
    model.to(device).train()
    if a.init:
        cfg_prev = Path(a.init) / "veriloop_config.json"
        if cfg_prev.exists() and json.loads(cfg_prev.read_text()).get("mark_numbers"):
            a.mark_numbers = True
    lr = a.lr or (2e-4 if a.lora else 1.5e-5)

    train = mixture(a.train_sets, "train", a.seed, a.train_limit)
    dev = mixture(a.dev_set, "dev", a.seed, a.dev_limit)[: a.dev_limit]
    steps_per_epoch = math.ceil(len(train) / (a.batch_size * a.grad_accum))
    total = a.max_steps or max(1, int(steps_per_epoch * a.epochs))
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=lr, weight_decay=0.01)
    warm = max(1, int(a.warmup * total))

    def lr_lambda(s: int) -> float:  # linear warm-up, then linear decay to zero
        return (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if a.bf16 and device == "cuda":
        scaler_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    elif a.fp16 and device == "cuda":
        scaler_ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
    else:
        scaler_ctx = torch.autocast(device_type="cpu", enabled=False)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=bool(a.fp16 and device == "cuda" and not a.bf16))
    target = {l: i for i, l in enumerate(LABELS)}
    log = open(out / "train_log.jsonl", "w")
    zero = evaluate(model, tok, dev, idx, a.mark_numbers, a.max_length, device)
    log.write(json.dumps({"step": 0, "dev": zero}) + "\n")
    print(json.dumps({"train_rows": len(train), "dev_rows": len(dev), "steps": total, "lr": lr, "zero_shot_dev": zero}),
          flush=True)
    best, step, t0, i = -1.0, 0, time.time(), 0
    rng = random.Random(a.seed)
    while step < total:
        if i >= len(train):
            rng.shuffle(train)
            i = 0
        for _ in range(a.grad_accum):
            b = train[i: i + a.batch_size]
            i += a.batch_size
            if not b:
                break
            enc = encode(tok, b, a.mark_numbers, a.max_length).to(device)
            y = torch.tensor([idx[target[r["label"]]] for r in b], device=device)
            with scaler_ctx:
                loss = F.cross_entropy(model(**enc).logits.float(), y) / a.grad_accum
            grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_scaler.step(opt)
        grad_scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % a.eval_every == 0 or step == total:
            ev = evaluate(model, tok, dev, idx, a.mark_numbers, a.max_length, device)
            rec = {"step": step, "loss": round(loss.item() * a.grad_accum, 4), "dev": ev,
                   "minutes": round((time.time() - t0) / 60, 2)}
            if ev["accuracy"] > best:
                best = ev["accuracy"]
                rec["best"] = True
                to_save = copy.deepcopy(model).merge_and_unload() if a.lora else model
                to_save.save_pretrained(out)
                tok.save_pretrained(out)
                (out / "veriloop_config.json").write_text(json.dumps({
                    "pair_order": "evidence_first", "mark_numbers": a.mark_numbers, "max_length": a.max_length,
                    "temperature": 1.0, "base": base, "train_sets": a.train_sets, "lora": a.lora,
                    "random_head": a.random_head, "best_step": step, "best_dev_acc": best}, indent=2))
                del to_save
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    summary = {"steps": step, "best_dev_acc": best, "zero_shot_dev_acc": zero["accuracy"],
               "minutes": round((time.time() - t0) / 60, 2), "device": device}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
