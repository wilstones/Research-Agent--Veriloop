# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""Train the pilot verifier from scratch on VitaminC (CPU is enough).

    python -m verifier.train --data data/vitaminc --tokenizer models/pilot/tokenizer.json --out models/pilot \
        --max_steps 6000 --eval_every 500 --dev_limit 3000 --threads 2

Cross-entropy, AdamW (weight decay 0.01, none on embeddings, biases and norms), linear warm-up over 6% of steps
then cosine decay, gradient clipping at 1.0, length-bucketed batches. Keeps the checkpoint with the best
accuracy on the validation subset. Everything is logged to <out>/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .data import LABEL2ID, PairEncoder, load_jsonl
from .model import ModelConfig, PilotVerifierModel, count_parameters

_ENC: PairEncoder | None = None


def _init_worker(tok_path: str, max_len: int) -> None:
    global _ENC
    _ENC = PairEncoder(Tokenizer.from_file(tok_path), max_len)


def _encode(row: dict) -> tuple[list[int], list[int], list[int], int]:
    e = _ENC.encode(row["claim"], row["evidence"])
    return e.ids, e.seg, e.match, LABEL2ID[row["label"]]


def encode_split(rows: list[dict], tok_path: str, max_len: int, cache: Path | None, workers: int = 2) -> list[tuple]:
    if cache and cache.exists():
        return torch.load(cache)
    if workers > 1:
        with Pool(workers, initializer=_init_worker, initargs=(tok_path, max_len)) as pool:
            out = pool.map(_encode, rows, chunksize=2000)
    else:
        _init_worker(tok_path, max_len)
        out = [_encode(r) for r in rows]
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(out, cache)
    return out


def collate(items: list[tuple], pad_id: int = 0) -> tuple[torch.Tensor, ...]:
    n = max(len(it[0]) for it in items)
    ids = torch.full((len(items), n), pad_id, dtype=torch.long)
    seg = torch.zeros((len(items), n), dtype=torch.long)
    match = torch.zeros((len(items), n), dtype=torch.long)
    mask = torch.zeros((len(items), n), dtype=torch.bool)
    for i, (a, s, m, _) in enumerate(items):
        ids[i, : len(a)] = torch.tensor(a)
        seg[i, : len(s)] = torch.tensor(s)
        match[i, : len(m)] = torch.tensor(m)
        mask[i, : len(a)] = True
    y = torch.tensor([it[3] for it in items], dtype=torch.long)
    return ids, seg, mask, match, y


def bucket_batches(data: list[tuple], batch_size: int, rng: random.Random, group: int = 50):
    idx = list(range(len(data)))
    rng.shuffle(idx)
    batches = []
    for g in range(0, len(idx), batch_size * group):
        chunk = sorted(idx[g: g + batch_size * group], key=lambda i: len(data[i][0]))
        batches += [chunk[k: k + batch_size] for k in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    for b in batches:
        yield [data[i] for i in b]


@torch.no_grad()
def predict_logits(model: PilotVerifierModel, data: list[tuple], batch_size: int = 256) -> torch.Tensor:
    model.eval()
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    out = torch.empty((len(data), model.cfg.n_labels))
    for k in range(0, len(order), batch_size):
        b = order[k: k + batch_size]
        ids, seg, mask, match, _ = collate([data[i] for i in b])
        out[b] = model(ids, seg, mask, match).float()
    model.train()
    return out


def accuracy(model: PilotVerifierModel, data: list[tuple]) -> float:
    logits = predict_logits(model, data)
    y = torch.tensor([d[3] for d in data])
    return (logits.argmax(-1) == y).float().mean().item()


def param_groups(model: torch.nn.Module, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "tok." in n or "pos." in n or "seg." in n or "match." in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/vitaminc")
    p.add_argument("--tokenizer", default="models/pilot/tokenizer.json")
    p.add_argument("--out", default="models/pilot")
    p.add_argument("--cache", default="data/cache/pilot")
    p.add_argument("--max_len", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--dev_limit", type=int, default=3000)
    p.add_argument("--train_limit", type=int, default=None)
    p.add_argument("--max_minutes", type=float, default=240)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--init", default=None, help="continue from this model dir (its model.pt)")
    p.add_argument("--extra", action="append", default=[], help="PATH.jsonl[:weight] extra training rows, repeated")
    p.add_argument("--replay", type=float, default=1.0, help="fraction of VitaminC train rows to keep")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(a.tokenizer).resolve() != (out / "tokenizer.json").resolve():
        shutil.copy(a.tokenizer, out / "tokenizer.json")
    tok = Tokenizer.from_file(a.tokenizer)

    t0 = time.time()
    cache = Path(a.cache)
    suffix = f"_{a.train_limit}" if a.train_limit else ""
    train = encode_split(load_jsonl(Path(a.data) / "train.jsonl", a.train_limit), a.tokenizer, a.max_len,
                         cache / f"train{suffix}.pt", a.workers)
    if a.replay < 1.0:
        train = random.Random(a.seed).sample(train, int(len(train) * a.replay))
    for spec in a.extra:
        head, _, tail = spec.rpartition(":")
        path, w = (head, tail) if head and tail.replace(".", "", 1).isdigit() else (spec, "1")
        rows = [r for r in load_jsonl(path) if r.get("label") in LABEL2ID]
        enc = encode_split(rows, a.tokenizer, a.max_len, None, 1)
        train += enc * max(1, int(float(w or 1)))
        print(json.dumps({"extra": path, "rows": len(rows), "weight": w or 1}), flush=True)
    dev = encode_split(load_jsonl(Path(a.data) / "dev.jsonl", a.dev_limit), a.tokenizer, a.max_len,
                       cache / f"dev_{a.dev_limit}.pt", a.workers)
    print(json.dumps({"encoded_train": len(train), "encoded_dev": len(dev), "seconds": round(time.time() - t0, 1)}),
          flush=True)

    cfg = ModelConfig(vocab_size=tok.get_vocab_size(), max_len=a.max_len)
    model = PilotVerifierModel(cfg)
    if a.init:
        model.load_state_dict(torch.load(Path(a.init) / "model.pt", map_location="cpu"))
    n_params = count_parameters(model)
    opt = torch.optim.AdamW(param_groups(model, a.weight_decay), lr=a.lr, betas=(0.9, 0.98), eps=1e-6)
    warm = max(1, int(a.warmup * a.max_steps))

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, a.max_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    log = open(out / "train_log.jsonl", "w")
    best, step, seen, t_train, running = -1.0, 0, 0, time.time(), []
    done = False
    while not done:
        for batch in bucket_batches(train, a.batch_size, rng):
            ids, seg, mask, match, y = collate(batch)
            loss = F.cross_entropy(model(ids, seg, mask, match), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += len(batch)
            running.append(loss.item())
            if step % a.eval_every == 0 or step == a.max_steps:
                acc = accuracy(model, dev)
                rec = {"step": step, "examples_seen": seen, "train_loss": round(sum(running) / len(running), 4),
                       "dev_acc": round(acc, 4), "lr": sched.get_last_lr()[0],
                       "minutes": round((time.time() - t_train) / 60, 2)}
                running = []
                if acc > best:
                    best = acc
                    rec["best"] = True
                    torch.save(model.state_dict(), out / "model.pt")
                    (out / "config.json").write_text(json.dumps({
                        "model": cfg.to_dict(), "best_step": step, "best_dev_acc": round(best, 4),
                        "dev_limit": a.dev_limit, "temperature": 1.0, "parameters": n_params,
                        "labels": ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"], "seed": a.seed}, indent=2))
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step >= a.max_steps or (time.time() - t_train) / 60 > a.max_minutes:
                done = True
                break
    summary = {"steps": step, "examples_seen": seen, "epochs": round(seen / len(train), 3), "best_dev_acc": best,
               "parameters": n_params, "train_minutes": round((time.time() - t_train) / 60, 2),
               "threads": a.threads, "batch_size": a.batch_size, "lr": a.lr}
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
