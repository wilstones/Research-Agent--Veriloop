# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts (Improve now), and for training that runs on a free GPU; we checked that no test data is used in training.
"""Make the trained model learn from Claude, in one command (also the "Improve" button on the Monitor page).

Every claim the trained model was unsure about went up to Claude, and the cascade logged it with Claude's
verdict and the passages it read (``TRACE_PATH``). Those are free labels from the agent's own reports. This
command turns them into a better tier 1 and better thresholds:

    python -m training.improve                    # or: docker compose exec veriloop python -m training.improve

1. **Collect** Claude-labelled claims: only confident verdicts from a Claude tier, a "supports" only when its
   quote was grounded, one row per claim.
2. **Split** them by a hash of the claim: 80% for training, 20% held out to judge the new model.
3. **Retrain** the current model on the training share, mixed with VitaminC (replay) so it does not forget.
4. **Compare** old and new on the held-out claims (agreement with Claude) and on VitaminC dev. The new model is
   adopted only if it agrees with Claude more often and loses at most 2 points on VitaminC.
5. **Recalibrate**: with the adopted model, Learn-then-Test picks the lowest thresholds at which the share of
   claims Claude rejects that the trained model would accept stays at most alpha (with confidence 1 - delta).
   The policy is written to models/cascade_policy.json with reference="claude", so the guarantee shown is
   stated against Claude's verdicts, not human labels.

Nothing changes unless a step succeeds: a failed or worse model is kept aside, and a policy is only written
when it is certified. A restart is not needed: the server reads models/active_local.json and the policy per job.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")


def _default_work() -> Path:
    return Path("/data/improve") if Path("/data").is_dir() and os.access("/data", os.W_OK) else Path("data/improve")


def _status(path: Path, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kw["updated"] = time.time()
    path.write_text(json.dumps(kw, indent=2))
    print(json.dumps(kw), flush=True)


def collect(traces: str | Path, min_conf: float = 0.7) -> list[dict]:
    """Claude-labelled claims from the escalation log, newest label per claim."""
    p = Path(traces)
    if not p.exists():
        return []
    by_claim: dict[str, dict] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            t = json.loads(line)
        except ValueError:
            continue
        outs = t.get("outputs", {})
        llm = [outs[n] for n in t.get("tiers", []) if n != "local" and n in outs and not outs[n].get("error")]
        if not llm or not t.get("passages"):
            continue
        top = llm[-1]  # the strongest tier that answered
        label = top.get("label")
        if label not in LABELS or float(top.get("confidence", 0)) < min_conf:
            continue
        if label == "SUPPORTS" and top.get("grounded") is False:
            continue
        by_claim[t["claim"]] = {
            "claim": t["claim"], "label": label, "passages": t["passages"][:4], "quote": top.get("quote"),
            "veto": bool(t.get("veto")), "readable": bool(t.get("readable", True)),
            "llm_cost": sum(float(o.get("cost_usd", 0.0)) for o in llm), "teacher": top.get("tier"),
        }
    return list(by_claim.values())


def held_out(claim: str) -> bool:
    return int(hashlib.md5(claim.encode()).hexdigest(), 16) % 5 == 0


async def score(model_dir: str, items: list[dict]) -> list[dict[str, float]]:
    from veriloop.cascade import local_claim_probs
    from veriloop.local import PilotBackend

    be = PilotBackend(model_dir)
    pairs, owner = [], []
    for i, it in enumerate(items):
        for p in it["passages"]:
            pairs.append((it["claim"], p))
            owner.append(i)
    probs = await be.score(pairs) if pairs else []
    per: list[list[dict]] = [[] for _ in items]
    for i, pr in zip(owner, probs):
        per[i].append(pr)
    return [local_claim_probs(pp)[0] for pp in per]


def agreement(items: list[dict], probs: list[dict[str, float]]) -> float:
    if not items:
        return 0.0
    return sum(max(LABELS, key=lambda l: p[l]) == it["label"] for it, p in zip(items, probs)) / len(items)


def records(items: list[dict], probs: list[dict[str, float]]) -> list[dict]:
    """Calibration records: the trained model, then 'claude' = the verdict that was actually reached."""
    return [{"claim": it["claim"], "gold": it["label"], "readable": it["readable"], "veto": it["veto"],
             "tiers": ["local", "claude"],
             "outputs": {"local": {"probs": p},
                         "claude": {"label": it["label"], "confidence": 1.0, "grounded": True,
                                    "cost_usd": it["llm_cost"]}}}
            for it, p in zip(items, probs)]


def _dev_acc(model_dir: str) -> float | None:
    try:
        return float(json.loads((Path(model_dir) / "config.json").read_text()).get("best_dev_acc"))
    except (OSError, ValueError, TypeError):
        return None


def main() -> None:
    from veriloop.factory import ACTIVE_LOCAL, VerifierSettings, active_local_path
    from training.distill import _best_passage

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", default=os.getenv("TRACE_PATH", "data/traces/escalations.jsonl"))
    ap.add_argument("--work", default=None, help="working folder (default /data/improve in Docker)")
    ap.add_argument("--replay_data", default="data/vitaminc_lite", help="VitaminC subset kept against forgetting")
    ap.add_argument("--min_labels", type=int, default=150)
    ap.add_argument("--min_conf", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--delta", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--weight", type=float, default=3.0, help="how often each Claude-labelled row is repeated")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no_train", action="store_true", help="only recalibrate the thresholds")
    a = ap.parse_args()

    work = Path(a.work) if a.work else _default_work()
    status = work / "status.json"
    t0 = time.time()
    _status(status, state="collecting", step="Collecting Claude-labelled claims")
    items = collect(a.traces, a.min_conf)
    n = len(items)
    if n < a.min_labels:
        _status(status, state="waiting", labels=n, needed=a.min_labels,
                step=f"{n} Claude-labelled claims so far; {a.min_labels} needed. Run a few Cascade jobs first.")
        return
    train_items = [it for it in items if not held_out(it["claim"])]
    test_items = [it for it in items if held_out(it["claim"])]
    current = active_local_path(VerifierSettings.from_env()) or "models/pilot"
    report: dict = {"started": t0, "labels": n, "train": len(train_items), "held_out": len(test_items),
                    "current_model": current,
                    "label_counts": {l: sum(it["label"] == l for it in items) for l in LABELS}}

    _status(status, state="scoring", step="Scoring the current model on held-out claims", labels=n)
    cur_probs = asyncio.run(score(current, test_items))
    report["current"] = {"agreement": agreement(test_items, cur_probs), "vitaminc_dev": _dev_acc(current)}
    adopted = current

    if not a.no_train:
        if not (Path(a.replay_data) / "train.jsonl").exists():
            _status(status, state="failed", step=f"replay data missing at {a.replay_data}")
            sys.exit(1)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = f"models/pilot-{stamp}"
        rows = []
        for it in train_items:
            ev = _best_passage(it["quote"], it["passages"])
            if ev:
                rows.append({"claim": it["claim"], "evidence": ev, "label": it["label"]})
        train_file = work / f"train-{stamp}.jsonl"
        train_file.parent.mkdir(parents=True, exist_ok=True)
        train_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        _status(status, state="training", step=f"Retraining on {len(rows)} Claude-labelled claims (about 15-30 min)",
                labels=n, model=out_dir)
        cmd = [sys.executable, "-m", "verifier.train", "--data", a.replay_data, "--init", current, "--out", out_dir,
               "--tokenizer", str(Path(current) / "tokenizer.json"), "--extra", f"{train_file}:{a.weight}",
               "--replay", "1.0", "--max_steps", str(a.steps), "--lr", "1e-4", "--warmup", "0.05",
               "--eval_every", str(max(100, a.steps // 4)), "--dev_limit", "3000",
               "--cache", str(work / "cache"), "--threads", str(a.threads), "--workers", "1"]
        with open(work / "train.log", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not (Path(out_dir) / "model.pt").exists():
            report["candidate"] = {"error": f"training failed (exit {rc}); see {work / 'train.log'}"}
        else:
            _status(status, state="comparing", step="Comparing the new model with the current one", labels=n)
            new_probs = asyncio.run(score(out_dir, test_items))
            cand = {"path": out_dir, "agreement": agreement(test_items, new_probs), "vitaminc_dev": _dev_acc(out_dir)}
            report["candidate"] = cand
            cur = report["current"]
            better = cand["agreement"] >= cur["agreement"] + (0.01 if len(test_items) >= 30 else 0.0)
            kept = (cand["vitaminc_dev"] or 0) >= (cur["vitaminc_dev"] or 0) - 0.02
            cand["adopted"] = bool(better and kept)
            cand["why"] = ("agrees with Claude more often and keeps its VitaminC accuracy" if cand["adopted"] else
                           "not adopted: " + ("no gain on held-out claims" if not better else "VitaminC accuracy dropped"))
            if not cand["adopted"]:
                import shutil

                shutil.rmtree(out_dir, ignore_errors=True)  # keep only adopted models; the report keeps the numbers
            if cand["adopted"]:
                adopted = out_dir
                ACTIVE_LOCAL.write_text(json.dumps({"path": out_dir, "adopted": time.time(),
                                                    "agreement": cand["agreement"], "labels": n}, indent=2))

    _status(status, state="calibrating", step="Recalibrating thresholds against Claude's verdicts", labels=n)
    from veriloop.conformal import ltt_calibrate

    probs = asyncio.run(score(adopted, items))
    res = ltt_calibrate(records(items, probs), ["local", "claude"], alpha=a.alpha, delta=a.delta)
    pol = res["policy"]
    cal = (pol.get("stats") or {}).get("calibration", {})
    report["calibration"] = {"certified": pol.get("certified"), "alpha": a.alpha, "delta": a.delta,
                             "local_support": pol.get("local_support"), "local_refute": pol.get("local_refute"),
                             "local_decides": 1 - cal.get("llm_rate", 1.0) if cal else None,
                             "miss_rate_vs_claude": cal.get("miss_rate"),
                             "claude_cost_per_claim": cal.get("cost_per_claim"),
                             "all_to_claude_cost_per_claim": (res.get("all_to_last_tier") or {}).get("cost_per_claim")}
    if pol.get("certified"):
        pol["reference"] = "claude"
        pol["llm"] = {}
        pol_path = Path(os.getenv("CASCADE_POLICY", "models/cascade_policy.json"))
        pol_path.parent.mkdir(parents=True, exist_ok=True)
        pol_path.write_text(json.dumps(pol, indent=2))
        report["calibration"]["policy_path"] = str(pol_path)

    report["active_model"] = adopted
    report["minutes"] = round((time.time() - t0) / 60, 1)
    (work / "reports").mkdir(parents=True, exist_ok=True)
    (work / "reports" / f"{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(report, indent=2))
    with open(Path("models") / "improve_history.jsonl", "a") as fh:
        fh.write(json.dumps(report) + "\n")
    c = report.get("candidate") or {}
    summary = (f"New model adopted: agreement with Claude {report['current']['agreement']:.0%} -> {c['agreement']:.0%}."
               if c.get("adopted") else (c.get("why") or c.get("error") or "Thresholds recalibrated.").rstrip(".") + ".")
    if report["calibration"]["certified"]:
        summary += (f" Trained model now settles {report['calibration']['local_decides']:.0%} of claims on its own "
                    f"(certified: at most {a.alpha:.0%} of claims Claude rejects get through).")
    else:
        summary += " No lower threshold could be certified yet; more labels will help."
    _status(status, state="done", step=summary, labels=n, report=report)


if __name__ == "__main__":
    main()
