# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
"""Gather every result file into results/summary.json and draw the paper's figures (results/figures/)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("results")
FIG = R / "figures"
INK, SUP, REF, NEI, ACT, GREY = "#1A2430", "#237A57", "#A61E4D", "#A86A12", "#3346C2", "#7A8693"


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def kinds(path):
    p = Path(path)
    if not p.exists():
        return {}
    return dict(Counter(json.loads(l).get("kind") for l in p.read_text().splitlines() if l.strip()))


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    s: dict = {
        "pilot_train": load("models/pilot/train_summary.json"), "pilot_config": load("models/pilot/config.json"),
        "pilot_eval": load(R / "pilot/eval_results.json"), "baselines": load(R / "pilot/baselines.json"),
        "hard_negatives": {"train": kinds("data/hard_negatives/train.jsonl"), "test": kinds("data/hard_negatives/test.jsonl")},
        "inject": {k: load(R / f"inject/{k}.json") for k in ("local_argmax", "local_a10", "local_a05")},
        "calibration": {k: load(R / f"calibration/{k}.json") for k in ("local_a10", "local_a05")},
        "simulation": load(R / "sim/cascade_sim.json"),
    }
    (R / "summary.json").write_text(json.dumps(s, indent=2))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    # 1. training curve
    logp = Path("models/pilot/train_log.jsonl")
    if logp.exists():
        rows = [json.loads(l) for l in logp.read_text().splitlines() if l.strip()]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot([r["step"] for r in rows], [r["train_loss"] for r in rows], color=INK, marker="o", ms=3)
        ax[0].set_title("Training loss", loc="left")
        ax[0].set_xlabel("step")
        ax[1].plot([r["step"] for r in rows], [100 * r["dev_acc"] for r in rows], color=SUP, marker="o", ms=3,
                   label="validation (3,000 real revisions)")
        b = s["baselines"] or {}
        if b:
            ax[1].axhline(100 * b["tfidf_claim_evidence"]["accuracy"], color=GREY, ls="--", lw=1,
                          label="TF-IDF claim+evidence (test)")
            ax[1].axhline(100 * b["always_supports"]["accuracy"], color=GREY, ls=":", lw=1, label="always 'supports' (test)")
        ax[1].set_title("Accuracy (%)", loc="left")
        ax[1].set_xlabel("step")
        ax[1].legend(fontsize=8, frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIG / "pilot_training.png", dpi=200)
        plt.close(fig)
    # 2. planted errors caught by type
    inj = {k: v["local"] for k, v in s["inject"].items() if v and v.get("local")}
    if inj:
        types = [t for t in ("number", "year", "date", "entity", "comparison", "negation", "addition", "wrong_source")
                 if any(t in v["by_type"] for v in inj.values())]
        fig, ax = plt.subplots(figsize=(9, 4.0))
        labels = {"local_argmax": "trained model, plain argmax", "local_a10": "certified for miss rate <= 10%",
                  "local_a05": "certified for miss rate <= 5%"}
        cols = {"local_argmax": GREY, "local_a10": ACT, "local_a05": SUP}
        w = 0.8 / len(inj)
        for i, (k, v) in enumerate(inj.items()):
            ax.bar([j + i * w for j in range(len(types))], [100 * v["by_type"].get(t, {}).get("caught", 0) for t in types],
                   width=w, color=cols.get(k, INK), label=f"{labels.get(k, k)} (false alarms {100 * v['false_alarm_rate']:.0f}%)")
        ax.set_xticks([j + w * (len(inj) - 1) / 2 for j in range(len(types))])
        ax.set_xticklabels([t.replace("_", " ") for t in types])
        ax.set_ylabel("planted errors caught (%)")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
        fig.tight_layout()
        fig.savefig(FIG / "inject_by_type.png", dpi=200)
        plt.close(fig)
    # 3. simulation: cost vs miss rate
    sim = s["simulation"]
    if sim:
        fig, ax = plt.subplots(figsize=(9, 3.4))
        for sc, col in zip(sim["scenarios"], (GREY, ACT)):
            pts = sc["pareto"]
            ax.plot([1000 * p["cost"] for p in pts], [100 * p["miss_rate"] for p in pts], marker=".", color=col,
                    label=f"{sc['name']} (Haiku {sc['haiku_acc']:.0%}, Sonnet {sc['sonnet_acc']:.0%})")
            if sc.get("all_to_sonnet"):
                a = sc["all_to_sonnet"]
                ax.scatter([1000 * a["cost_per_claim"]], [100 * a["miss_rate"]], color=col, marker="s", s=30)
        ax.axhline(100 * sim["alpha"], color=REF, ls="--", lw=1, label=f"target miss rate {sim['alpha']:.0%}")
        ax.set_xlabel("cost per claim (USD per 1,000 claims)")
        ax.set_ylabel("miss rate (%)")
        ax.set_title("Cascade policies on the Pareto frontier (squares: every claim to Sonnet)", loc="left", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "cascade_pareto.png", dpi=200)
        plt.close(fig)
    print(json.dumps({k: (v is not None) for k, v in s.items()}))


if __name__ == "__main__":
    main()
