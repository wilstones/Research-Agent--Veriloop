# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Calibrate the cascade with a finite-sample guarantee on missed errors (Learn-then-Test).

Goal: choose the cheapest cascade thresholds such that, on future claims drawn like the calibration claims,

    P( miss rate > alpha ) <= delta,   miss rate = P(final verdict is SUPPORTS | gold label is not SUPPORTS)

i.e. at most an alpha share of unsupported claims slips through as "supported", with confidence 1 - delta.
The risk is measured **end to end**: it includes the mistakes of the Claude tiers, not only of the local model.

Method (Angelopoulos et al., 2021, "Learn then Test"):

1. Run every tier on a set of labelled claims (human or gold labels) and store all outputs (records).
2. Split the records: a *tuning* part orders the candidate policies from most expensive (safest; everything
   goes to the last tier) to cheapest; the order is fixed before looking at the *calibration* part.
3. On the calibration part, test each policy's null hypothesis "miss rate > alpha" with an exact binomial
   p-value, P(Binomial(n, alpha) <= k) for k misses among n unsupported claims, walking down the fixed order
   and stopping at the first policy that cannot be certified (fixed-sequence testing). This controls the
   family-wise error at delta, so the last certified policy has miss rate <= alpha with probability >= 1 - delta.

Optionally a cap on the false-alarm rate (supported claims rejected) filters candidates on the tuning part.
"""
from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cascade import NEVER, Policy
from .types import LABELS

L2I = {l: i for i, l in enumerate(LABELS)}
LOCAL_SUPPORT = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995, NEVER]
LOCAL_REFUTE = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, NEVER]
LOCAL_NEI = [0.6, 0.8, 0.9, 0.95, NEVER]
LLM_ACCEPT = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, NEVER]


def binom_cdf(k: int, n: int, p: float) -> float:
    try:
        from scipy.stats import binom

        return float(binom.cdf(k, n, p))
    except ImportError:  # pragma: no cover
        return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson_upper(k: int, n: int, conf: float = 0.95) -> float:
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(conf, k + 1, n - k))


@dataclass
class Arrays:
    gold: np.ndarray
    readable: np.ndarray
    veto: np.ndarray
    local: np.ndarray | None  # (N, 3) probabilities
    llm: dict[str, dict[str, np.ndarray]]  # tier -> label, conf, grounded(-1/0/1), err, cost
    tiers: list[str]


def to_arrays(records: list[dict], tiers: list[str]) -> Arrays:
    n = len(records)
    gold = np.array([L2I[r["gold"]] for r in records])
    readable = np.array([bool(r.get("readable", True)) for r in records])
    veto = np.array([bool(r.get("veto", False)) for r in records])
    local = None
    if "local" in tiers:
        local = np.array([[r["outputs"]["local"]["probs"][l] for l in LABELS] for r in records], dtype=float)
    llm = {}
    for t in tiers:
        if t == "local":
            continue
        outs = [r["outputs"].get(t, {}) for r in records]
        llm[t] = {
            "label": np.array([L2I.get(o.get("label", "NOT ENOUGH INFO"), 2) for o in outs]),
            "conf": np.array([float(o.get("confidence", 0.0)) for o in outs]),
            "grounded": np.array([(-1 if o.get("grounded") is None else int(bool(o.get("grounded")))) for o in outs]),
            "err": np.array([bool(o.get("error")) or not o for o in outs]),
            "cost": np.array([float(o.get("cost_usd", 0.0)) for o in outs]),
        }
    return Arrays(gold, readable, veto, local, llm, tiers)


def simulate(a: Arrays, pol: Policy) -> dict[str, np.ndarray]:
    """Vectorized twin of ``cascade.decide``: final labels, deciding tier index (-1 = rules) and cost per claim."""
    n = len(a.gold)
    label = np.full(n, -1)
    by = np.full(n, -2)
    cost = np.zeros(n)
    und = a.readable.copy()
    label[~a.readable] = 2
    by[~a.readable] = -1
    for ti, t in enumerate(a.tiers):
        last = ti == len(a.tiers) - 1
        if t == "local":
            p = a.local
            top = p.argmax(1)
            acc_s = (top == 0) & (p[:, 0] >= pol.local_support) & ~a.veto
            acc_r = (top == 1) & (p[:, 1] >= pol.local_refute)
            acc_n = (top == 2) & (p[:, 2] >= pol.local_nei)
            lab = np.where(acc_s, 0, np.where(acc_r, 1, np.where(acc_n, 2, -1)))
            if last:
                fb = np.where(top == 1, 1, 2)  # abstain (NOT ENOUGH INFO) unless refuted
                lab = np.where(lab >= 0, lab, fb)
            m = und & (lab >= 0)
        else:
            d = a.llm[t]
            cost[und] += d["cost"][und]
            if last:
                lab = np.where(d["err"], 2, d["label"])
                m = und.copy()
            else:
                thr = pol.llm.get(t, NEVER)
                ok = ~d["err"] & (d["conf"] >= thr) & ((d["label"] != 0) | (d["grounded"] != 0))
                lab = np.where(ok, d["label"], -1)
                m = und & ok
        label[m] = lab[m]
        by[m] = ti
        und &= ~m
    label[und] = 2  # nothing decided (cannot happen when the last tier is present)
    return {"label": label, "by": by, "cost": cost}


def metrics(a: Arrays, sim: dict[str, np.ndarray], idx: np.ndarray | None = None) -> dict:
    if idx is None:
        idx = np.arange(len(a.gold))
    g, lab, by, cost = a.gold[idx], sim["label"][idx], sim["by"][idx], sim["cost"][idx]
    unsup = g != 0
    sup = g == 0
    misses = int(((lab == 0) & unsup).sum())
    fa = int(((lab != 0) & sup).sum())
    first_llm = next((i for i, t in enumerate(a.tiers) if t != "local"), None)
    llm_rate = float(((by >= first_llm) if first_llm is not None else np.zeros(len(by), bool)).mean()) if len(by) else 0.0
    loc_i = a.tiers.index("local") if "local" in a.tiers else None
    acc_local = (by == loc_i) & (lab == 0) if loc_i is not None else np.zeros(len(by), bool)
    n_acc = int(acc_local.sum())
    wrong_acc = int((acc_local & unsup).sum())
    return {"n": int(len(idx)), "n_unsupported": int(unsup.sum()), "misses": misses,
            "local_supports": n_acc, "local_support_error_rate": wrong_acc / n_acc if n_acc else None,
            "miss_rate": misses / max(1, int(unsup.sum())), "false_alarms": fa,
            "false_alarm_rate": fa / max(1, int(sup.sum())), "accuracy": float((lab == g).mean()) if len(g) else 0.0,
            "cost_per_claim": float(cost.mean()) if len(cost) else 0.0, "llm_rate": llm_rate,
            "decided_by": {("rules" if i == -1 else a.tiers[i]): int((by == i).sum()) for i in sorted(set(by.tolist()))}}


def grid(tiers: list[str]) -> list[Policy]:
    mids = [t for t in tiers[:-1] if t != "local"]
    has_local = "local" in tiers
    if has_local and len(tiers) > 1:
        loc = list(itertools.product(LOCAL_SUPPORT, LOCAL_REFUTE, LOCAL_NEI))
    elif has_local:  # local-only: only the support threshold matters (below it the claim is flagged)
        loc = [(s, NEVER, NEVER) for s in LOCAL_SUPPORT[:-1] + [0.0]]
    else:
        loc = [(NEVER, NEVER, NEVER)]
    out = []
    for s, r, nn in loc:
        for combo in itertools.product(*[LLM_ACCEPT for _ in mids]):
            out.append(Policy(local_support=s, local_refute=r, local_nei=nn, llm=dict(zip(mids, combo))))
    return out


def ltt_calibrate(records: list[dict], tiers: list[str], alpha: float = 0.05, delta: float = 0.1,
                  tune_frac: float = 0.3, max_false_alarm: float | None = None, seed: int = 0) -> dict:
    a = to_arrays(records, tiers)
    n = len(records)
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    n_tune = int(round(tune_frac * n))
    tune, cal = np.array(perm[:n_tune], dtype=int), np.array(perm[n_tune:], dtype=int)
    policies = grid(tiers)
    scored = []
    for pol in policies:
        sim = simulate(a, pol)
        mt = metrics(a, sim, tune)
        if max_false_alarm is not None and mt["false_alarm_rate"] > max_false_alarm:
            continue
        scored.append((pol, sim, mt))
    # fixed order: most expensive first (ties: lower tuning miss rate first). The safest policy (everything to
    # the last tier) has the highest cost, so it is tested first.
    scored.sort(key=lambda x: (-x[2]["cost_per_claim"] - x[2]["llm_rate"] * 1e-6, x[2]["miss_rate"]))
    certified, chosen, tested = [], None, 0
    for pol, sim, _ in scored:
        mc = metrics(a, sim, cal)
        k, m = mc["misses"], mc["n_unsupported"]
        pval = binom_cdf(k, m, alpha) if m else 1.0
        tested += 1
        if pval <= delta:
            chosen = (pol, sim, mc, pval)
            certified.append(pol)
        else:
            break
    safest = scored[0] if scored else None
    result = {"alpha": alpha, "delta": delta, "n_records": n, "n_tune": int(len(tune)), "n_cal": int(len(cal)),
              "tiers": tiers, "candidates": len(scored), "tested": tested, "certified_count": len(certified)}
    if chosen is None:
        pol = safest[0] if safest else Policy()
        mc = metrics(a, safest[1], cal) if safest else {}
        pol.alpha, pol.delta, pol.certified, pol.n_calibration = alpha, delta, False, int(len(cal))
        pol.stats = {"calibration": mc, "note": "no policy could be certified at this alpha; using the safest one"}
        result["policy"] = pol.to_dict()
        return result
    pol, sim, mc, pval = chosen
    pol.alpha, pol.delta, pol.certified, pol.n_calibration = alpha, delta, True, int(len(cal))
    pol.stats = {"calibration": mc, "p_value": pval,
                 "miss_rate_upper_95": clopper_pearson_upper(mc["misses"], mc["n_unsupported"]),
                 "all_records": metrics(a, sim)}
    result["policy"] = pol.to_dict()
    # reference points for the report
    if safest:
        result["all_to_last_tier"] = metrics(a, safest[1], cal)
    if "local" in tiers:
        loc_only = Arrays(a.gold, a.readable, a.veto, a.local, {}, ["local"])
        result["local_only_argmax"] = metrics(loc_only, simulate(loc_only, Policy(local_support=0.0)), cal)
    return result


def pareto(records: list[dict], tiers: list[str]) -> list[dict]:
    """Cost vs miss rate of every grid policy on all records, reduced to the Pareto frontier (for figures)."""
    a = to_arrays(records, tiers)
    pts = []
    for pol in grid(tiers):
        m = metrics(a, simulate(a, pol))
        pts.append({"cost": m["cost_per_claim"], "miss_rate": m["miss_rate"], "false_alarm_rate": m["false_alarm_rate"],
                    "llm_rate": m["llm_rate"], "policy": {k: v for k, v in pol.to_dict().items()
                                                          if k in ("local_support", "local_refute", "local_nei", "llm")}})
    pts.sort(key=lambda p: (p["cost"], p["miss_rate"]))
    front, best = [], float("inf")
    for p in pts:
        if p["miss_rate"] < best - 1e-12:
            front.append(p)
            best = p["miss_rate"]
    return front


def validity_check(records: list[dict], tiers: list[str], alpha: float, delta: float, trials: int = 200,
                   test_frac: float = 0.5, seed: int = 0) -> dict:
    """Empirical check of the guarantee: repeatedly split records into calibration and test halves, calibrate on
    one, measure the miss rate on the other. The share of trials with test miss rate > alpha should be about
    delta or less (up to the noise of the finite test half)."""
    rng = random.Random(seed)
    viol, rates, costs, llm = 0, [], [], []
    for t in range(trials):
        perm = list(range(len(records)))
        rng.shuffle(perm)
        cut = int(len(perm) * (1 - test_frac))
        cal = [records[i] for i in perm[:cut]]
        test = [records[i] for i in perm[cut:]]
        res = ltt_calibrate(cal, tiers, alpha, delta, seed=t)
        pol = Policy.from_dict(res["policy"])
        a = to_arrays(test, tiers)
        m = metrics(a, simulate(a, pol))
        rates.append(m["miss_rate"])
        costs.append(m["cost_per_claim"])
        llm.append(m["llm_rate"])
        viol += m["miss_rate"] > alpha
    return {"trials": trials, "violation_rate": viol / trials, "delta": delta, "alpha": alpha,
            "mean_test_miss_rate": float(np.mean(rates)), "mean_cost_per_claim": float(np.mean(costs)),
            "mean_llm_rate": float(np.mean(llm))}


def load_records(path: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
