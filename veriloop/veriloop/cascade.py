# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""The verification cascade: rules -> trained local verifier -> Claude tiers, cheapest first.

Each claim stops at the first tier that is confident enough; the rest go up. Thresholds come from a *policy*
calibrated offline (``veriloop.conformal``) so that the end-to-end rate of unsupported claims that pass as
SUPPORTED stays below a chosen alpha, with probability at least 1 - delta, at the lowest cost.

The decision rule (``decide``) is a pure function of the tier outputs. Online, tiers are called lazily; offline
(calibration, evaluation), all tier outputs are precomputed and the same function replays any policy. A unit
test checks that the vectorized calibration code makes the same decisions as this function.

Production features:

* **Budgets.** A job may make at most ``max_llm_calls`` Claude calls and spend ``max_cost_usd``; claims that
  would exceed it are flagged as uncertain (never silently accepted).
* **Degradation.** If a Claude tier fails (outage, circuit breaker open), the claim is decided by the best
  lower tier with ``degraded=True``; such decisions are outside the calibrated guarantee and are marked so.
* **Online audit.** A random ``audit_rate`` share of claims accepted by the local tier is also checked by the
  last tier. Disagreements are recorded (``AuditMonitor``) to detect drift between calibration data and live
  traffic; the audited claim takes the stronger tier's verdict.
* **Verdict cache.** Tier outputs are cached by (tier version, claim, evidence hash), so re-verifying a
  repaired report only pays for the sentences that changed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import random
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .claude import CircuitOpen
from .llm_tier import LLMTier
from .local import LocalBackend
from .rules import RuleSignals
from .types import LABELS, NEI, REF, SUP, Claim, Page, Passage, TierOutput, Verdict

log = logging.getLogger(__name__)
NEVER = 1.01  # a threshold no probability reaches: always escalate


@dataclass
class Policy:
    """Thresholds of the cascade. ``local`` thresholds apply to the local verifier's claim-level probabilities;
    ``llm[name]`` is the confidence above which an intermediate Claude tier's verdict is accepted."""

    local_support: float = 0.9
    local_refute: float = 0.9
    local_nei: float = NEVER
    llm: dict[str, float] = field(default_factory=dict)
    # provenance of the calibration
    alpha: float | None = None
    delta: float | None = None
    certified: bool = False
    n_calibration: int = 0
    stats: dict = field(default_factory=dict)
    # what "unsupported" was measured against: "gold" (human labels) or "claude" (the last Claude tier's verdicts)
    reference: str = "gold"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Policy":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @classmethod
    def load(cls, path: str | Path | None) -> "Policy":
        if path and Path(path).exists():
            return cls.from_dict(json.loads(Path(path).read_text()))
        return cls()

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def local_claim_probs(passage_probs: list[dict[str, float]]) -> tuple[dict[str, float], int]:
    """Claim-level probabilities from per-passage probabilities: the passage that most supports or most refutes
    the claim decides (whichever is stronger). Returns the probabilities and the passage index."""
    if not passage_probs:
        return {SUP: 0.0, REF: 0.0, NEI: 1.0}, -1
    i_s = max(range(len(passage_probs)), key=lambda i: passage_probs[i][SUP])
    i_r = max(range(len(passage_probs)), key=lambda i: passage_probs[i][REF])
    i = i_s if passage_probs[i_s][SUP] >= passage_probs[i_r][REF] else i_r
    return passage_probs[i], i


def local_decision(p: dict[str, float], veto: bool, pol: Policy) -> str | None:
    """Label the local tier may decide on its own, or None to escalate."""
    top = max(LABELS, key=lambda l: p[l])
    if top == SUP and p[SUP] >= pol.local_support and not veto:
        return SUP
    if top == REF and p[REF] >= pol.local_refute:
        return REF
    if top == NEI and p[NEI] >= pol.local_nei:
        return NEI
    return None


def llm_decision(out: TierOutput, threshold: float) -> str | None:
    if out.error:
        return None
    if out.confidence >= threshold and (out.label != SUP or out.grounded is not False):
        return out.label
    return None


def decide(readable: bool, veto: bool, outputs: dict[str, TierOutput], tiers: list[str], pol: Policy
           ) -> tuple[str, str]:
    """Pure decision rule. ``tiers`` = ['local', <llm tier names...>]. Returns (label, decided_by); decided_by
    is 'pending:<tier>' if the next tier's output is needed but missing."""
    if not readable:
        return NEI, "rules"
    for k, t in enumerate(tiers):
        out = outputs.get(t)
        if out is None:
            return NEI, f"pending:{t}"
        last = k == len(tiers) - 1
        if t == "local":
            lab = local_decision(out.probs, veto, pol)
            if last and lab is None:  # local-only cascade: support must clear the threshold, else abstain
                top = max(LABELS, key=lambda l: out.probs[l])
                lab = REF if top == REF else NEI
        else:
            lab = out.label if last and not out.error else llm_decision(out, pol.llm.get(t, NEVER))
        if lab is not None:
            return lab, t
    return NEI, "exhausted"


class VerdictCache:
    def __init__(self, path: str | Path = "data/verdict_cache.db"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS v (k TEXT PRIMARY KEY, out TEXT NOT NULL, ts REAL NOT NULL)")
        self._lock = threading.Lock()

    @staticmethod
    def key(version: str, claim: str, evidence: str) -> str:
        return hashlib.sha256(f"{version}\x00{claim}\x00{evidence}".encode()).hexdigest()

    def get(self, k: str) -> TierOutput | None:
        with self._lock:
            row = self._db.execute("SELECT out FROM v WHERE k=?", (k,)).fetchone()
        if not row:
            return None
        out = TierOutput.from_dict(json.loads(row[0]))
        out.cached, out.cost_usd, out.latency_ms = True, 0.0, 0.0
        return out

    def put(self, k: str, out: TierOutput) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO v VALUES (?,?,?)", (k, json.dumps(out.to_dict()), time.time()))
            self._db.commit()


class AuditMonitor:
    """Tracks disagreement between the local tier and the last tier on randomly audited claims.

    The calibrated guarantee assumes live claims look like the calibration claims. If the share of locally
    accepted SUPPORTS that the last tier rejects rises clearly above the share of locally accepted SUPPORTS that
    were wrong during calibration (``local_support_error_rate``), the alarm turns on
    and the policy should be recalibrated (``python -m training.calibrate``)."""

    def __init__(self, path: str | Path = "data/audit.jsonl", expected_rate: float | None = None):
        self.path = Path(path)
        self.expected = expected_rate

    def record(self, claim: str, local: TierOutput, top: TierOutput) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"ts": time.time(), "claim": claim, "local": local.label, "top": top.label,
                                 "local_conf": round(local.confidence, 4)}) + "\n")

    def status(self, last_n: int = 500) -> dict:
        if not self.path.exists():
            return {"audited": 0}
        rows = [json.loads(l) for l in self.path.read_text().splitlines()[-last_n:] if l.strip()]
        acc_sup = [r for r in rows if r["local"] == SUP]
        bad = sum(r["top"] != SUP for r in acc_sup)
        n = len(acc_sup)
        lo, hi = wilson(bad, n)
        alarm = bool(self.expected is not None and n >= 30 and lo > self.expected)
        return {"audited": len(rows), "local_supports_audited": n, "rejected_by_top_tier": bad,
                "rate": round(bad / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)],
                "expected_rate": self.expected, "drift_alarm": alarm}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


@dataclass
class Item:
    """Everything the cascade needs to decide one claim."""

    claim: Claim
    pages: dict[str, Page]
    passages: list[Passage]  # top passages over all cited URLs, best first
    ranked: dict[str, list[Passage]]  # per URL, best first
    all_passages: dict[str, list[str]]
    snippets: dict[str, list[str]]
    rules: RuleSignals
    docs: list[dict] | None = None


Emit = Callable[[str, dict], Awaitable[None]]


class Cascade:
    def __init__(self, local: LocalBackend | None, llm_tiers: list[LLMTier], policy: Policy,
                 cache: VerdictCache | None = None, audit_rate: float = 0.0, monitor: AuditMonitor | None = None,
                 max_llm_calls: int = 400, max_cost_usd: float = 5.0, seed: int | None = None,
                 trace_path: str | Path | None = None):
        self.local, self.llm_tiers, self.policy = local, llm_tiers, policy
        self.cache, self.audit_rate, self.monitor = cache, audit_rate, monitor
        self.max_llm_calls, self.max_cost = max_llm_calls, max_cost_usd
        self.rng = random.Random(seed)
        self.trace_path = Path(trace_path) if trace_path else None
        self.tiers = (["local"] if local is not None else []) + [t.name for t in llm_tiers]
        self._calls = 0
        self._spent = 0.0

    @property
    def description(self) -> dict:
        return {"tiers": ["rules"] + [("local:" + self.local.version) if self.local else None]
                + [f"{t.name}:{t.model}" for t in self.llm_tiers],
                "policy": {k: v for k, v in self.policy.to_dict().items() if k != "stats"},
                "audit_rate": self.audit_rate}

    def reset_budget(self) -> None:
        self._calls, self._spent = 0, 0.0

    async def _local(self, items: list[Item]) -> dict[int, tuple[TierOutput, Passage | None]]:
        pairs, owner = [], []
        for k, it in enumerate(items):
            for p in it.passages:
                pairs.append((it.claim.text, p.text))
                owner.append((k, p))
        t0 = time.time()
        probs = await self.local.score(pairs) if pairs else []
        per: dict[int, list[tuple[dict, Passage]]] = {}
        for (k, p), pr in zip(owner, probs):
            per.setdefault(k, []).append((pr, p))
        ms = (time.time() - t0) * 1000 / max(1, len(items))
        out = {}
        for k, it in enumerate(items):
            rows = per.get(k, [])
            cp, i = local_claim_probs([r[0] for r in rows])
            psg = rows[i][1] if i >= 0 else None
            lab = max(LABELS, key=lambda l: cp[l])
            out[k] = (TierOutput(tier="local", label=lab, confidence=cp[lab], probs=dict(cp),
                                 evidence=psg.text if psg else None, evidence_url=psg.url if psg else None,
                                 latency_ms=ms), psg)
        return out

    def _hint(self, it: Item) -> str | None:
        num = it.rules.numeric.get("best_passage", {})
        if num.get("status") == "conflict" and num.get("conflicts"):
            c, e = num["conflicts"][0]
            return f"The claim states {c}; a passage of the source states {e} for what may be the same thing."
        return None

    async def _llm(self, tier: LLMTier, it: Item, final: bool) -> TierOutput:
        from .llm_tier import DocBuilder

        if it.docs is None:
            it.docs = (tier.builder or DocBuilder()).build(it.claim, it.pages, it.ranked, it.all_passages,
                                                            it.snippets)
        ev_hash = hashlib.sha256(json.dumps([d["source"]["data"] for d in it.docs]).encode()).hexdigest()
        key = VerdictCache.key(tier.version + (":final" if final else ""), it.claim.text + "\x00" +
                               it.claim.context, ev_hash) if self.cache else None
        if key and (hit := self.cache.get(key)):
            return hit
        if self._calls >= self.max_llm_calls or self._spent >= self.max_cost:
            return TierOutput(tier=tier.name, label=NEI, confidence=0.0, error="budget")
        self._calls += 1
        try:
            out = await tier.verify(it.claim, it.docs, self._hint(it), final)
        except CircuitOpen as e:
            return TierOutput(tier=tier.name, label=NEI, confidence=0.0, error=f"unavailable: {e}")
        except Exception as e:  # API error after retries
            log.warning("tier %s failed on claim %d: %s", tier.name, it.claim.id, e)
            return TierOutput(tier=tier.name, label=NEI, confidence=0.0, error=f"{type(e).__name__}: {e}"[:300])
        self._spent += out.cost_usd
        if key and not out.error:
            self.cache.put(key, out)
        return out

    async def run(self, items: list[Item], emit: Emit | None = None) -> list[Verdict]:
        outputs: list[dict[str, TierOutput]] = [{} for _ in items]
        decided: dict[int, tuple[str, str]] = {}
        audited: set[int] = set()
        for k, it in enumerate(items):
            if not it.rules.readable:
                decided[k] = (NEI, "rules")

        if self.local is not None:
            todo = [k for k in range(len(items)) if k not in decided]
            loc = await self._local([items[k] for k in todo])
            for j, k in enumerate(todo):
                outputs[k]["local"] = loc[j][0]
        for k in range(len(items)):
            if k in decided:
                continue
            lab, by = decide(True, items[k].rules.veto_support, outputs[k], self.tiers, self.policy)
            if not by.startswith("pending"):
                decided[k] = (lab, by)
        if emit:
            n_local = sum(1 for v in decided.values() if v[1] == "local")
            await emit("tier_completed", {"tier": "local", "decided": n_local, "escalated": len(items) - len(decided)})

        # online audit of local decisions
        if self.llm_tiers and self.audit_rate > 0:
            for k, (lab, by) in list(decided.items()):
                if by == "local" and self.rng.random() < self.audit_rate:
                    audited.add(k)

        for ti, tier in enumerate(self.llm_tiers):
            final = ti == len(self.llm_tiers) - 1
            todo = [k for k in range(len(items)) if k not in decided or (final and k in audited)]
            if not todo:
                continue
            results = await asyncio.gather(*(self._llm(tier, items[k], final) for k in todo))
            for k, out in zip(todo, results):
                outputs[k][tier.name] = out
                if k in audited and k in decided:
                    if self.monitor and not out.error:
                        self.monitor.record(items[k].claim.text, outputs[k]["local"], out)
                    if not out.error:
                        decided[k] = (out.label, tier.name + "(audit)")
                    continue
                if out.error:
                    continue
                lab = out.label if final else llm_decision(out, self.policy.llm.get(tier.name, NEVER))
                if lab is not None:
                    decided[k] = (lab, tier.name)
            if emit:
                await emit("tier_completed", {"tier": tier.name, "called": len(todo),
                                              "decided": sum(1 for v in decided.values() if v[1].startswith(tier.name)),
                                              "spent_usd": round(self._spent, 4)})

        verdicts = []
        for k, it in enumerate(items):
            outs = outputs[k]
            degraded = False
            if k in decided:
                lab, by = decided[k]
            else:
                # a needed tier failed or the budget ran out: fall back to the best lower output, conservatively
                errs = [o.error for o in outs.values() if o.error]
                usable = [o for t, o in outs.items() if not o.error]
                budget = any(e == "budget" for e in errs)
                if usable:
                    best = usable[-1]
                    lab = best.label if best.label != SUP or (best.tier != "local" and best.grounded) else NEI
                    if best.tier == "local" and best.label == SUP and best.confidence >= 0.97 and not it.rules.veto_support:
                        lab = SUP
                    by = "budget" if budget else "degraded"
                else:
                    lab, by = NEI, "budget" if budget else "error"
                degraded = True
            path = [outs[t] for t in self.tiers if t in outs]
            top = next((o for o in reversed(path) if not o.error and o.label == lab), path[-1] if path else None)
            conf = top.confidence if top else (0.9 if by == "rules" else 0.0)
            ev = top.evidence if top else None
            v = Verdict(claim_id=it.claim.id, claim=it.claim.text, urls=it.claim.urls, label=lab, confidence=conf,
                        supported=lab == SUP, decided_by=by, path=path, evidence=ev,
                        evidence_url=top.evidence_url if top else None, quote=top.quote if top else None,
                        rules=it.rules.to_dict(), source_status=it.rules.source_status, audited=k in audited,
                        degraded=degraded, cost_usd=sum(o.cost_usd for o in path))
            verdicts.append(v)
        self._trace(items, outputs, verdicts)
        return verdicts

    def _trace(self, items: list[Item], outputs: list[dict[str, TierOutput]], verdicts: list[Verdict]) -> None:
        """Escalated claims with fresh Claude verdicts: the training stream for distillation (active learning:
        these are exactly the claims the local model was unsure about)."""
        if not self.trace_path:
            return
        rows = []
        for it, outs, v in zip(items, outputs, verdicts):
            fresh = [o for t, o in outs.items() if t != "local" and not o.cached and not o.error]
            if not fresh:
                continue
            rows.append({"ts": time.time(), "claim": it.claim.text, "context": it.claim.context, "urls": it.claim.urls,
                         "passages": [p.text for p in it.passages[:4]], "rules": it.rules.reasons,
                         "veto": it.rules.veto_support, "readable": it.rules.readable, "tiers": self.tiers,
                         "outputs": {t: o.to_dict() for t, o in outs.items()}, "final": v.label,
                         "decided_by": v.decided_by})
        if rows:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.trace_path, "a") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")


def describe_decisions(verdicts: list[Verdict]) -> dict:
    by: dict[str, int] = {}
    for v in verdicts:
        key = v.decided_by.split("(")[0]
        by[key] = by.get(key, 0) + 1
    n = len(verdicts) or 1
    llm = sum(1 for v in verdicts if any(p.tier != "local" and not p.cached and not p.error for p in v.path))
    return {"decided_by": by, "llm_call_rate": round(llm / n, 4), "degraded": sum(v.degraded for v in verdicts),
            "audited": sum(v.audited for v in verdicts), "cost_usd": round(sum(v.cost_usd for v in verdicts), 6)}


def json_default(o: Any) -> Any:
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(type(o))
