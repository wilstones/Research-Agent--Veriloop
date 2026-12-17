# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Build a ready-to-use VeriLoop engine from settings (environment variables, see .env.example)."""
from __future__ import annotations

import logging
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from .cascade import AuditMonitor, Cascade, Policy, VerdictCache
from .claude import Claude
from .decompose import Decomposer
from .engine import VeriLoop
from .fetch import PageFetcher
from .llm_tier import DocBuilder, LLMTier
from .local import LexicalBackend, load_local
from .retrieval import Retriever

log = logging.getLogger(__name__)


@dataclass
class VerifierSettings:
    local_verifier: str = "pilot"  # pilot | hf | lexical | none
    local_verifier_path: str | None = None
    # ordered Claude tiers, cheapest first: "name=model[:thinking_budget]" separated by commas
    llm_tiers: str = "haiku=claude-haiku-5-5,sonnet=claude-sonnet-5-5"
    final_tier_samples: int = 1
    policy_path: str = "models/cascade_policy.json"
    local_policy_path: str = "models/local_policy.json"  # used when only the local tier runs
    audit_rate: float = 0.05
    max_llm_calls: int = 300
    max_cost_usd: float = 3.0
    top_k: int = 4
    max_doc_chars: int = 30000
    decompose: str = "auto"  # auto | off
    decompose_model: str = "claude-haiku-5-5"
    retriever_model: str | None = None
    page_cache_dir: str = "data/page_cache"
    verdict_cache_path: str = "data/verdict_cache.db"
    audit_log_path: str = "data/audit.jsonl"
    trace_path: str | None = "data/traces/escalations.jsonl"  # distillation stream; None disables
    fetch_timeout_s: float = 20.0
    seed: int | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "VerifierSettings":
        e = os.getenv
        d = cls()
        return cls(
            local_verifier=e("LOCAL_VERIFIER", d.local_verifier),
            local_verifier_path=e("LOCAL_VERIFIER_PATH") or None,
            llm_tiers=e("LLM_TIERS", d.llm_tiers),
            final_tier_samples=int(e("FINAL_TIER_SAMPLES", str(d.final_tier_samples))),
            policy_path=e("CASCADE_POLICY", d.policy_path),
            local_policy_path=e("LOCAL_POLICY", d.local_policy_path),
            audit_rate=float(e("AUDIT_RATE", str(d.audit_rate))),
            max_llm_calls=int(e("VERIFY_MAX_LLM_CALLS", str(d.max_llm_calls))),
            max_cost_usd=float(e("VERIFY_MAX_COST_USD", str(d.max_cost_usd))),
            top_k=int(e("VERIFY_TOP_K", str(d.top_k))),
            max_doc_chars=int(e("VERIFY_MAX_DOC_CHARS", str(d.max_doc_chars))),
            decompose=e("DECOMPOSE", d.decompose),
            decompose_model=e("DECOMPOSE_MODEL", d.decompose_model),
            retriever_model=e("RETRIEVER_MODEL") or None,
            page_cache_dir=e("PAGE_CACHE_DIR", d.page_cache_dir),
            verdict_cache_path=e("VERDICT_CACHE", d.verdict_cache_path),
            audit_log_path=e("AUDIT_LOG", d.audit_log_path),
            trace_path=(e("TRACE_PATH", d.trace_path or "") or None),
            fetch_timeout_s=float(e("FETCH_TIMEOUT_S", str(d.fetch_timeout_s))),
        )


def parse_tiers(spec: str) -> list[tuple[str, str, int]]:
    out = []
    for part in [p.strip() for p in spec.split(",") if p.strip()]:
        name, _, rest = part.partition("=")
        model, _, think = rest.partition(":")
        out.append((name.strip(), model.strip(), int(think or 0)))
    return out


_LOCAL_CACHE: dict[tuple, object] = {}


ACTIVE_LOCAL = Path("models/active_local.json")


def active_local_path(s: VerifierSettings) -> str | None:
    """LOCAL_VERIFIER_PATH wins; otherwise the model `training.improve` last adopted; otherwise the default."""
    if s.local_verifier_path and s.local_verifier_path.rstrip("/") != "models/pilot":
        return s.local_verifier_path  # an explicitly chosen model always wins
    try:
        if s.local_verifier == "pilot" and ACTIVE_LOCAL.exists():
            path = json.loads(ACTIVE_LOCAL.read_text()).get("path")
            if path and (Path(path) / "model.pt").exists():
                return path
    except (OSError, ValueError):
        log.warning("ignoring unreadable %s", ACTIVE_LOCAL)
    return s.local_verifier_path


def build_local(s: VerifierSettings):
    if s.local_verifier == "none":
        return None
    path = active_local_path(s)
    key = (s.local_verifier, path)
    if key in _LOCAL_CACHE:
        return _LOCAL_CACHE[key]
    try:
        backend = load_local(s.local_verifier, path)
    except Exception as e:
        log.warning("local verifier %s unavailable (%s); using the lexical fallback", s.local_verifier, e)
        backend = LexicalBackend()
    _LOCAL_CACHE[key] = backend
    return backend


def build_engine(s: VerifierSettings, claude: Claude | None, fetcher=None, use_llm: bool = True,
                 policy: Policy | None = None) -> VeriLoop:
    builder = DocBuilder(max_doc_chars=s.max_doc_chars)
    tiers: list[LLMTier] = []
    if use_llm and claude is not None:
        specs = parse_tiers(s.llm_tiers)
        for i, (name, model, think) in enumerate(specs):
            last = i == len(specs) - 1
            tiers.append(LLMTier(name=name, model=model, claude=claude, thinking_budget=think,
                                 samples=s.final_tier_samples if last else 1, builder=builder))
    if policy is None and not tiers and Path(s.local_policy_path).exists():
        policy = Policy.load(s.local_policy_path)
    policy = policy or Policy.load(s.policy_path)
    if not Path(s.policy_path).exists():
        log.info("no calibrated policy at %s; using default thresholds (no guarantee)", s.policy_path)
    for t in tiers[:-1]:  # an intermediate tier the calibration did not cover accepts confident grounded verdicts
        policy.llm.setdefault(t.name, 0.85)
    expected = (policy.stats or {}).get("calibration", {}).get("local_support_error_rate") if policy.certified else None
    cascade = Cascade(build_local(s), tiers, policy, cache=VerdictCache(s.verdict_cache_path),
                      audit_rate=s.audit_rate if tiers else 0.0, monitor=AuditMonitor(s.audit_log_path, expected),
                      max_llm_calls=s.max_llm_calls, max_cost_usd=s.max_cost_usd, seed=s.seed,
                      trace_path=s.trace_path if tiers else None)
    decomposer = Decomposer(claude, s.decompose_model) if (use_llm and claude is not None and s.decompose == "auto") else None
    return VeriLoop(cascade, fetcher or PageFetcher(s.page_cache_dir, timeout_s=s.fetch_timeout_s),
                    Retriever(s.retriever_model), top_k=s.top_k, decomposer=decomposer)
