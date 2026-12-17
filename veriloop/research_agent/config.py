# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Runtime configuration, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


@dataclass(frozen=True)
class EffortProfile:
    """Hard caps the LeadResearcher must stay inside. Scaled to query complexity."""

    max_rounds: int
    max_subagents_per_round: int
    max_total_subagents: int
    subagent_max_searches: int


EFFORT_PROFILES: dict[str, EffortProfile] = {
    "low": EffortProfile(max_rounds=1, max_subagents_per_round=2, max_total_subagents=2, subagent_max_searches=4),
    "medium": EffortProfile(max_rounds=2, max_subagents_per_round=4, max_total_subagents=6, subagent_max_searches=6),
    "high": EffortProfile(max_rounds=3, max_subagents_per_round=6, max_total_subagents=15, subagent_max_searches=10),
}


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str | None = None

    # Models: a stronger model leads, faster models do the searching.
    lead_model: str = "claude-opus-5-5"
    subagent_model: str = "claude-sonnet-5-5"
    citation_model: str = "claude-sonnet-5-5"

    lead_max_tokens: int = 16000
    subagent_max_tokens: int = 8000
    citation_max_tokens: int = 8000
    prompt_cache: bool = True

    # Thinking budgets, mapped to adaptive thinking + output_config.effort (0 = model default).
    lead_thinking_budget: int = 6000
    subagent_thinking_budget: int = 0

    # Loop limits (safety nets on top of the effort profile).
    lead_max_steps: int = 12
    subagent_max_steps: int = 8
    max_parallel_subagents: int = 5
    # When the lead's prompt grows past this many input tokens, its history is
    # compacted down to a summary pulled from Memory.
    lead_context_compact_tokens: int = 120_000
    citation_max_sources: int = 60

    web_search_tool_type: str = "web_search_20250305"
    anthropic_betas: tuple[str, ...] = field(default_factory=tuple)
    request_max_retries: int = 5

    # Pipeline mode (see orchestrator.MODES): single | multi | veriloop_local | veriloop_llm | veriloop
    default_mode: str = "veriloop"
    repair_rounds: int = 1
    repair_max_research: int = 6
    unsupported_policy: str = "flag"  # flag | remove | keep
    repair_model: str = "claude-sonnet-5-5"
    # Hard cap on agent tokens per job (0 = none); used to compare modes at an equal budget.
    token_budget: int = 0

    # Service
    db_path: str = "data/research.db"
    service_api_key: str | None = None
    max_concurrent_jobs: int = 4
    default_effort: str = "medium"

    @classmethod
    def from_env(cls) -> "Settings":
        betas = tuple(b.strip() for b in _env("ANTHROPIC_BETAS", "").split(",") if b.strip())
        return cls(
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
            lead_model=_env("LEAD_MODEL", cls.lead_model),
            subagent_model=_env("SUBAGENT_MODEL", cls.subagent_model),
            citation_model=_env("CITATION_MODEL", cls.citation_model),
            lead_max_tokens=_int("LEAD_MAX_TOKENS", cls.lead_max_tokens),
            subagent_max_tokens=_int("SUBAGENT_MAX_TOKENS", cls.subagent_max_tokens),
            citation_max_tokens=_int("CITATION_MAX_TOKENS", cls.citation_max_tokens),
            lead_thinking_budget=_int("LEAD_THINKING_BUDGET", cls.lead_thinking_budget),
            subagent_thinking_budget=_int("SUBAGENT_THINKING_BUDGET", cls.subagent_thinking_budget),
            lead_max_steps=_int("LEAD_MAX_STEPS", cls.lead_max_steps),
            subagent_max_steps=_int("SUBAGENT_MAX_STEPS", cls.subagent_max_steps),
            max_parallel_subagents=_int("MAX_PARALLEL_SUBAGENTS", cls.max_parallel_subagents),
            lead_context_compact_tokens=_int("LEAD_CONTEXT_COMPACT_TOKENS", cls.lead_context_compact_tokens),
            citation_max_sources=_int("CITATION_MAX_SOURCES", cls.citation_max_sources),
            web_search_tool_type=_env("WEB_SEARCH_TOOL_TYPE", cls.web_search_tool_type),
            anthropic_betas=betas,
            request_max_retries=_int("REQUEST_MAX_RETRIES", cls.request_max_retries),
            prompt_cache=_env("PROMPT_CACHE", "1").lower() not in ("0", "false", "off", "no"),
            db_path=_env("DB_PATH", cls.db_path),
            service_api_key=os.getenv("SERVICE_API_KEY") or None,
            max_concurrent_jobs=_int("MAX_CONCURRENT_JOBS", cls.max_concurrent_jobs),
            default_effort=_env("DEFAULT_EFFORT", cls.default_effort),
            default_mode=_env("DEFAULT_MODE", cls.default_mode),
            repair_rounds=_int("REPAIR_ROUNDS", cls.repair_rounds),
            repair_max_research=_int("REPAIR_MAX_RESEARCH", cls.repair_max_research),
            unsupported_policy=_env("UNSUPPORTED_POLICY", cls.unsupported_policy),
            repair_model=_env("REPAIR_MODEL", cls.repair_model),
            token_budget=_int("TOKEN_BUDGET", cls.token_budget),
        )
