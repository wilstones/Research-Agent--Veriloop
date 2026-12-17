# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Thinking settings for current Claude models.

Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5 reject thinking {"type": "enabled", "budget_tokens": N}.
They take thinking {"type": "adaptive"} and steer depth with output_config.effort
(low | medium | high | xhigh | max). Thinking tokens count toward max_tokens, so callers keep headroom.
Older configuration still speaks in token budgets; budget_to_effort maps them.
"""
from __future__ import annotations

import os
from typing import Any

EFFORTS = ("low", "medium", "high", "xhigh", "max")


def budget_to_effort(budget: int) -> str:
    if budget <= 2000:
        return "low"
    if budget <= 8000:
        return "medium"
    return "high"


def apply_thinking(req: dict[str, Any], budget: int = 0, effort: str | None = None) -> dict[str, Any]:
    """Set adaptive thinking (when a budget is given) and an effort level, merging into any output_config."""
    if budget and budget > 0:
        req["thinking"] = {"type": "adaptive"}
        effort = effort or budget_to_effort(budget)
    if effort:
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {EFFORTS}, got {effort!r}")
        oc = dict(req.get("output_config") or {})
        oc.setdefault("effort", effort)
        req["output_config"] = oc
    return req


def env_effort(name: str, default: str | None) -> str | None:
    v = (os.getenv(name) or "").strip().lower()
    if v in ("", "default"):
        return default
    if v in ("none", "off"):
        return None
    return v
