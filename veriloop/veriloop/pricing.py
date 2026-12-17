# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Token prices, used to report and budget the cost of every verification.

Defaults are the Claude API list prices in US dollars per million tokens as of late 2026. Prices change: put
current values in a JSON file and point PRICES_FILE at it, e.g.
{"claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5}}.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

DEFAULTS: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write": 5.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "claude-fable-5-1": {"input": 10.0, "output": 50.0, "cache_read": 0.25, "cache_write": 12.5},
}
WEB_SEARCH_PER_1000 = 10.0


@dataclass
class Price:
    input: float
    output: float
    cache_read: float
    cache_write: float


def _table() -> dict[str, dict[str, float]]:
    table = dict(DEFAULTS)
    path = os.getenv("PRICES_FILE")
    if path and os.path.exists(path):
        with open(path) as fh:
            table.update(json.load(fh))
    return table


def price(model: str) -> Price:
    t = _table()
    key = model if model in t else next((k for k in t if model.startswith(k) or k.startswith(model)), None)
    d = t.get(key or "", {"input": 2.0, "output": 10.0, "cache_read": 0.2, "cache_write": 2.5})
    return Price(d["input"], d["output"], d.get("cache_read", d["input"] * 0.1), d.get("cache_write", d["input"] * 1.25))


def usage_cost(model: str, usage) -> float:
    """Dollar cost of one response's usage object (or dict)."""
    if usage is None:
        return 0.0
    g = (lambda k: (usage.get(k) if isinstance(usage, dict) else getattr(usage, k, 0)) or 0)
    p = price(model)
    cost = (g("input_tokens") * p.input + g("output_tokens") * p.output + g("cache_read_input_tokens") * p.cache_read
            + g("cache_creation_input_tokens") * p.cache_write) / 1e6
    if isinstance(usage, dict) and usage.get("web_search_requests"):
        cost += usage["web_search_requests"] * WEB_SEARCH_PER_1000 / 1000
        return cost
    stu = usage.get("server_tool_use") if isinstance(usage, dict) else getattr(usage, "server_tool_use", None)
    if stu is not None:
        n = (stu.get("web_search_requests") if isinstance(stu, dict) else getattr(stu, "web_search_requests", 0)) or 0
        cost += n * WEB_SEARCH_PER_1000 / 1000
    return cost
