# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Single-agent baseline: one model searches and writes the report itself (no planning, no subagents)."""
from __future__ import annotations

import datetime as dt

from .config import Settings
from .lead import LeadOutcome
from .llm import LLM, BudgetExceeded, append_user, btype, tool_uses
from .prompts import SINGLE_COMPLETE_TOOL, SINGLE_SYSTEM
from .sources import SourceRegistry, collect_sources
from .subagent import Emit, SubagentResult


async def run_single(llm: LLM, settings: Settings, query: str, max_searches: int, emit: Emit) -> LeadOutcome:
    registry = SourceRegistry()
    system = SINGLE_SYSTEM.format(date=dt.date.today().isoformat(), max_searches=max_searches)
    tools = [{"type": settings.web_search_tool_type, "name": "web_search", "max_uses": max_searches}, SINGLE_COMPLETE_TOOL]
    base = dict(model=settings.lead_model, max_tokens=settings.lead_max_tokens, system=system, tools=tools)
    messages: list[dict] = [{"role": "user", "content": query}]
    searches = 0
    await emit("single_started", {"query": query})
    report = ""
    for _ in range(settings.lead_max_steps):
        try:
            resp = await llm.create(messages=messages, **base)
        except BudgetExceeded:
            break
        collect_sources(resp.content, registry)
        searches += sum(1 for b in resp.content if btype(b) == "server_tool_use")
        messages.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason == "pause_turn":
            continue
        done = next((u for u in tool_uses(resp) if u.name == "complete_task"), None)
        if done and (done.input or {}).get("report"):
            report = done.input["report"]
            break
        append_user(messages, "Continue researching if needed, then call complete_task with the report.")
    if not report:
        append_user(messages, "Write the final report now with complete_task.")
        resp = await llm.create(messages=messages, tool_choice={"type": "tool", "name": "complete_task"},
                                allow_over_budget=True, **base)
        collect_sources(resp.content, registry)
        done = next((u for u in tool_uses(resp) if u.name == "complete_task"), None)
        report = (done.input or {}).get("report", "") if done else ""
    sub = SubagentResult(id="single", objective=query, status="completed", searches=searches, sources=registry)
    await emit("single_completed", {"searches": searches, "sources": len(registry)})
    return LeadOutcome(report=report, subagents=[sub], sources=registry, rounds=1)
