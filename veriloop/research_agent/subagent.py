# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Research subagent: web_search -> think (evaluate) -> ... -> complete_task."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import anthropic

from .config import Settings
from .llm import LLM, BudgetExceeded, append_user, btype, tool_result, tool_uses
from .prompts import SUBAGENT_COMPLETE_TOOL, SUBAGENT_SYSTEM, render_subagent_task
from .sources import SourceRegistry, collect_sources

log = logging.getLogger(__name__)
Emit = Callable[[str, dict], Awaitable[None]]


@dataclass
class SubagentResult:
    id: str
    objective: str
    status: str  # completed | forced | failed
    summary: str = ""
    findings: list[dict] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    searches: int = 0
    error: str | None = None
    sources: SourceRegistry = field(default_factory=SourceRegistry, repr=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "objective": self.objective,
            "status": self.status,
            "summary": self.summary,
            "findings": self.findings,
            "gaps": self.gaps,
            "conflicts": self.conflicts,
            "searches": self.searches,
            "sources_seen": len(self.sources),
            "error": self.error,
        }


def _finalize(result: SubagentResult, payload: dict) -> SubagentResult:
    """Copy complete_task input into the result, flagging URLs never seen in search results."""
    result.summary = str(payload.get("summary", ""))
    result.gaps = [str(g) for g in payload.get("gaps") or []]
    result.conflicts = [str(c) for c in payload.get("conflicts") or []]
    findings = []
    for f in payload.get("findings") or []:
        if not isinstance(f, dict) or not f.get("claim"):
            continue
        verified, unverified = [], []
        for url in f.get("sources") or []:
            (verified if url in result.sources else unverified).append(url)
        for url in verified:
            src = result.sources.get(url)
            if src and f["claim"] not in src.claims:
                src.claims.append(f["claim"])
        findings.append({
            "claim": f["claim"],
            "sources": verified,
            "unverified_sources": unverified,
            "confidence": f.get("confidence") or ("low" if not verified else "medium"),
        })
    result.findings = findings
    return result


async def run_subagent(
    llm: LLM, settings: Settings, task: dict, agent_id: str, max_searches: int, emit: Emit
) -> SubagentResult:
    result = SubagentResult(id=agent_id, objective=task["objective"], status="running")
    system = SUBAGENT_SYSTEM.format(date=dt.date.today().isoformat(), max_searches=max_searches)
    web_search = {"type": settings.web_search_tool_type, "name": "web_search", "max_uses": max_searches}
    tools = [web_search, SUBAGENT_COMPLETE_TOOL]
    messages: list[dict] = [{"role": "user", "content": render_subagent_task(task)}]
    base = dict(model=settings.subagent_model, max_tokens=settings.subagent_max_tokens, system=system, tools=tools)

    await emit("subagent_started", {"id": agent_id, "objective": task["objective"]})
    try:
        for _ in range(settings.subagent_max_steps):
            try:
                resp = await llm.create(messages=messages, thinking_budget=settings.subagent_thinking_budget, **base)
            except BudgetExceeded:
                break
            collect_sources(resp.content, result.sources)
            for b in resp.content:
                if btype(b) == "server_tool_use":
                    result.searches += 1
                    q = (getattr(b, "input", None) or {}).get("query")
                    await emit("subagent_search", {"id": agent_id, "query": q})
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason == "pause_turn":  # long server-side tool turn; just continue it
                continue
            uses = tool_uses(resp)
            done = next((u for u in uses if u.name == "complete_task"), None)
            if done:
                result.status = "completed"
                return _finalize(result, done.input or {})
            if uses:
                append_user(messages, [tool_result(u.id, f"Unknown tool {u.name}", True) for u in uses])
            else:
                append_user(messages, "Continue the research if the objective isn't answered yet; otherwise call complete_task.")

        # Step budget exhausted: force a final report from what we have.
        append_user(messages, "Your research budget is used up. Call complete_task now with what you found.")
        resp = await llm.create(
            messages=messages, tool_choice={"type": "tool", "name": "complete_task"}, allow_over_budget=True, **base
        )
        collect_sources(resp.content, result.sources)
        done = next((u for u in tool_uses(resp) if u.name == "complete_task"), None)
        result.status = "forced"
        return _finalize(result, (done.input if done else {}) or {})
    except (anthropic.APIError, ValueError, KeyError) as e:
        log.exception("subagent %s failed", agent_id)
        result.status = "failed"
        result.error = str(e)
        return result
    finally:
        await emit("subagent_completed", {
            "id": agent_id, "status": result.status, "findings": len(result.findings),
            "searches": result.searches, "sources": len(result.sources),
        })
