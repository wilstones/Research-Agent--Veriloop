# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""LeadResearcher: plan -> save plan -> delegate to parallel subagents -> evaluate -> loop or finish."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
from dataclasses import dataclass, field

import anthropic

from .config import EffortProfile, Settings
from .llm import LLM, BudgetExceeded, append_user, text_of, tool_result, tool_uses
from .memory import Memory
from .prompts import (
    LEAD_COMPLETE_TOOL,
    LEAD_SYSTEM,
    RETRIEVE_CONTEXT_TOOL,
    RUN_SUBAGENTS_TOOL,
    SAVE_PLAN_TOOL,
)
from .sources import SourceRegistry
from .subagent import Emit, SubagentResult, run_subagent

log = logging.getLogger(__name__)
LEAD_TOOLS = [SAVE_PLAN_TOOL, RETRIEVE_CONTEXT_TOOL, RUN_SUBAGENTS_TOOL, LEAD_COMPLETE_TOOL]


@dataclass
class LeadOutcome:
    report: str
    subagents: list[SubagentResult] = field(default_factory=list)
    sources: SourceRegistry = field(default_factory=SourceRegistry)
    rounds: int = 0
    forced: bool = False


class LeadResearcher:
    def __init__(self, llm: LLM, settings: Settings, memory: Memory, effort: str, profile: EffortProfile, emit: Emit):
        self.llm, self.settings, self.memory = llm, settings, memory
        self.effort, self.profile, self.emit = effort, profile, emit
        self.outcome = LeadOutcome(report="")
        self.total_spawned = 0
        self._sem = asyncio.Semaphore(settings.max_parallel_subagents)

    @property
    def system(self) -> str:
        p = self.profile
        return LEAD_SYSTEM.format(
            date=dt.date.today().isoformat(), effort=self.effort, max_rounds=p.max_rounds,
            max_per_round=p.max_subagents_per_round, max_total=p.max_total_subagents,
        )

    def _opening(self, query: str) -> str:
        return f"Research query:\n\n{query}"

    # ---------- tools ----------
    async def _save_plan(self, inp: dict) -> str:
        await self.memory.save("plan", inp)
        await self.emit("plan_saved", {"plan": inp})
        return "Plan saved to memory."

    async def _run_round(self, inp: dict) -> tuple[str, bool]:
        p = self.profile
        if self.outcome.rounds >= p.max_rounds:
            return "Round budget exhausted. Synthesize what you have and call complete_task.", True
        remaining = p.max_total_subagents - self.total_spawned
        tasks = [t for t in (inp.get("tasks") or []) if isinstance(t, dict) and t.get("objective")]
        tasks = tasks[: min(p.max_subagents_per_round, remaining)]
        if not tasks:
            return "No valid tasks (or subagent budget exhausted). Call complete_task.", True

        self.outcome.rounds += 1
        rnd = self.outcome.rounds
        await self.emit("round_started", {"round": rnd, "rationale": inp.get("rationale"), "tasks": len(tasks)})

        async def one(i: int, task: dict) -> SubagentResult:
            async with self._sem:
                return await run_subagent(
                    self.llm, self.settings, task, f"r{rnd}-a{i + 1}", p.subagent_max_searches, self.emit
                )

        self.total_spawned += len(tasks)
        results = await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks)))

        for r in results:
            self.outcome.subagents.append(r)
            self.outcome.sources.merge(r.sources)
            await self.memory.append("subagent_results", r.to_dict())
        await self.memory.save("rounds_completed", rnd)

        left_rounds = p.max_rounds - rnd
        left_agents = p.max_total_subagents - self.total_spawned
        payload = {
            "round": rnd,
            "results": [r.to_dict() for r in results],
            "budget_remaining": {"rounds": left_rounds, "subagents": left_agents},
        }
        await self.emit("round_completed", {"round": rnd, "budget_remaining": payload["budget_remaining"]})
        return json.dumps(payload, ensure_ascii=False), False

    # ---------- main loop ----------
    async def run(self, query: str) -> LeadOutcome:
        messages: list[dict] = [{"role": "user", "content": self._opening(query)}]
        s = self.settings
        base = dict(model=s.lead_model, max_tokens=s.lead_max_tokens, system=self.system, tools=LEAD_TOOLS)

        for step in range(s.lead_max_steps):
            await self.emit("lead_thinking", {"step": step + 1})
            try:
                resp = await self.llm.create(messages=messages, thinking_budget=s.lead_thinking_budget, **base)
            except BudgetExceeded:
                await self.emit("budget_exhausted", {"step": step + 1})
                return await self._force_finish(query, await self._compacted(query))
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "max_tokens":
                append_user(messages, "You hit the output limit. Be more concise and continue.")
                continue

            uses = tool_uses(resp)
            if not uses:
                # Plain text without a tool call: treat as a draft report if it looks like one, otherwise nudge.
                txt = text_of(resp).strip()
                if self.outcome.rounds > 0 and len(txt) > 400:
                    self.outcome.report = txt
                    return self.outcome
                append_user(messages, "Use your tools: save_plan, run_subagents, or complete_task.")
                continue

            results = []
            for u in uses:
                inp = u.input or {}
                if u.name == "complete_task" and inp.get("report"):
                    self.outcome.report = inp["report"]
                    await self.emit("lead_completed", {"rounds": self.outcome.rounds})
                    return self.outcome
                if u.name == "save_plan":
                    results.append(tool_result(u.id, await self._save_plan(inp)))
                elif u.name == "retrieve_context":
                    results.append(tool_result(u.id, await self.memory.context_summary()))
                elif u.name == "run_subagents":
                    content, is_err = await self._run_round(inp)
                    results.append(tool_result(u.id, content, is_err))
                else:
                    results.append(tool_result(u.id, f"Unknown tool or missing input: {u.name}", True))
            append_user(messages, results)

            input_tokens = getattr(getattr(resp, "usage", None), "input_tokens", 0) or 0
            if input_tokens > s.lead_context_compact_tokens:
                messages = await self._compacted(query)
                await self.emit("context_compacted", {"input_tokens": input_tokens})

        return await self._force_finish(query, messages)

    async def _compacted(self, query: str) -> list[dict]:
        summary = await self.memory.context_summary()
        return [{"role": "user", "content": (
            f"{self._opening(query)}\n\n[Your earlier conversation was compacted to save context. "
            f"Everything important is in memory, reproduced below.]\n\n{summary}\n\n"
            "Decide whether more research is needed (run_subagents) or call complete_task."
        )}]

    async def _force_finish(self, query: str, messages: list[dict]) -> LeadOutcome:
        """Step budget exhausted: force a complete_task call (without thinking)."""
        self.outcome.forced = True
        await self.emit("lead_forced_finish", {})
        kwargs = dict(
            model=self.settings.lead_model, max_tokens=self.settings.lead_max_tokens, system=self.system,
            tools=LEAD_TOOLS, tool_choice={"type": "tool", "name": "complete_task"},
        )
        nudge = "Your step budget is used up. Write the final report from the findings now via complete_task."
        for attempt_messages in (messages, await self._compacted(query)):
            msgs = list(attempt_messages)
            append_user(msgs, nudge)
            try:
                resp = await self.llm.create(messages=msgs, allow_over_budget=True, **kwargs)
            except anthropic.BadRequestError as e:  # e.g. history incompatible with thinking disabled
                log.warning("forced finish failed (%s); retrying from compacted memory", e)
                continue
            done = next((u for u in tool_uses(resp) if u.name == "complete_task"), None)
            if done and (done.input or {}).get("report"):
                self.outcome.report = done.input["report"]
                return self.outcome
        self.outcome.report = "# Research notes\n\n" + await self.memory.context_summary()
        return self.outcome
