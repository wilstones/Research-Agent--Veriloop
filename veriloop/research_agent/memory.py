# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Memory: durable working memory for the LeadResearcher.

The lead saves its plan and every subagent result here. When its context window
fills up, the conversation is compacted and rebuilt from this summary, so
long research runs don't lose track of what's been covered.
"""
from __future__ import annotations

import json
from typing import Any

from .store import Store


class Memory:
    def __init__(self, store: Store, job_id: str):
        self.store = store
        self.job_id = job_id

    async def save(self, key: str, value: Any) -> None:
        await self.store.mem_set(self.job_id, key, value)

    async def get(self, key: str, default: Any = None) -> Any:
        return await self.store.mem_get(self.job_id, key, default)

    async def append(self, key: str, item: Any) -> None:
        items = await self.get(key, [])
        items.append(item)
        await self.save(key, items)

    async def context_summary(self, max_findings_per_task: int = 12) -> str:
        plan = await self.get("plan")
        results = await self.get("subagent_results", [])
        rounds = await self.get("rounds_completed", 0)
        out = [f"# Research memory (rounds completed: {rounds})", "", "## Plan"]
        out.append(json.dumps(plan, indent=2) if plan else "(no plan saved yet)")
        out.append("\n## Subagent results so far")
        if not results:
            out.append("(none yet)")
        for r in results:
            out.append(f"\n### [{r.get('id')}] {r.get('objective', '')}")
            out.append(f"Status: {r.get('status')}")
            if r.get("summary"):
                out.append(f"Summary: {r['summary']}")
            for f in (r.get("findings") or [])[:max_findings_per_task]:
                srcs = ", ".join(f.get("sources") or []) or "no source"
                out.append(f"- {f.get('claim')} ({f.get('confidence', '?')}; {srcs})")
            if r.get("gaps"):
                out.append("Gaps: " + "; ".join(r["gaps"]))
            if r.get("conflicts"):
                out.append("Conflicts: " + "; ".join(r["conflicts"]))
        return "\n".join(out)
