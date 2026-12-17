# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Run a research job from the terminal: python -m research_agent.cli "your question" --effort medium"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .config import Settings
from .orchestrator import ResearchSystem
from .store import Store


async def main_async(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    store = Store(settings.db_path)
    system = ResearchSystem(settings, store)
    job_id = await system.submit(args.query, args.effort)

    done = asyncio.Event()

    async def tail() -> None:
        seq = 0
        while not done.is_set():
            for e in await store.events_since(job_id, seq):
                seq = e["seq"]
                print(f"[{e['type']}] {json.dumps(e['data'], ensure_ascii=False)[:200]}", file=sys.stderr)
            await asyncio.sleep(0.5)

    tailer = asyncio.create_task(tail())
    try:
        result = await system.run(job_id)
    finally:
        await asyncio.sleep(0.6)
        done.set()
        await tailer

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(result["report"])
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(result["report"])
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-agent research")
    p.add_argument("query")
    p.add_argument("--effort", choices=["low", "medium", "high"], default=None)
    p.add_argument("-o", "--output", help="write the cited markdown report here")
    p.add_argument("--json", help="write the full result (subagents, usage, sources) as JSON here")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
