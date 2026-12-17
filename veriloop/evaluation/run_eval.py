# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""Run the research configurations on a query set at an equal token budget.

    python -m evaluation.run_eval --queries evaluation/queries.jsonl --configs A,B,C,D,E --repeats 3 \
        --token_budget 400000 --out results/eval/runs.jsonl

A single  | B multi  | C multi + local-only verification and repair  | D multi + Claude-only verification and
repair (API baseline) | E multi + calibrated cascade + blame-aware repair (proposed).
Every run is appended as one JSON line; re-running skips (query, config, repeat) triples already done.
Start small (--limit 5 --repeats 1) to measure real cost before the full run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

from research_agent.config import Settings
from research_agent.orchestrator import ResearchSystem
from research_agent.store import Store

CONFIGS = {"A": "single", "B": "multi", "C": "veriloop_local", "D": "veriloop_llm", "E": "veriloop"}


def load_queries(path: str, limit: int | None) -> list[dict]:
    qs = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return qs[:limit] if limit else qs


async def main_async(a) -> None:
    base = Settings.from_env()
    settings = replace(base, token_budget=a.token_budget, db_path=a.db)
    store = Store(a.db)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["query_id"], r["config"], r["repeat"]))
    sem = asyncio.Semaphore(a.concurrency)
    queries = load_queries(a.queries, a.limit)

    async def one(q: dict, cfg: str, rep: int) -> None:
        key = (q["id"], cfg, rep)
        if key in done:
            return
        async with sem:
            system = ResearchSystem(settings, store)
            job = await system.submit(q["query"], a.effort, CONFIGS[cfg])
            try:
                res = await system.run(job)
                row = {"query_id": q["id"], "config": cfg, "repeat": rep, "query": q["query"], "result": res}
            except Exception as e:
                row = {"query_id": q["id"], "config": cfg, "repeat": rep, "query": q["query"], "error": str(e)}
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{q['id']} {cfg} #{rep}: {'error' if 'error' in row else 'ok'}", file=sys.stderr)

    await asyncio.gather(*(one(q, c, r) for q in queries for c in a.configs.split(",") for r in range(a.repeats)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default="evaluation/queries.jsonl")
    p.add_argument("--configs", default="A,B,C,D,E")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--effort", default="medium")
    p.add_argument("--token_budget", type=int, default=400_000)
    p.add_argument("--concurrency", type=int, default=2)
    p.add_argument("--db", default="data/eval.db")
    p.add_argument("--out", default="results/eval/runs.jsonl")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
