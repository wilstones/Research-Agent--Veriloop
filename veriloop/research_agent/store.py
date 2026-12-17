# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""SQLite persistence for jobs, progress events and agent memory."""
from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
import time
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    options TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    result TEXT,
    error TEXT
);
CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    ts REAL NOT NULL,
    type TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, seq);
CREATE TABLE IF NOT EXISTS memory (
    job_id TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (job_id, key)
);
"""


class Store:
    def __init__(self, path: str):
        if path != ":memory:" and os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def _q(self, sql: str, params: tuple = (), fetch: str | None = None) -> Any:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            if fetch == "one":
                row = cur.fetchone()
                return dict(row) if row else None
            if fetch == "all":
                return [dict(r) for r in cur.fetchall()]
            return cur.lastrowid

    async def _aq(self, sql: str, params: tuple = (), fetch: str | None = None) -> Any:
        return await asyncio.to_thread(self._q, sql, params, fetch)

    # ---- jobs ----
    async def create_job(self, job_id: str, query: str, options: dict) -> None:
        now = time.time()
        await self._aq(
            "INSERT INTO jobs (id, query, options, status, created_at, updated_at) VALUES (?,?,?,?,?,?)",
            (job_id, query, json.dumps(options), "queued", now, now),
        )

    async def set_status(self, job_id: str, status: str, result: dict | None = None, error: str | None = None) -> None:
        await self._aq(
            "UPDATE jobs SET status=?, updated_at=?, result=COALESCE(?, result), error=COALESCE(?, error) WHERE id=?",
            (status, time.time(), json.dumps(result) if result is not None else None, error, job_id),
        )

    async def get_job(self, job_id: str) -> dict | None:
        row = await self._aq("SELECT * FROM jobs WHERE id=?", (job_id,), "one")
        if row:
            row["options"] = json.loads(row["options"] or "{}")
            row["result"] = json.loads(row["result"]) if row["result"] else None
        return row

    async def list_jobs(self, limit: int = 50) -> list[dict]:
        rows = await self._aq(
            "SELECT id, query, status, created_at, updated_at, error, options FROM jobs ORDER BY created_at DESC LIMIT ?",
            (limit,), "all",
        )
        for r in rows:
            o = json.loads(r.pop("options") or "{}")
            r["kind"], r["mode"], r["effort"] = o.get("kind", "research"), o.get("mode"), o.get("effort")
        return rows

    async def recent_results(self, limit: int = 300) -> list[dict]:
        rows = await self._aq("SELECT result FROM jobs WHERE status='completed' AND result IS NOT NULL "
                              "ORDER BY created_at DESC LIMIT ?", (limit,), "all")
        out = []
        for r in rows:
            try:
                out.append(json.loads(r["result"]))
            except (TypeError, ValueError):
                continue
        return out

    async def status_counts(self) -> dict:
        rows = await self._aq("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status", (), "all")
        return {r["status"]: r["n"] for r in rows}

    async def mark_interrupted(self) -> None:
        """Jobs left running by a previous process can't resume; mark them failed."""
        await self._aq(
            "UPDATE jobs SET status='failed', error='interrupted by server restart', updated_at=? "
            "WHERE status IN ('queued','running')",
            (time.time(),),
        )

    # ---- events ----
    async def add_event(self, job_id: str, type_: str, data: dict) -> None:
        await self._aq(
            "INSERT INTO events (job_id, ts, type, data) VALUES (?,?,?,?)",
            (job_id, time.time(), type_, json.dumps(data, default=str)),
        )

    async def events_since(self, job_id: str, seq: int = 0) -> list[dict]:
        rows = await self._aq(
            "SELECT seq, ts, type, data FROM events WHERE job_id=? AND seq>? ORDER BY seq", (job_id, seq), "all"
        )
        for r in rows:
            r["data"] = json.loads(r["data"])
        return rows

    # ---- memory ----
    async def mem_set(self, job_id: str, key: str, value: Any) -> None:
        await self._aq(
            "INSERT INTO memory (job_id, key, value, updated_at) VALUES (?,?,?,?) "
            "ON CONFLICT(job_id, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (job_id, key, json.dumps(value, default=str), time.time()),
        )

    async def mem_get(self, job_id: str, key: str, default: Any = None) -> Any:
        row = await self._aq("SELECT value FROM memory WHERE job_id=? AND key=?", (job_id, key), "one")
        return json.loads(row["value"]) if row else default
