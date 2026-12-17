# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Message Batches API helper: offline labelling at half price.

Calibration, distillation and evaluation need Claude verdicts on thousands of claims but not in real time;
the Batch API processes them asynchronously at a 50% discount. Live verification never uses this path.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

log = logging.getLogger(__name__)


async def run_batch(client: Any, requests: dict[str, dict], poll_s: float = 30.0, chunk: int = 10000) -> dict[str, Any]:
    """``requests``: custom_id -> Messages API params. Returns custom_id -> message (or an Exception)."""
    out: dict[str, Any] = {}
    items = list(requests.items())
    for k in range(0, len(items), chunk):
        part = items[k: k + chunk]
        batch = await client.messages.batches.create(
            requests=[{"custom_id": cid, "params": params} for cid, params in part])
        log.info("batch %s submitted (%d requests)", batch.id, len(part))
        while True:
            b = await client.messages.batches.retrieve(batch.id)
            if b.processing_status == "ended":
                break
            await asyncio.sleep(poll_s)
        results = await client.messages.batches.results(batch.id)
        if hasattr(results, "__aiter__"):
            async for entry in results:
                out[entry.custom_id] = _unwrap(entry)
        else:
            for entry in results:
                out[entry.custom_id] = _unwrap(entry)
    return out


def _unwrap(entry: Any) -> Any:
    r = entry.result
    if getattr(r, "type", None) == "succeeded":
        return r.message
    return RuntimeError(f"batch request {entry.custom_id} {getattr(r, 'type', 'failed')}")
