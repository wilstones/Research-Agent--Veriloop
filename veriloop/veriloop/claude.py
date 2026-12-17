# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""A small async wrapper around the Anthropic client for the verifier tiers.

Adds what a production verifier needs on top of the SDK: retries with jittered backoff on overload and rate
limits, a circuit breaker (after repeated failures, fail fast for a cool-down period so a research job degrades
to the local tiers instead of hanging), and per-model cost accounting.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import defaultdict
from typing import Any

from .pricing import usage_cost

log = logging.getLogger(__name__)
RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


class CircuitOpen(RuntimeError):
    pass


class Claude:
    def __init__(self, client: Any | None = None, api_key: str | None = None, max_retries: int = 4,
                 breaker_threshold: int = 5, breaker_cooldown_s: float = 60.0, max_concurrency: int = 8):
        if client is None:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=0)
        self.client = client
        self.max_retries = max_retries
        self.cost: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._fail_streak = 0
        self._open_until = 0.0
        self._threshold, self._cooldown = breaker_threshold, breaker_cooldown_s
        self._sem = asyncio.Semaphore(max_concurrency)

    @property
    def total_cost(self) -> float:
        return sum(self.cost.values())

    def _status(self, e: Exception) -> int | None:
        return getattr(e, "status_code", None)

    async def create(self, **kwargs: Any) -> Any:
        if time.time() < self._open_until:
            raise CircuitOpen("Claude API circuit open after repeated failures")
        model = kwargs.get("model", "?")
        err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._sem:
                    resp = await self.client.messages.create(**kwargs)
                self._fail_streak = 0
                self.calls[model] += 1
                self.cost[model] += usage_cost(model, getattr(resp, "usage", None))
                return resp
            except Exception as e:  # anthropic.APIStatusError / APIConnectionError / timeouts
                status = self._status(e)
                retryable = status in RETRYABLE or status is None and type(e).__name__ in (
                    "APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectError")
                err = e
                if not retryable or attempt == self.max_retries:
                    break
                delay = min(30.0, 2 ** attempt + random.random())
                log.warning("Claude API %s (%s); retry in %.1fs", status or type(e).__name__, model, delay)
                await asyncio.sleep(delay)
        self._fail_streak += 1
        if self._fail_streak >= self._threshold:
            self._open_until = time.time() + self._cooldown
            log.error("Claude API circuit opened for %.0fs", self._cooldown)
        assert err is not None
        raise err
