# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Thin wrapper around the Anthropic client: retries, usage accounting, message helpers."""
from __future__ import annotations

import asyncio
import logging
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

import anthropic

from .config import Settings

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class Usage:
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    web_search_requests: int = 0

    def add(self, u: Any) -> None:
        self.requests += 1
        if u is None:
            return
        for name in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            setattr(self, name, getattr(self, name) + (getattr(u, name, 0) or 0))
        stu = getattr(u, "server_tool_use", None)
        if stu is not None:
            self.web_search_requests += getattr(stu, "web_search_requests", 0) or 0


class BudgetExceeded(RuntimeError):
    """The job's token budget is used up (TOKEN_BUDGET); agents must finish with what they have."""


class LLM:
    """One instance per research job, so usage is tracked per job."""

    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        self.client = client or anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key, max_retries=0)
        self.usage: dict[str, Usage] = defaultdict(Usage)

    @property
    def tokens_used(self) -> int:
        return sum(u.input_tokens + u.output_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens
                   for u in self.usage.values())

    @property
    def cost_usd(self) -> float:
        from veriloop.pricing import usage_cost

        return sum(usage_cost(m, asdict(u)) for m, u in self.usage.items())

    async def create(self, *, thinking_budget: int = 0, allow_over_budget: bool = False, **kwargs: Any) -> Any:
        budget = getattr(self.settings, "token_budget", 0)
        if budget and not allow_over_budget and self.tokens_used >= budget:
            raise BudgetExceeded(f"token budget of {budget} used up")
        from veriloop.thinking import apply_thinking

        effort = kwargs.pop("effort", None)
        apply_thinking(kwargs, thinking_budget, effort)
        if getattr(self.settings, "prompt_cache", True):
            kwargs = with_prompt_cache(kwargs)
        if self.settings.anthropic_betas:
            kwargs.setdefault("extra_headers", {})["anthropic-beta"] = ",".join(self.settings.anthropic_betas)

        retries = self.settings.request_max_retries
        for attempt in range(retries + 1):
            try:
                resp = await self.client.messages.create(**kwargs)
                self.usage[kwargs.get("model", "?")].add(getattr(resp, "usage", None))
                return resp
            except anthropic.APIStatusError as e:
                if e.status_code not in RETRYABLE_STATUS or attempt == retries:
                    raise
                err: Exception = e
                wait = _retry_after(e)
                if wait is not None:  # rate limited: the API says how long until capacity frees up
                    log.warning("rate limited; waiting %.0fs as the API asks", wait)
                    await asyncio.sleep(min(90.0, wait + random.random()))
                    continue
            except anthropic.APIConnectionError as e:
                if attempt == retries:
                    raise
                err = e
            delay = min(60.0, (2**attempt) + random.random())
            log.warning("Claude API error (%s); retrying in %.1fs", err, delay)
            await asyncio.sleep(delay)
        raise RuntimeError("unreachable")

    def usage_report(self) -> dict[str, dict[str, int]]:
        return {model: asdict(u) for model, u in self.usage.items()}


def _retry_after(e: Exception) -> float | None:
    try:
        v = e.response.headers.get("retry-after")  # type: ignore[attr-defined]
        return float(v) if v is not None else None
    except Exception:
        return None


CACHE = {"type": "ephemeral"}


def with_prompt_cache(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Two cache breakpoints for agent loops: after tools + system, and after the newest user turn.

    Each turn of a tool loop resends the whole history; with the breakpoint on the newest user turn,
    the next call reads everything before it from cache at a tenth of the input price. The history
    itself is never modified: only the request copies carry cache_control, so old breakpoints never
    pile up past the API's limit of four. Prompts shorter than the model's minimum are simply not cached.
    """
    kw = dict(kwargs)
    if isinstance(kw.get("system"), str) and kw["system"]:
        kw["system"] = [{"type": "text", "text": kw["system"], "cache_control": CACHE}]
    msgs = kw.get("messages") or []
    if len(msgs) > 1 and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "user":
        last = dict(msgs[-1])
        content = last.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        if blocks and isinstance(blocks[-1], dict) and blocks[-1].get("type") in ("text", "tool_result"):
            blocks[-1] = {**blocks[-1], "cache_control": CACHE}
            last["content"] = blocks
            kw["messages"] = msgs[:-1] + [last]
    return kw


# ---------- message helpers ----------

def btype(block: Any) -> str | None:
    return block.get("type") if isinstance(block, dict) else getattr(block, "type", None)


def tool_uses(resp: Any) -> list[Any]:
    return [b for b in resp.content if btype(b) == "tool_use"]


def text_of(resp: Any) -> str:
    return "".join(getattr(b, "text", "") for b in resp.content if btype(b) == "text")


def append_user(messages: list[dict], content: str | list[dict]) -> None:
    """Append a user turn, merging with a trailing user turn so roles keep alternating.

    Tool results stay at the front of the merged content, as the API requires.
    """
    new = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    if messages and messages[-1]["role"] == "user":
        prev = messages[-1]["content"]
        prev = [{"type": "text", "text": prev}] if isinstance(prev, str) else list(prev)
        merged = prev + new
        merged.sort(key=lambda b: 0 if btype(b) == "tool_result" else 1)
        messages[-1] = {"role": "user", "content": merged}
    else:
        messages.append({"role": "user", "content": new})


def tool_result(tool_use_id: str, content: str, is_error: bool = False) -> dict:
    block = {"type": "tool_result", "tool_use_id": tool_use_id, "content": content}
    if is_error:
        block["is_error"] = True
    return block
