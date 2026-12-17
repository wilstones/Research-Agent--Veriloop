# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Source registry: every URL the subagents actually saw in search results.

Only URLs present here can be cited, so a model can't cite a URL it invented.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .llm import btype


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


@dataclass
class Source:
    url: str
    title: str = ""
    page_age: str | None = None
    snippets: list[str] = field(default_factory=list)  # text the API itself cited from this page
    claims: list[str] = field(default_factory=list)  # subagent findings attributed to this page

    def to_dict(self) -> dict:
        return {"url": self.url, "title": self.title, "page_age": self.page_age}


class SourceRegistry:
    def __init__(self) -> None:
        self._by_key: dict[str, Source] = {}

    def __len__(self) -> int:
        return len(self._by_key)

    def __contains__(self, url: str) -> bool:
        return normalize_url(url) in self._by_key

    def get(self, url: str) -> Source | None:
        return self._by_key.get(normalize_url(url))

    def add(self, url: str, title: str | None = None, page_age: str | None = None, snippet: str | None = None) -> Source:
        key = normalize_url(url)
        src = self._by_key.get(key)
        if src is None:
            src = self._by_key[key] = Source(url=url)
        if title and not src.title:
            src.title = title
        if page_age and not src.page_age:
            src.page_age = page_age
        if snippet:
            snippet = " ".join(snippet.split())
            if snippet not in src.snippets and len(src.snippets) < 6:
                src.snippets.append(snippet[:600])
        return src

    def merge(self, other: "SourceRegistry") -> None:
        for s in other.all():
            merged = self.add(s.url, s.title, s.page_age)
            for snip in s.snippets:
                self.add(s.url, snippet=snip)
            for c in s.claims:
                if c not in merged.claims:
                    merged.claims.append(c)

    def all(self) -> list[Source]:
        return list(self._by_key.values())


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def collect_sources(content: list[Any], registry: SourceRegistry) -> None:
    """Record URLs from web_search results and from text citations in a response."""
    for block in content:
        t = btype(block)
        if t == "web_search_tool_result":
            items = _get(block, "content")
            if isinstance(items, list):  # otherwise it's an error object
                for it in items:
                    if btype(it) == "web_search_result" and _get(it, "url"):
                        registry.add(_get(it, "url"), _get(it, "title"), _get(it, "page_age"))
        elif t == "text":
            for c in _get(block, "citations") or []:
                url = _get(c, "url")
                if url:
                    registry.add(url, _get(c, "title"), snippet=_get(c, "cited_text"))
