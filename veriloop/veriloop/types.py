# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Shared data types for the verification engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

LABELS = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
SUP, REF, NEI = LABELS


@dataclass
class Claim:
    """One verifiable statement from a report, with the URLs it cites."""

    id: int
    text: str  # the sentence with citation markers removed
    urls: list[str]
    context: str = ""  # heading and previous sentence, used only to resolve references ("it", "the firm")
    span: tuple[int, int] = (0, 0)  # character span of the sentence in the report
    markers: list[int] = field(default_factory=list)  # reference numbers cited
    parent: int | None = None  # set for sub-claims produced by decomposition

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Page:
    url: str
    text: str = ""
    status: str = "ok"  # ok | dead | blocked | unreachable | empty | unsupported | provided | snippets
    title: str = ""
    fetched_at: float = 0.0
    content_hash: str = ""
    error: str | None = None
    from_cache: bool = False

    @property
    def readable(self) -> bool:
        return self.status in ("ok", "provided", "snippets") and len(self.text.strip()) > 0


@dataclass
class Passage:
    url: str
    text: str
    index: int  # position in the page (for stable ordering and context windows)
    score: float = 0.0


@dataclass
class TierOutput:
    """What one tier of the cascade said about one claim."""

    tier: str
    label: str
    confidence: float
    probs: dict[str, float] = field(default_factory=dict)
    evidence: str | None = None  # passage the decision rests on
    evidence_url: str | None = None
    quote: str | None = None  # exact text the LLM cited (Citations API), when available
    grounded: bool | None = None  # LLM verdict backed by a citation whose text is consistent with the claim
    reason: str | None = None
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    error: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["probs"] = {k: round(v, 4) for k, v in self.probs.items()}
        d["confidence"] = round(self.confidence, 4)
        d["cost_usd"] = round(self.cost_usd, 6)
        d["latency_ms"] = round(self.latency_ms, 1)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TierOutput":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Verdict:
    claim_id: int
    claim: str
    urls: list[str]
    label: str
    confidence: float
    supported: bool
    decided_by: str  # rules | <tier name> | budget | error
    path: list[TierOutput] = field(default_factory=list)
    evidence: str | None = None
    evidence_url: str | None = None
    quote: str | None = None
    rules: dict = field(default_factory=dict)
    source_status: dict[str, str] = field(default_factory=dict)
    conflict: bool = False  # cited sources disagree
    audited: bool = False  # also sent to the top tier for online monitoring
    degraded: bool = False  # a tier failed and a lower tier decided
    origin: str | None = None  # where the error came from (set by localization)
    repair: str | None = None  # what was done about it
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = [p.to_dict() for p in self.path]
        d["confidence"] = round(self.confidence, 4)
        d["cost_usd"] = round(self.cost_usd, 6)
        return d
