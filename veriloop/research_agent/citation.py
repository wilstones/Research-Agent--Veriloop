# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""CitationAgent: decides which sources support which sentences; the system inserts the [n] markers.

The model never re-types the report. It sees the report split into numbered sentences (list items and
table rows count as one unit each) and answers with (sentence, sources) pairs through a tool. Markers are
then inserted deterministically, so the text cannot drift, a long report cannot be truncated, and the
output costs a few hundred tokens instead of the whole report again.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

import anthropic

from .config import Settings
from .llm import LLM, tool_uses
from .prompts import CITATION_SYSTEM, SUBMIT_CITATIONS_TOOL
from .sources import Source, SourceRegistry

log = logging.getLogger(__name__)
MARKER = re.compile(r"(\s?)\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


@dataclass
class CitedReport:
    report: str
    references: list[dict] = field(default_factory=list)
    citations_inserted: int = 0
    fallback: bool = False
    method: str = "agent"  # agent | text-match | none


def _norm(text: str) -> str:
    return " ".join(MARKER.sub("", text).split())


def _rank_sources(registry: SourceRegistry, limit: int) -> list[Source]:
    """Sources backed by evidence first (claims + API-cited excerpts), then the rest."""
    scored = sorted(registry.all(), key=lambda s: (len(s.claims) * 2 + len(s.snippets)), reverse=True)
    return [s for s in scored if s.claims or s.snippets][:limit]


def _render_sources(sources: list[Source]) -> str:
    lines = []
    for i, s in enumerate(sources, 1):
        lines.append(f"[{i}] {s.title or 'Untitled'} — {s.url}" + (f" (published/updated: {s.page_age})" if s.page_age else ""))
        for c in s.claims[:8]:
            lines.append(f"    claim: {c}")
        for sn in s.snippets[:4]:
            lines.append(f"    excerpt: {sn}")
    return "\n".join(lines)


def _renumber(report: str, n_sources: int) -> tuple[str, list[int], int]:
    """Drop out-of-range numbers, renumber by first appearance. Returns (text, old ids in new order, count)."""
    order: list[int] = []
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        nums = []
        for tok in m.group(2).split(","):
            n = int(tok)
            if 1 <= n <= n_sources and n not in nums:
                nums.append(n)
        if not nums:
            return ""
        new = []
        for n in nums[:3]:
            if n not in order:
                order.append(n)
            new.append(order.index(n) + 1)
        count += 1
        return m.group(1) + "[" + ", ".join(str(x) for x in sorted(new)) + "]"

    return MARKER.sub(repl, report), order, count


def _references_md(refs: list[dict]) -> str:
    return "\n\n## Sources\n\n" + "\n".join(f"{r['n']}. [{r['title']}]({r['url']})" for r in refs)


def citation_units(report: str) -> list[tuple[int, int, str]]:
    """(start, end, text) of every sentence, list item sentence and table row in the report body."""
    from veriloop.claims import _sentences, body_of

    body = body_of(report)
    units: list[tuple[int, int, str]] = []
    offset = 0
    for line in body.splitlines(keepends=True):
        stripped = line.strip()
        line_start = offset
        offset += len(line)
        if not stripped or stripped.startswith("#") or re.fullmatch(r"\|?\s*:?-{2,}.*", stripped):
            continue
        content = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line)
        lead = len(line) - len(content)
        spans = [(0, len(content.rstrip()))] if stripped.startswith("|") else _sentences(content)
        for a, b in spans:
            while b > a and content[b - 1].isspace():
                b -= 1
            text = content[a:b]
            if len(re.findall(r"\w+", text)) >= 3:
                units.append((line_start + lead + a, line_start + lead + b, text))
    return units


def _insert_marker(text: str, nums: list[int]) -> str:
    mark = "[" + ", ".join(str(n) for n in nums) + "]"
    if text.rstrip().endswith("|"):  # table row: inside the last cell
        body = text.rstrip()[:-1].rstrip()
        return body + " " + mark + " |"
    m = re.search(r"([.!?;:][\"”’)*_]*)$", text)
    cut = m.start() if m else len(text)
    return text[:cut].rstrip() + " " + mark + text[cut:]


_INT = re.compile(r"\d+")


def _to_int(x) -> int | None:
    """Accept 3, "3", "S3", "[3]" (models do not always follow the schema to the letter)."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    m = _INT.search(str(x)) if x is not None else None
    return int(m.group()) if m else None


def parse_pairs(tool_input: dict, n_units: int, n_sources: int) -> dict[int, list[int]]:
    rows = tool_input.get("citations") if isinstance(tool_input, dict) else None
    if rows is None and isinstance(tool_input, dict):  # some answers use another key or a bare list
        rows = next((v for v in tool_input.values() if isinstance(v, list)), [])
    pairs: dict[int, list[int]] = {}
    for c in rows or []:
        if not isinstance(c, dict):
            continue
        i = _to_int(c.get("sentence", c.get("s", c.get("id", c.get("sentence_id")))))
        raw = c.get("sources", c.get("source", c.get("source_ids", [])))
        raw = raw if isinstance(raw, list) else [raw]
        nums = [n for n in (_to_int(r) for r in raw) if n is not None and 1 <= n <= n_sources]
        if i is not None and 1 <= i <= n_units and nums:
            pairs[i] = list(dict.fromkeys(pairs.get(i, []) + nums))[:3]
    return pairs


def text_match_pairs(units: list[tuple[int, int, str]], sources: list[Source], min_cover: float = 0.5) -> dict[int, list[int]]:
    """Fallback when the citation agent gives nothing usable: cite a source whose findings or excerpts share most
    of a sentence's content words, including all of its numbers. Conservative by design; the cascade still
    checks every citation it produces."""
    from veriloop.retrieval import tokenize
    from veriloop.textnum import text_number_keys

    ev = [[(set(tokenize(t)), text_number_keys(t)) for t in (s.claims + s.snippets)] for s in sources]
    pairs: dict[int, list[int]] = {}
    for idx, (_, _, text) in enumerate(units, 1):
        words, nums = set(tokenize(text)), text_number_keys(text)
        if len(words) < 3:
            continue
        scored = []
        for k, items in enumerate(ev, 1):
            best = 0.0
            for w, n in items:
                if nums and not (nums & n):
                    continue
                best = max(best, len(words & w) / len(words))
            if best >= min_cover:
                scored.append((best, k))
        if scored:
            pairs[idx] = [k for _, k in sorted(scored, reverse=True)[:2]]
    return pairs


def apply_citations(report: str, units: list[tuple[int, int, str]], pairs: dict[int, list[int]]) -> str:
    out = report
    for idx in sorted(pairs, reverse=True):
        if 1 <= idx <= len(units):
            a, b, text = units[idx - 1]
            out = out[:a] + _insert_marker(text, pairs[idx]) + out[b:]
    return out


async def add_citations(llm: LLM, settings: Settings, report: str, registry: SourceRegistry) -> CitedReport:
    sources = _rank_sources(registry, settings.citation_max_sources)
    report = MARKER.sub("", report)  # markers the lead may have typed refer to nothing
    if not sources or not report.strip():
        log.warning("citation step skipped: %d sources in the registry, %d with evidence (findings or excerpts)",
                    len(registry.all()), len(sources))
        return CitedReport(report=report, fallback=True, method="none")

    units = citation_units(report)
    numbered = "\n".join(f"S{i}: {strip_md(t)}" for i, (_, _, t) in enumerate(units, 1))
    prompt = f"<sources>\n{_render_sources(sources)}\n</sources>\n\n<sentences>\n{numbered}\n</sentences>"
    pairs: dict[int, list[int]] = {}
    try:
        resp = await llm.create(
            model=settings.citation_model, max_tokens=settings.citation_max_tokens, system=CITATION_SYSTEM,
            messages=[{"role": "user", "content": prompt}], tools=[SUBMIT_CITATIONS_TOOL],
            tool_choice={"type": "tool", "name": "submit_citations"},
        )
        raw = None
        for u in tool_uses(resp):
            if u.name == "submit_citations":
                raw = u.input or {}
                pairs = parse_pairs(raw, len(units), len(sources))
        if not pairs:
            log.warning("citation agent gave no usable citations (stop=%s): %s", getattr(resp, "stop_reason", None),
                        str(raw)[:500])
    except anthropic.APIError as e:
        log.warning("citation agent failed: %s", e)

    method = "agent"
    if not pairs:
        pairs = text_match_pairs(units, sources)
        method = "text-match"
    if not pairs:
        log.warning("no citations could be attached; returning report with source list")
        refs = [{"n": i, "title": s.title or s.url, "url": s.url} for i, s in enumerate(sources, 1)]
        return CitedReport(report=report + _references_md(refs), references=refs, fallback=True, method="none")

    cited = apply_citations(report, units, pairs)
    text, order, count = _renumber(cited, len(sources))
    refs = [{"n": i, "title": sources[old - 1].title or sources[old - 1].url, "url": sources[old - 1].url}
            for i, old in enumerate(order, 1)]
    if refs:
        text += _references_md(refs)
    return CitedReport(report=text, references=refs, citations_inserted=count, method=method,
                       fallback=method != "agent")


def strip_md(text: str) -> str:
    return re.sub(r"[*_`]+", "", text).strip()
