# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""Surgical repair of unsupported sentences, driven by VeriLoop's blame-aware plan.

Instead of asking the lead to rewrite the whole report (which can introduce new unsupported statements in
sentences that were fine), each failing sentence is fixed in place:

* re-attribution: swap the citation marker (no model call);
* rewrite: a small model restates the sentence from the subagent finding that IS supported, citing its source;
* research: one targeted subagent checks the point, and the sentence is rewritten from its best finding;
  if nothing supports it, the sentence is left for the final policy (flag or remove).

Every edited sentence is verified again by the same calibrated cascade before the report is returned.
"""
from __future__ import annotations

import asyncio
import logging
import re

from veriloop.claims import MARKER
from veriloop.repair import RepairAction, apply_reattributions
from veriloop.types import Claim

from .config import Settings
from .llm import LLM, tool_uses
from .prompts import REPLACE_SENTENCE_TOOL, REWRITE_SYSTEM
from .sources import SourceRegistry, normalize_url
from .subagent import Emit, run_subagent

log = logging.getLogger(__name__)


def _paragraph(report: str, span: tuple[int, int]) -> str:
    a = report.rfind("\n\n", 0, span[0])
    b = report.find("\n\n", span[1])
    return report[a + 2 if a >= 0 else 0: b if b >= 0 else len(report)][:1500]


async def _rewrite(llm: LLM, settings: Settings, sentence: str, paragraph: str, finding: str, quote: str) -> str:
    prompt = (f"<paragraph>\n{paragraph}\n</paragraph>\n\n<sentence>\n{sentence}\n</sentence>\n\n"
              f"<supported_finding>\n{finding}\n</supported_finding>\n\n<source_quote>\n{quote}\n</source_quote>")
    resp = await llm.create(model=settings.repair_model, max_tokens=4000, effort="low", system=REWRITE_SYSTEM,
                            messages=[{"role": "user", "content": prompt}], tools=[REPLACE_SENTENCE_TOOL],
                            tool_choice={"type": "tool", "name": "replace_sentence"}, allow_over_budget=True)
    use = next((u for u in tool_uses(resp) if u.name == "replace_sentence"), None)
    return " ".join(((use.input or {}).get("sentence", "") if use else "").split())


async def surgical_repair(llm: LLM, settings: Settings, report: str, references: list[dict], claims: list[Claim],
                          actions: list[RepairAction], registry: SourceRegistry, emit: Emit
                          ) -> tuple[str, list[dict], list[dict]]:
    """Returns the repaired report, its references, and a log of what was done per sentence."""
    log_rows: list[dict] = []
    titles = {src.url: src.title for src in registry.all() if src.title}
    report, references, n_re = apply_reattributions(report, references, claims, actions, titles)
    for a in actions:
        if a.kind == "reattribute":
            log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": "re-attributed", "new_source": a.new_url})
    by_id = {c.id: c for c in claims}
    edits: dict[int, tuple[str, str]] = {}  # claim id -> (new sentence, source url)

    # Repairs share the account's rate limit with everything else: run a few at a time, and research at most
    # REPAIR_MAX_RESEARCH claims per round (the rest stay flagged) so one bad report cannot fan out 20 searches.
    sem = asyncio.Semaphore(max(1, settings.max_parallel_subagents))
    budget = {"research": max(0, getattr(settings, "repair_max_research", 6))}

    async def fix(a: RepairAction) -> None:
        if a.kind == "research":
            if budget["research"] <= 0:
                log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": "flagged (research limit reached)"})
                return
            budget["research"] -= 1
        async with sem:
            await _fix(a)

    async def _fix(a: RepairAction) -> None:
        c = by_id[a.claim_id]
        try:
            if a.kind == "rewrite" and a.finding:
                url = a.source or (a.finding_sources[0] if a.finding_sources else None)
                new = await _rewrite(llm, settings, c.text, _paragraph(report, c.span), a.finding, a.evidence or "")
                if new and url:
                    edits[a.claim_id] = (new, url)
                    log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": "rewritten from supported finding",
                                     "new_sentence": new, "source": url})
                return
            if a.kind == "research":
                task = {"objective": (f"Check this statement and find what reliable sources actually say: \"{c.text}\". "
                                      + (f"The source it cited says: \"{(a.evidence or '')[:400]}\". " if a.evidence else "")
                                      + "Report the correct fact with exact numbers, dates and names."),
                        "output_format": "One or two precise findings, each with the URLs that state it.",
                        "boundaries": "Only this point; nothing else in the report."}
                res = await run_subagent(llm, settings, task, f"repair-{a.claim_id}", 3, emit)
                registry.merge(res.sources)
                found = [f for f in res.findings if f.get("sources")]
                if not found:
                    why = f"research failed: {res.error}" if res.status == "failed" else "research found no support"
                    log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": why})
                    return
                f = found[0]
                src = registry.get(f["sources"][0])
                quote = " ".join((src.snippets if src else [])[:2])
                new = await _rewrite(llm, settings, c.text, _paragraph(report, c.span), f["claim"], quote)
                if new:
                    edits[a.claim_id] = (new, f["sources"][0])
                    log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": "corrected after re-research",
                                     "new_sentence": new, "source": f["sources"][0]})
        except Exception as e:  # one failed repair must not sink the others
            log.warning("repair of claim %d failed: %s", a.claim_id, e)
            log_rows.append({"claim_id": a.claim_id, "origin": a.origin, "action": f"repair failed: {e}"})

    await asyncio.gather(*(fix(a) for a in actions if a.kind in ("rewrite", "research")))
    if not edits:
        return report, references, log_rows

    # re-extract spans on the (possibly re-attributed) report, then patch sentences from the end backwards
    from veriloop.claims import extract_claims

    current = {c.text: c for c in extract_claims(report, references)}
    norm = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()  # noqa: E731
    existing = {norm(t) for t in current}
    for cid in list(edits):
        new_norm = norm(edits[cid][0])
        if new_norm in existing and new_norm != norm(by_id[cid].text):
            # the fix would duplicate another sentence: drop the bad sentence instead of repeating a good one
            log_rows.append({"claim_id": cid, "action": "rewrite would duplicate another sentence; left for policy"})
            del edits[cid]
        else:
            existing.add(new_norm)
    refs = [dict(r) for r in references]
    by_url = {normalize_url(r["url"]): int(r["n"]) for r in refs}
    for cid, (sentence, url) in sorted(edits.items(), key=lambda kv: -by_id[kv[0]].span[0]):
        c = current.get(by_id[cid].text)
        if c is None:
            continue
        key = normalize_url(url)
        if key not in by_url:
            n = max([int(r["n"]) for r in refs] or [0]) + 1
            src = registry.get(url)
            refs.append({"n": n, "title": (src.title if src and src.title else url), "url": url})
            by_url[key] = n
        s, e = c.span
        old = report[s:e]
        end_punct = "." if not sentence.endswith((".", "!", "?")) else ""
        body = sentence.rstrip(".!?")
        new_sent = f"{body} [{by_url[key]}]{sentence[len(body):] or end_punct}"
        if MARKER.search(old) is None and not old.strip():
            continue
        report = report[:s] + new_sent + report[e:]
    report = re.sub(r"\s*\n## Sources\n[\s\S]*$", "", report.rstrip())
    report += "\n\n## Sources\n\n" + "\n".join(f"{r['n']}. [{r.get('title') or r['url']}]({r['url']})" for r in refs)
    return report, refs, log_rows
