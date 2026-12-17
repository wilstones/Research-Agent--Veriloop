# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost behaviour that led to the long-page windows and the Haiku-only tiers.
"""Turn a cited report into verifiable claims, and apply the final policy to unsupported ones.

A claim is a sentence (or list item / table row) that carries citation markers like ``[3]`` or ``[2, 5]``.
Markdown structure is respected: headings are never claims but are kept as context, the trailing
"Sources" section is skipped, and abbreviations ("e.g.", "U.S.", "approx.") and decimals don't split sentences.
"""
from __future__ import annotations

import re

from .types import Claim, Verdict

MARKER = re.compile(r"\s?\[(\d+(?:\s*,\s*\d+)*)\](?!\()")
SOURCES_HEADING = re.compile(r"^#{1,6}\s*(sources|references|bibliography|citations)\s*$", re.I | re.M)
_ABBREV = {"e.g", "i.e", "etc", "vs", "approx", "est", "incl", "u.s", "u.k", "inc", "ltd", "corp", "co", "no", "fig",
           "dr", "mr", "mrs", "ms", "prof", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
           "nov", "dec", "st", "mt", "al", "jr", "sr", "op", "cf", "ed", "eds", "vol", "pp"}
_BOUNDARY = re.compile(r"[.!?](?:\s*\[[\d,\s]+\])?\s+(?=[A-Z0-9\"'(“])")


def strip_markers(text: str) -> str:
    return " ".join(MARKER.sub("", text).split())


def _sentences(block: str) -> list[tuple[int, int]]:
    """Character spans of sentences inside a paragraph; citation markers stay with their sentence."""
    spans, start = [], 0
    for m in _BOUNDARY.finditer(block):
        before = block[start: m.start()]
        word = re.search(r"([A-Za-z.]+)$", before)
        w = word.group(1).lower().rstrip(".") if word else ""
        if w in _ABBREV or re.fullmatch(r"[a-z]", w):  # abbreviation or an initial ("J. Smith")
            continue
        end = m.start() + len(m.group(0).rstrip())
        spans.append((start, end))
        start = m.end()
    if start < len(block):
        spans.append((start, len(block)))
    return [(a, b) for a, b in spans if block[a:b].strip()]


def body_of(report: str) -> str:
    m = SOURCES_HEADING.search(report)
    return report[: m.start()] if m else report


def extract_claims(report: str, references: list[dict], min_words: int = 4) -> list[Claim]:
    """Every cited sentence becomes a claim with the URLs of the references it cites."""
    by_n = {int(r["n"]): r["url"] for r in references if r.get("url")}
    body = body_of(report)
    claims: list[Claim] = []
    heading, prev_sentence = "", ""
    offset = 0
    for line in body.splitlines(keepends=True):
        stripped = line.strip()
        line_start = offset
        offset += len(line)
        if not stripped:
            continue
        if stripped.startswith("#"):
            heading = stripped.lstrip("#").strip()
            prev_sentence = ""
            continue
        if re.fullmatch(r"\|?\s*:?-{2,}.*", stripped):  # table separator
            continue
        content = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line)  # list bullets
        lead = len(line) - len(content)
        units = [(0, len(content))] if stripped.startswith("|") else _sentences(content)
        for a, b in units:
            while b > a and content[b - 1].isspace():
                b -= 1
            sent = content[a:b]
            nums: list[int] = []
            for m in MARKER.finditer(sent):
                nums += [int(x) for x in m.group(1).split(",")]
            text = strip_markers(sent).strip(" |")
            text = re.sub(r"\s*\|\s*", "; ", text) if stripped.startswith("|") else text
            text = re.sub(r"[*_`]+", "", text)
            urls = list(dict.fromkeys(by_n[n] for n in nums if n in by_n))
            if urls and len(text.split()) >= min_words:
                claims.append(Claim(id=len(claims), text=text, urls=urls,
                                    context=" / ".join(x for x in (heading, prev_sentence) if x),
                                    span=(line_start + lead + a, line_start + lead + b),
                                    markers=list(dict.fromkeys(nums))))
            if text:
                prev_sentence = text
    return claims


def apply_policy(report: str, verdicts: list[Verdict], claims: list[Claim], policy: str = "flag") -> str:
    """flag: append an [unverified] tag; remove: delete the sentence; keep: leave the text unchanged."""
    if policy == "keep":
        return report
    by_id = {c.id: c for c in claims}
    bad = sorted((by_id[v.claim_id] for v in verdicts if not v.supported and v.claim_id in by_id and
                  by_id[v.claim_id].parent is None), key=lambda c: c.span[0], reverse=True)
    out = report
    for c in bad:
        a, b = c.span
        sent = out[a:b]
        if policy == "remove":
            ls = out.rfind("\n", 0, a) + 1
            le = out.find("\n", b)
            le = len(out) if le == -1 else le
            rest = out[ls:a] + out[b:le]
            if not re.sub(r"^\s*(?:[-*+]|\d+[.)])?\s*", "", rest).strip():
                out = out[:ls] + out[le + 1:]  # the sentence was the whole line (or list item)
            else:
                out = out[:a] + out[b:].lstrip(" ")
        else:
            tag = " [unverified]"
            if tag.strip() not in sent:
                m = re.search(r"([.!?])?(\s*(?:\[[\d,\s]+\]\s*)*)$", sent)
                cut = m.start() if m else len(sent)
                out = out[:a] + sent[:cut] + tag + sent[cut:] + out[b:]
    return out
