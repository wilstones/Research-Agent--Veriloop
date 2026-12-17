# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
"""Write (or refresh) the authorship and AI-disclosure header at the top of every source file.

The course requires each file to name its authors and, when code was AI-generated, to say so and to state
which parts the students wrote or revised. Rather than editing 80 files by hand, the owners and the human
contribution of each area are kept in AREAS below; edit them and run

    python scripts/stamp_headers.py            # rewrite headers
    python scripts/stamp_headers.py --check    # list files without a header (exit code 1 if any)

The header is recognised by its first line, so running the script again replaces it instead of adding another.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = "VeriLoop authorship header"
TEAM = "Willie Matombo, Tino Abel Tembo, Thelma Munyuki"

# area (path prefix) -> (owners, what the humans contributed). The first matching prefix wins.
AREAS: list[tuple[str, str, str]] = [
    ("research_agent/static/", TEAM + " (joint)",
     "we specified the pages (research, check a report, history, monitor), tested them in the browser and asked for "
     "the progress messages that explain failures (no citations, unreadable pages)."),
    ("research_agent/", TEAM + " (joint)",
     "we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own "
     "API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty "
     "repairs under rate limits, and high cost; we chose the student-budget configuration."),
    ("veriloop/", TEAM + " (joint)",
     "we chose the cascade-plus-guarantee direction, asked that API verification be used only where needed with a "
     "measurable error bound, reviewed the thresholds and the guarantee, and reported the escalation and cost "
     "behaviour that led to the long-page windows and the Haiku-only tiers."),
    ("verifier/", TEAM + " (joint)",
     "we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved "
     "after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives."),
    ("training/", TEAM + " (joint)",
     "we asked for transfer learning (DeBERTa pipeline), for one-command retraining from Claude's verdicts "
     "(Improve now), and for training that runs on a free GPU; we checked that no test data is used in training."),
    ("evaluation/", TEAM + " (joint)",
     "we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the "
     "planted-error benchmark idea, and chose the test questions used in live runs."),
    ("tests/", TEAM + " (joint)",
     "we asked for a test for every bug we reported, and run the suite before each release."),
    ("notebooks/", TEAM + " (joint)",
     "we chose the analyses and figures, checked the numbers against the result files and revised the text."),
    ("paper/", TEAM + " (joint)",
     "we set the title, authors, APA references and structure, and reviewed and edited the text."),
    ("scripts/", TEAM + " (joint)",
     "we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them."),
    ("", TEAM + " (joint)",
     "we deployed the system with Docker on Windows and reported the port and configuration problems fixed here."),
]

STYLES = {  # extension or file name -> (line prefix, block start, block end)
    ".py": ("# ", None, None), ".sh": ("# ", None, None), "Dockerfile": ("# ", None, None),
    "Dockerfile.gpu": ("# ", None, None), ".yml": ("# ", None, None), ".yaml": ("# ", None, None),
    "Makefile": ("# ", None, None), ".bat": ("REM ", None, None),
    ".js": (" * ", "/*", " */"), ".css": (" * ", "/*", " */"), ".html": ("  ", "<!--", "-->"),
}
SKIP_DIRS = {"ext", "data", "node_modules", ".git", "__pycache__", "models", "results"}


def header_lines(rel: str) -> list[str]:
    owners, human = next((o, h) for prefix, o, h in AREAS if rel.startswith(prefix))
    return [MARK, f"Authors: {owners}",
            "AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.",
            f"Human contribution: {human}"]


def style_for(path: Path):
    return STYLES.get(path.name) or STYLES.get(path.suffix)


def render(path: Path, rel: str) -> str:
    prefix, start, end = style_for(path)
    body = [prefix + line for line in header_lines(rel)]
    return "\n".join(([start] if start else []) + body + ([end] if end else [])) + "\n"


def strip_old(text: str, path: Path) -> str:
    """Remove a previous header block written by this script (recognised by its first line)."""
    lines = text.split("\n")
    marks = [k for k, line in enumerate(lines[:6]) if MARK in line]
    if not marks:
        return text
    prefix, start, end = style_for(path)
    first = last = marks[0]
    fields = tuple(prefix + f for f in ("Authors:", "AI disclosure:", "Human contribution:"))
    while last + 1 < len(lines) and lines[last + 1].startswith(fields):
        last += 1
    if start and first > 0 and lines[first - 1].strip() == start.strip():
        first -= 1
    if end and last + 1 < len(lines) and lines[last + 1].strip() == end.strip():
        last += 1
    return "\n".join(lines[:first] + lines[last + 1:])


def stamp(path: Path) -> None:
    rel = path.relative_to(ROOT).as_posix()
    text = strip_old(path.read_text(encoding="utf-8"), path)
    lines = text.split("\n")
    keep = 0  # lines that must stay first: shebang, encoding cookie, <!doctype>
    while keep < len(lines) and (lines[keep].startswith("#!") or "coding:" in lines[keep][:40]
                                 or lines[keep].lower().startswith(("<!doctype", "@echo off", "# syntax="))):
        keep += 1
    new = "\n".join(lines[:keep]) + ("\n" if keep else "") + render(path, rel) + "\n".join(lines[keep:])
    path.write_text(new, encoding="utf-8")


def files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and style_for(p):
            out.append(p)
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    missing = [p for p in files() if MARK not in p.read_text(encoding="utf-8")[:600]]
    if a.check:
        for p in missing:
            print(p.relative_to(ROOT))
        sys.exit(1 if missing else 0)
    for p in files():
        stamp(p)
    print(f"stamped {len(files())} files")


if __name__ == "__main__":
    main()
