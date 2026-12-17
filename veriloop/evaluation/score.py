# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we defined the evaluation questions (does it catch errors, does the guarantee hold, what does it cost) and the planted-error benchmark idea, and chose the test questions used in live runs.
"""Score research runs with an independent judge (a different, stronger model than any verifier tier).

    python -m evaluation.score --runs results/eval/runs.jsonl --judge claude-opus-5-5 --out results/eval/scores.jsonl

Per report:
* faithfulness      share of cited sentences the judge finds supported by their cited source (strict);
* trusted_error     share of sentences shown WITHOUT an [unverified] flag that the judge finds unsupported
                    (what a reader would wrongly trust: the number VeriLoop is meant to drive down);
* flagged           share of sentences carrying an [unverified] flag;
* sentences         number of cited sentences kept (guards against "improving" by deleting content);
* completeness      1-5 rubric: does the report answer the question (judge, without seeing other runs);
* cost and tokens   from the run.
The judge reads the cited pages through the Citations API and must quote its evidence (grounded verdicts).
Validate the judge against human labels (evaluation/labeling.py) before trusting its numbers.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from veriloop.cascade import Cascade, Policy
from veriloop.claims import extract_claims
from veriloop.claude import Claude
from veriloop.engine import VeriLoop
from veriloop.factory import VerifierSettings
from veriloop.fetch import PageFetcher
from veriloop.llm_tier import DocBuilder, LLMTier
from veriloop.retrieval import Retriever

RUBRIC = """Rate how completely and directly the report answers the question, from 1 (does not answer) to 5 \
(answers every part with specifics). Judge coverage only, not accuracy. Reply with just the number."""


async def score_run(row: dict, judge_model: str, claude: Claude, vs: VerifierSettings) -> dict:
    res = row.get("result") or {}
    report = res.get("report") or ""
    refs = res.get("references") or []
    flagged_spans = [m.start() for m in re.finditer(r"\[unverified\]", report)]
    claims = extract_claims(report, refs)
    judge = LLMTier(name="judge", model=judge_model, claude=claude, builder=DocBuilder(max_doc_chars=vs.max_doc_chars))
    cascade = Cascade(None, [judge], Policy(), max_llm_calls=10**6, max_cost_usd=10**6)
    engine = VeriLoop(cascade, PageFetcher(vs.page_cache_dir, timeout_s=vs.fetch_timeout_s), Retriever(), top_k=vs.top_k)
    ver = await engine.verify_claims(claims) if claims else None
    flagged = [c for c in claims if any(c.span[0] <= f <= c.span[1] + 15 for f in flagged_spans) or "[unverified]" in report[c.span[0]: c.span[1] + 15]]
    fl_ids = {c.id for c in flagged}
    vs_ = ver.verdicts if ver else []
    n = len(vs_)
    unflagged = [v for v in vs_ if v.claim_id not in fl_ids]
    comp = None
    try:
        r = await claude.create(model=judge_model, max_tokens=5, system=RUBRIC,
                                messages=[{"role": "user", "content": f"Question: {row['query']}\n\nReport:\n{report[:30000]}"}])
        comp = int(re.findall(r"[1-5]", "".join(getattr(b, "text", "") for b in r.content))[0])
    except Exception:
        pass
    cost = res.get("cost_usd") or {}
    return {"query_id": row["query_id"], "config": row["config"], "repeat": row["repeat"], "sentences": n,
            "faithfulness": sum(v.supported for v in vs_) / n if n else None,
            "trusted_error": sum(not v.supported for v in unflagged) / len(unflagged) if unflagged else None,
            "flagged": len(fl_ids) / n if n else 0.0, "completeness": comp,
            "cost_total": cost.get("total"), "cost_verification": cost.get("verification"),
            "duration_s": res.get("duration_s"), "judge_cost": round(sum(v.cost_usd for v in vs_), 6),
            "error": row.get("error")}


async def main_async(a) -> None:
    vs = VerifierSettings.from_env()
    claude = Claude(max_concurrency=a.concurrency)
    rows = [json.loads(l) for l in Path(a.runs).read_text().splitlines() if l.strip()]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["query_id"], r["config"], r["repeat"]) for r in map(json.loads, out.read_text().splitlines())}
    for row in rows:
        if (row["query_id"], row["config"], row["repeat"]) in done or row.get("error"):
            continue
        s = await score_run(row, a.judge, claude, vs)
        with open(out, "a") as fh:
            fh.write(json.dumps(s) + "\n")
        print(json.dumps(s), file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="results/eval/runs.jsonl")
    p.add_argument("--judge", default="claude-opus-5-5")
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--out", default="results/eval/scores.jsonl")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
