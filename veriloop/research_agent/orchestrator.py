# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""The 'System': runs a research or verification job end to end and persists everything.

Research modes (all produce a cited report so they can be compared on the same metrics):

| mode            | pipeline                                                                   |
|-----------------|----------------------------------------------------------------------------|
| single          | A: one agent searches and writes; citation agent                           |
| multi           | B: lead + parallel subagents; citation agent                               |
| veriloop_local  | C: B + verify with the trained local verifier only + repair               |
| veriloop_llm    | D: B + verify every claim with the strongest Claude tier + repair (API-only baseline) |
| veriloop        | E: B + calibrated cascade (rules -> local -> Claude tiers) + blame-aware repair (proposed) |

Verification jobs check any report the user supplies (from any AI system or person) without doing research.
"""
from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from veriloop.cascade import NEVER, Policy
from veriloop.claims import apply_policy
from veriloop.claude import Claude
from veriloop.factory import VerifierSettings, build_engine, parse_tiers
from veriloop.fetch import PageFetcher, StaticPages
from veriloop.repair import plan_repairs, repair_brief
from veriloop.types import Page

from .citation import add_citations, citation_units
from .config import EFFORT_PROFILES, Settings
from .lead import LeadResearcher
from .llm import LLM
from .memory import Memory
from .repairer import surgical_repair
from .single import run_single
from .store import Store

log = logging.getLogger(__name__)
MODES = ("single", "multi", "veriloop_local", "veriloop_llm", "veriloop")
LINK = re.compile(r"^\s*(\d+)[.)]\s*\[([^\]]*)\]\((\S+?)\)", re.M)


def parse_references(text: str) -> list[dict]:
    """References from a markdown sources list: '1. [Title](https://...)'."""
    return [{"n": int(m.group(1)), "title": m.group(2), "url": m.group(3)} for m in LINK.finditer(text)]


class MixedFetcher:
    """User-provided source texts first, live fetching for the rest."""

    def __init__(self, provided: dict[str, str], live: PageFetcher):
        self.static, self.live, self.provided = StaticPages(provided), live, provided

    async def get_many(self, urls: list[str]) -> dict[str, Page]:
        mine = [u for u in urls if u in self.provided]
        rest = [u for u in urls if u not in self.provided]
        out = await self.static.get_many(mine) if mine else {}
        if rest:
            out.update(await self.live.get_many(rest))
        return out


class ResearchSystem:
    def __init__(self, settings: Settings, store: Store, client: Any | None = None,
                 verifier_settings: VerifierSettings | None = None, fetcher: Any | None = None):
        self.settings = settings
        self.store = store
        self.client = client  # injectable for tests and the offline demo; None = real Anthropic client
        self.vs = verifier_settings or VerifierSettings.from_env()
        self.fetcher = fetcher

    # ------------------------------------------------------------------ jobs
    async def submit(self, query: str, effort: str | None = None, mode: str | None = None) -> str:
        effort = effort or self.settings.default_effort
        mode = mode or self.settings.default_mode
        if effort not in EFFORT_PROFILES:
            raise ValueError(f"effort must be one of {sorted(EFFORT_PROFILES)}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        job_id = uuid.uuid4().hex[:16]
        await self.store.create_job(job_id, query, {"kind": "research", "effort": effort, "mode": mode})
        return job_id

    async def submit_verify(self, text: str, references: list[dict] | None = None, sources: dict[str, str] | None = None,
                            tiers: str = "cascade") -> str:
        refs = references or parse_references(text)
        if not refs:
            raise ValueError("no references: add a numbered sources list ('1. [Title](https://...)') or pass references")
        job_id = uuid.uuid4().hex[:16]
        title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.strip()), "Verification")[:200]
        await self.store.create_job(job_id, title, {"kind": "verify", "text": text, "references": refs,
                                                    "sources": sources or {}, "tiers": tiers})
        return job_id

    async def run(self, job_id: str) -> dict:
        job = await self.store.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["options"].get("kind") == "verify":
            return await self._run_verify(job)
        return await self._run_research(job)

    # ------------------------------------------------------------------ helpers
    def _claude(self) -> Claude:
        if self.client is not None:
            return Claude(client=self.client, max_retries=self.settings.request_max_retries)
        if not self.settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env (see INSTALL.md) and restart.")
        return Claude(api_key=self.settings.anthropic_api_key, max_retries=self.settings.request_max_retries)

    def _engine(self, mode: str, claude: Claude, fetcher=None):
        vs = self.vs
        fetcher = fetcher or self.fetcher
        if mode == "veriloop_local":
            return build_engine(vs, None, fetcher=fetcher, use_llm=False)
        if mode == "veriloop_llm":  # API-only baseline: every claim goes to the strongest tier
            from dataclasses import replace

            last = parse_tiers(vs.llm_tiers)[-1]
            vs2 = replace(vs, local_verifier="none", llm_tiers=f"{last[0]}={last[1]}" + (f":{last[2]}" if last[2] else ""),
                          audit_rate=0.0)
            return build_engine(vs2, claude, fetcher=fetcher, policy=Policy(local_support=NEVER, local_refute=NEVER))
        return build_engine(vs, claude, fetcher=fetcher)

    # ------------------------------------------------------------------ verification-only jobs
    async def _run_verify(self, job: dict) -> dict:
        job_id, opts = job["id"], job["options"]

        async def emit(type_: str, data: dict) -> None:
            await self.store.add_event(job_id, type_, data)

        started = time.time()
        await self.store.set_status(job_id, "running")
        try:
            claude = self._claude() if opts.get("tiers", "cascade") != "local" else None
            live = self.fetcher or PageFetcher(self.vs.page_cache_dir, timeout_s=self.vs.fetch_timeout_s)
            fetcher = MixedFetcher(opts.get("sources") or {}, live) if opts.get("sources") else live
            mode = {"local": "veriloop_local", "llm": "veriloop_llm"}.get(opts.get("tiers", "cascade"), "veriloop")
            engine = self._engine(mode, claude, fetcher)
            await emit("job_started", {"kind": "verify", "references": len(opts["references"])})
            res = await engine.verify(opts["text"], opts["references"], None, emit)
            result = {"kind": "verify", "query": job["query"], "report": opts["text"], "verified_report": opts["text"],
                      "report_flagged": apply_policy(opts["text"], res.verdicts, res.claims, "flag"),
                      "references": opts["references"], "verification": res.to_dict(),
                      "cost_usd": {"verification": round(claude.total_cost if claude else 0.0, 6)},
                      "duration_s": round(time.time() - started, 1)}
            await self.store.set_status(job_id, "completed", result=result)
            await emit("job_completed", {"duration_s": result["duration_s"]})
            return result
        except Exception as e:
            log.exception("verify job %s failed", job_id)
            await self.store.set_status(job_id, "failed", error=f"{type(e).__name__}: {e}")
            await emit("job_failed", {"error": str(e)})
            raise

    # ------------------------------------------------------------------ research jobs
    async def _run_research(self, job: dict) -> dict:
        job_id = job["id"]
        query = job["query"]
        effort = job["options"].get("effort", self.settings.default_effort)
        mode = job["options"].get("mode", self.settings.default_mode)
        profile = EFFORT_PROFILES[effort]

        async def emit(type_: str, data: dict) -> None:
            await self.store.add_event(job_id, type_, data)

        llm = LLM(self.settings, self.client)
        started = time.time()
        await self.store.set_status(job_id, "running")
        await emit("job_started", {"query": query, "effort": effort, "mode": mode})
        try:
            if mode == "single":
                outcome = await run_single(llm, self.settings, query, profile.subagent_max_searches * 2, emit)
            else:
                lead = LeadResearcher(llm, self.settings, Memory(self.store, job_id), effort, profile, emit)
                outcome = await lead.run(query)

            await emit("citations_started", {"sources": len(outcome.sources)})
            cited = await add_citations(llm, self.settings, outcome.report, outcome.sources)
            await emit("citations_completed", {"inserted": cited.citations_inserted, "fallback": cited.fallback,
                                               "method": cited.method, "sentences": len(citation_units(outcome.report))})

            result: dict[str, Any] = {
                "kind": "research", "query": query, "effort": effort, "mode": mode,
                "report": cited.report, "report_uncited": outcome.report, "references": cited.references,
                "rounds": outcome.rounds, "forced_finish": outcome.forced,
                "subagents": [s.to_dict() for s in outcome.subagents], "sources_seen": len(outcome.sources),
            }
            claude = None
            if mode.startswith("veriloop"):
                claude = self._claude() if mode != "veriloop_local" else None
                result.update(await self._verify_and_repair(llm, claude, mode, outcome, cited, emit))
            result["usage"] = llm.usage_report()
            result["cost_usd"] = {"agents": round(llm.cost_usd, 6),
                                  "verification": round(claude.total_cost if claude else 0.0, 6)}
            result["cost_usd"]["total"] = round(sum(result["cost_usd"].values()), 6)
            result["duration_s"] = round(time.time() - started, 1)
            await self.store.set_status(job_id, "completed", result=result)
            await emit("job_completed", {"duration_s": result["duration_s"], "cost_usd": result["cost_usd"]})
            return result
        except Exception as e:  # persist failure so clients see it
            log.exception("job %s failed", job_id)
            await self.store.set_status(job_id, "failed", error=f"{type(e).__name__}: {e}")
            await emit("job_failed", {"error": str(e)})
            raise

    async def _verify_and_repair(self, llm: LLM, claude: Claude | None, mode: str, outcome, cited, emit) -> dict:
        engine = self._engine(mode, claude)
        snippets = {s.url: list(s.snippets) for s in outcome.sources.all() if s.snippets}
        findings = [{"claim": f["claim"], "sources": f.get("sources") or []}
                    for s in outcome.subagents for f in (s.findings or [])]
        report, refs = cited.report, cited.references
        res = await engine.verify(report, refs, snippets, emit)
        first = res.summary()
        repairs: list[dict] = []
        plans: list[dict] = []
        for rnd in range(self.settings.repair_rounds):
            if all(v.supported for v in res.verdicts):
                break
            engine.cascade.reset_budget()
            actions = await plan_repairs(engine, res.verdicts, res.claims, findings,
                                         [s.url for s in outcome.sources.all()], snippets)
            for a in actions:
                for v in res.verdicts:
                    if v.claim_id == a.claim_id:
                        v.origin, v.repair = a.origin, a.kind
            plans.append({"round": rnd + 1, "actions": [a.to_dict() for a in actions], "brief": repair_brief(actions)})
            await emit("repair_planned", {"round": rnd + 1, "by_origin": _count(a.origin for a in actions),
                                          "by_action": _count(a.kind for a in actions)})
            report, refs, done = await surgical_repair(llm, self.settings, report, refs, res.claims, actions,
                                                       outcome.sources, emit)
            repairs += done
            snippets = {s.url: list(s.snippets) for s in outcome.sources.all() if s.snippets}
            await emit("repair_completed", {"round": rnd + 1, "edits": len(done)})
            engine.cascade.reset_budget()
            res = await engine.verify(report, refs, snippets, emit)
        # carry the repair history onto the final verdicts, so readers see which sentences were fixed and why
        fixed: dict[str, tuple[str, str]] = {}
        orig_text: dict[int, str] = {}
        for plan in plans:
            for act in plan["actions"]:
                orig_text[act["claim_id"]] = act["claim"]
        for row in repairs:
            origin, action = row.get("origin"), row.get("action", "")
            if row.get("new_sentence"):
                fixed[" ".join(row["new_sentence"].split())] = (origin, action)
            elif action == "re-attributed" and row.get("claim_id") in orig_text:
                fixed[" ".join(orig_text[row["claim_id"]].split())] = (origin, action)
        for v in res.verdicts:
            hit = fixed.get(" ".join(v.claim.split()))
            if hit:
                v.origin, v.repair = hit
        final = apply_policy(report, res.verdicts, res.claims, self.settings.unsupported_policy)
        return {"report": final, "verified_report": report, "report_before_verification": cited.report, "references": refs,
                "verification": res.to_dict(), "verification_before_repair": first, "repair_plans": plans,
                "repairs": repairs}


def _count(items) -> dict:
    out: dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out
