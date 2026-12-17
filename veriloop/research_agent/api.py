# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""HTTP service: research and verification jobs, live progress (SSE), monitoring, and the web UI.

    uvicorn research_agent.api:app --port 8000

Endpoints (JSON):
    POST /api/research            {query, effort?, mode?}                      -> {job_id}
    POST /api/verify              {text, references?, sources?, tiers?}        -> {job_id}
    GET  /api/jobs                recent jobs
    GET  /api/jobs/{id}           status and full result
    GET  /api/jobs/{id}/events    server-sent events (live progress)
    GET  /api/config              modes, tiers, calibrated policy, auth requirement
    GET  /api/monitor             guarantee, audit drift check, totals over recent jobs
    GET  /api/improve             trained-model learning status;  POST /api/improve starts a run
    GET  /metrics                 Prometheus text format
    GET  /healthz /readyz         liveness / readiness
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import sys
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from veriloop.cascade import AuditMonitor, Policy
from veriloop.factory import VerifierSettings, active_local_path, build_local, parse_tiers

from .config import EFFORT_PROFILES, Settings
from .orchestrator import MODES, ResearchSystem
from .store import Store

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=8000)
    effort: Literal["low", "medium", "high"] | None = None
    mode: Literal["single", "multi", "veriloop_local", "veriloop_llm", "veriloop"] | None = None


class Reference(BaseModel):
    n: int
    url: str = Field(min_length=4, max_length=2000)
    title: str | None = None


class VerifyRequest(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    references: list[Reference] | None = None
    sources: dict[str, str] | None = Field(default=None, description="optional source texts by URL (private documents)")
    tiers: Literal["cascade", "local", "llm"] = "cascade"


class RateLimiter:
    """Token bucket per client: `rate` job submissions per minute, bursts up to `burst`."""

    def __init__(self, rate_per_min: float = 20, burst: int = 10):
        self.rate, self.burst = rate_per_min / 60.0, burst
        self.buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (float(burst), time.time()))

    def allow(self, key: str) -> bool:
        tokens, last = self.buckets[key]
        now = time.time()
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        return True


def create_app(settings: Settings | None = None, client: Any | None = None,
               verifier_settings: VerifierSettings | None = None, fetcher: Any | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    vs = verifier_settings or VerifierSettings.from_env()
    state: dict[str, Any] = {}
    limiter = RateLimiter()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(settings.db_path)
        await store.mark_interrupted()
        state["store"] = store
        state["system"] = ResearchSystem(settings, store, client, vs, fetcher)
        state["sem"] = asyncio.Semaphore(settings.max_concurrent_jobs)
        state["tasks"] = set()
        state["local"] = await asyncio.to_thread(build_local, vs)  # load the model once, at startup
        yield
        for t in state["tasks"]:
            t.cancel()

    app = FastAPI(title="VeriLoop", version="2.0.0", lifespan=lifespan,
                  description="Multi-agent research with calibrated claim verification and repair")

    def auth(request: Request, x_api_key: str | None = Header(default=None), key: str | None = Query(default=None)) -> str:
        # `key` query param exists because browser EventSource can't set headers.
        given = x_api_key or key
        if settings.service_api_key and not (given and secrets.compare_digest(given, settings.service_api_key)):
            raise HTTPException(401, "invalid or missing X-API-Key")
        return given or (request.client.host if request.client else "anon")

    def limited(who: str = Depends(auth)) -> str:
        if not limiter.allow(who):
            raise HTTPException(429, "too many jobs submitted; try again in a minute")
        return who

    async def _run(job_id: str) -> None:
        async with state["sem"]:
            try:
                await state["system"].run(job_id)
            except Exception:  # already persisted as failed
                pass

    def _start(job_id: str) -> None:
        task = asyncio.create_task(_run(job_id))
        state["tasks"].add(task)
        task.add_done_callback(state["tasks"].discard)

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict:
        return {"ok": True}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> dict:
        local = state.get("local")
        return {"ok": True, "local_verifier": getattr(local, "version", None),
                "anthropic_key": bool(settings.anthropic_api_key) or client is not None}

    @app.get("/", include_in_schema=False)
    async def ui() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/config")
    async def config() -> dict:
        pol = Policy.load(vs.policy_path)
        local = state.get("local")
        return {
            "auth_required": bool(settings.service_api_key), "modes": list(MODES), "default_mode": settings.default_mode,
            "efforts": list(EFFORT_PROFILES), "default_effort": settings.default_effort,
            "local_verifier": getattr(local, "version", None),
            "llm_tiers": [{"name": n, "model": m, "thinking": t} for n, m, t in parse_tiers(vs.llm_tiers)],
            "policy": {k: v for k, v in pol.to_dict().items() if k != "stats"},
            "policy_stats": (pol.stats or {}).get("calibration"), "audit_rate": vs.audit_rate,
            "api_key_configured": bool(settings.anthropic_api_key) or client is not None,
            "demo": os.getenv("VERILOOP_DEMO") == "1",
        }

    @app.post("/api/research", status_code=202)
    async def create_research(req: ResearchRequest, _: str = Depends(limited)) -> dict:
        try:
            job_id = await state["system"].submit(req.query.strip(), req.effort, req.mode)
        except ValueError as e:
            raise HTTPException(422, str(e))
        _start(job_id)
        return {"job_id": job_id, "status": "queued"}

    @app.post("/api/verify", status_code=202)
    async def create_verify(req: VerifyRequest, _: str = Depends(limited)) -> dict:
        try:
            refs = [r.model_dump() for r in req.references] if req.references else None
            job_id = await state["system"].submit_verify(req.text, refs, req.sources, req.tiers)
        except ValueError as e:
            raise HTTPException(422, str(e))
        _start(job_id)
        return {"job_id": job_id, "status": "queued"}

    @app.get("/api/jobs", dependencies=[Depends(auth)])
    async def list_jobs(limit: int = 50) -> list[dict]:
        return await state["store"].list_jobs(min(limit, 200))

    @app.get("/api/jobs/{job_id}", dependencies=[Depends(auth)])
    async def get_job(job_id: str) -> dict:
        job = await state["store"].get_job(job_id)
        if not job:
            raise HTTPException(404, "job not found")
        if job.get("options", {}).get("kind") == "verify":
            job["options"] = {k: v for k, v in job["options"].items() if k != "sources"}
        return job

    @app.get("/api/jobs/{job_id}/events", dependencies=[Depends(auth)])
    async def events(job_id: str, request: Request, after: int = 0) -> StreamingResponse:
        store: Store = state["store"]
        if not await store.get_job(job_id):
            raise HTTPException(404, "job not found")

        async def gen():
            seq = after
            while not await request.is_disconnected():
                evs = await store.events_since(job_id, seq)
                for e in evs:
                    seq = e["seq"]
                    yield f"id: {seq}\nevent: {e['type']}\ndata: {json.dumps(e, default=str)}\n\n"
                if not evs:
                    job = await store.get_job(job_id)
                    if job["status"] in ("completed", "failed"):
                        yield f"event: end\ndata: {json.dumps({'status': job['status']})}\n\n"
                        return
                    yield ": keepalive\n\n"
                    await asyncio.sleep(0.8)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    async def _totals(limit: int = 300) -> dict:
        jobs = await state["store"].recent_results(limit)
        t = {"jobs": len(jobs), "claims": 0, "supported": 0, "decided_by": defaultdict(int), "verification_cost_usd": 0.0,
             "agent_cost_usd": 0.0, "repairs": 0, "by_origin": defaultdict(int)}
        for r in jobs:
            v = (r.get("verification") or {}).get("summary") or {}
            t["claims"] += v.get("claims", 0)
            t["supported"] += v.get("supported", 0)
            for k, n in (v.get("decided_by") or {}).items():
                t["decided_by"][k] += n
            c = r.get("cost_usd") or {}
            t["verification_cost_usd"] += c.get("verification", 0.0)
            t["agent_cost_usd"] += c.get("agents", 0.0)
            t["repairs"] += len(r.get("repairs") or [])
            for p in r.get("repair_plans") or []:
                for a in p.get("actions", []):
                    t["by_origin"][a.get("origin")] += 1
        n = max(1, t["claims"])
        llm = sum(v for k, v in t["decided_by"].items() if k not in ("local", "rules"))
        t["llm_decided_share"] = round(llm / n, 4)
        t["decided_by"], t["by_origin"] = dict(t["decided_by"]), dict(t["by_origin"])
        t["verification_cost_usd"] = round(t["verification_cost_usd"], 4)
        t["agent_cost_usd"] = round(t["agent_cost_usd"], 4)
        return t

    @app.get("/api/monitor", dependencies=[Depends(auth)])
    async def monitor() -> dict:
        pol = Policy.load(vs.policy_path)
        expected = (pol.stats or {}).get("calibration", {}).get("local_support_error_rate") if pol.certified else None
        return {"policy": {k: v for k, v in pol.to_dict().items() if k != "stats"},
                "calibration": (pol.stats or {}).get("calibration"),
                "miss_rate_upper_95": (pol.stats or {}).get("miss_rate_upper_95"),
                "audit": AuditMonitor(vs.audit_log_path, expected).status(), "totals": await _totals()}

    improve: dict[str, Any] = {"proc": None}

    def _improve_work() -> Path:
        return Path("/data/improve") if Path("/data").is_dir() and os.access("/data", os.W_OK) else Path("data/improve")

    def _improve_running() -> bool:
        proc = improve["proc"]
        return proc is not None and proc.returncode is None

    @app.get("/api/improve", dependencies=[Depends(auth)])
    async def improve_status() -> dict:
        from training.improve import collect

        sp = _improve_work() / "status.json"
        try:
            st = json.loads(sp.read_text()) if sp.exists() else {"state": "idle"}
        except ValueError:
            st = {"state": "idle"}
        running = _improve_running()
        if not running and st.get("state") not in ("idle", "waiting", "done", "failed"):
            st = {**st, "state": "failed", "step": "stopped before finishing; see improve.log in the data folder"}
        labels = await asyncio.to_thread(lambda: len(collect(vs.trace_path or "", 0.7)))
        return {"running": running, "status": st, "labels": labels, "needed": 150,
                "active_model": active_local_path(vs) or "models/pilot", "available": vs.trace_path is not None}

    @app.post("/api/improve", status_code=202, dependencies=[Depends(auth)])
    async def improve_start() -> dict:
        if os.getenv("VERILOOP_DEMO") == "1":
            raise HTTPException(403, "not available in the offline demo")
        if _improve_running():
            raise HTTPException(409, "an improvement run is already in progress")
        work = _improve_work()
        work.mkdir(parents=True, exist_ok=True)
        log_fh = open(work / "improve.log", "w")
        proc = await asyncio.create_subprocess_exec(sys.executable, "-m", "training.improve", "--work", str(work),
                                                    stdout=log_fh, stderr=asyncio.subprocess.STDOUT)
        improve["proc"] = proc

        async def _reap() -> None:
            await proc.wait()
            log_fh.close()

        asyncio.create_task(_reap())
        return {"started": True}

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> PlainTextResponse:
        counts = await state["store"].status_counts()
        t = await _totals(1000)
        lines = ["# TYPE veriloop_jobs gauge"]
        lines += [f'veriloop_jobs{{status="{k}"}} {v}' for k, v in counts.items()]
        lines += ["# TYPE veriloop_claims_verified counter", f"veriloop_claims_verified {t['claims']}",
                  "# TYPE veriloop_claims_supported counter", f"veriloop_claims_supported {t['supported']}"]
        lines += [f'veriloop_claims_decided{{tier="{k}"}} {v}' for k, v in t["decided_by"].items()]
        lines += [f"veriloop_verification_cost_usd {t['verification_cost_usd']}",
                  f"veriloop_agent_cost_usd {t['agent_cost_usd']}"]
        return PlainTextResponse("\n".join(lines) + "\n")

    # ---- v1 compatibility routes
    @app.post("/research", status_code=202, include_in_schema=False)
    async def create_v1(req: ResearchRequest, who: str = Depends(limited)) -> dict:
        return await create_research(req, who)

    @app.get("/research/{job_id}", include_in_schema=False, dependencies=[Depends(auth)])
    async def get_v1(job_id: str) -> dict:
        return await get_job(job_id)

    @app.get("/research/{job_id}/events", include_in_schema=False, dependencies=[Depends(auth)])
    async def events_v1(job_id: str, request: Request, after: int = 0) -> StreamingResponse:
        return await events(job_id, request, after)

    return app


def _lazy_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


app = _lazy_app()  # uvicorn research_agent.api:app
