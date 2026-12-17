# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
import time
from types import SimpleNamespace as NS

from fastapi.testclient import TestClient

from research_agent.api import create_app
from research_agent.config import Settings
from veriloop.factory import VerifierSettings
from veriloop.fetch import StaticPages

from .fakes import FakeVerifierClient
from .test_engine_repair import A, B, PAGES, REFS, REPORT


def app(tmp_path, key=None):
    vs = VerifierSettings(local_verifier="lexical", policy_path=str(tmp_path / "p.json"), verdict_cache_path=":memory:",
                          audit_log_path=str(tmp_path / "a.jsonl"), trace_path=str(tmp_path / "trace.jsonl"),
                          page_cache_dir=str(tmp_path / "pc"), decompose="off")
    s = Settings(db_path=str(tmp_path / "api.db"), lead_thinking_budget=0, service_api_key=key, anthropic_api_key="x")
    return create_app(s, FakeVerifierClient(), vs, StaticPages(PAGES))


def wait(c, job_id, headers=None):
    for _ in range(100):
        j = c.get(f"/api/jobs/{job_id}", headers=headers or {}).json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_verify_endpoint_and_monitoring(tmp_path):
    with TestClient(app(tmp_path)) as c:
        cfg = c.get("/api/config").json()
        assert cfg["llm_tiers"][0]["name"] == "haiku" and cfg["auth_required"] is False
        r = c.post("/api/verify", json={"text": REPORT})  # references parsed from the sources list
        assert r.status_code == 202
        j = wait(c, r.json()["job_id"])
        assert j["status"] == "completed", j
        ver = j["result"]["verification"]
        assert ver["summary"]["claims"] == 3 and len(ver["claims"]) == 3
        assert "[unverified]" in j["result"]["report_flagged"]
        assert c.post("/api/verify", json={"text": "no references at all in this text, sorry"}).status_code == 422
        m = c.get("/api/monitor").json()
        assert m["totals"]["claims"] == 3
        assert "veriloop_claims_verified 3" in c.get("/metrics").text
        assert c.get("/").status_code == 200 and c.get("/static/app.js").status_code == 200
        assert (tmp_path / "trace.jsonl").exists()  # escalations logged for distillation


def test_auth_and_rate_limit(tmp_path):
    with TestClient(app(tmp_path, key="secret")) as c:
        assert c.post("/api/verify", json={"text": REPORT}).status_code == 401
        h = {"X-API-Key": "secret"}
        codes = [c.post("/api/verify", json={"text": REPORT}, headers=h).status_code for _ in range(12)]
        assert codes[0] == 202 and 429 in codes
