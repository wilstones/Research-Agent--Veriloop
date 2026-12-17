# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
"""Offline end-to-end tests: a scripted fake Claude client drives the full pipeline and the API."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace as NS

from research_agent.citation import _renumber
from research_agent.config import Settings
from research_agent.orchestrator import ResearchSystem
from research_agent.store import Store

URL_A = "https://example.gov/report-2026"
URL_B = "https://journal.example.org/paper"
FAKE_URL = "https://made-up.example.com/nope"


def usage(inp=1000):
    return NS(input_tokens=inp, output_tokens=200, cache_read_input_tokens=0,
              cache_creation_input_tokens=0, server_tool_use=NS(web_search_requests=1))


def resp(content, stop="tool_use", inp=1000):
    return NS(content=content, stop_reason=stop, usage=usage(inp))


def tu(id_, name, inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


class FakeMessages:
    def __init__(self):
        self.calls = []
        self.lead_calls = 0

    async def create(self, **kw):
        self.calls.append(kw)
        names = [t.get("name") for t in kw.get("tools", [])]
        if "run_subagents" in names:  # LeadResearcher
            self.lead_calls += 1
            if self.lead_calls == 1:
                return resp([
                    NS(type="thinking", thinking="plan", signature="sig"),
                    tu("l1", "save_plan", {"approach": "two angles", "subtasks": ["A", "B"]}),
                    tu("l2", "run_subagents", {"tasks": [
                        {"objective": "Find the 2026 figure", "output_format": "number + date"},
                        {"objective": "Find academic estimate", "output_format": "estimate"},
                        {"objective": "over budget task", "output_format": "x"},
                    ]}),
                ])
            assert any(b.get("type") == "tool_result" for m in kw["messages"] if m["role"] == "user"
                       for b in (m["content"] if isinstance(m["content"], list) else []))
            report = ("# Answer\n\nThe 2026 figure is 42 units. "
                      "An academic estimate puts it at 40 units.\n\nSources disagree slightly.")
            return resp([tu("l3", "complete_task", {"report": report})])
        if "submit_citations" in names:  # CitationAgent: answers with (sentence, sources) pairs
            user = kw["messages"][0]["content"]
            assert URL_A in user and FAKE_URL not in user  # unverified URL never offered for citation
            assert "S1: The 2026 figure is 42 units." in user
            return resp([tu("c1", "submit_citations", {"citations": [
                {"sentence": 1, "sources": [1]}, {"sentence": 2, "sources": [2, 99]}]})])
        # Subagent: one turn with a search result, then complete_task
        objective = kw["messages"][0]["content"]
        url = URL_A if "2026" in objective else URL_B
        return resp([
            NS(type="server_tool_use", id="s1", name="web_search", input={"query": "q"}),
            NS(type="web_search_tool_result", tool_use_id="s1", content=[
                NS(type="web_search_result", url=url, title="Title " + url, page_age="2026-01-01", encrypted_content="x"),
            ]),
            NS(type="text", text="found it", citations=[NS(type="web_search_result_location", url=url, title="T", cited_text="42 units in 2026")]),
            tu("sa", "complete_task", {"summary": "ok", "findings": [
                {"claim": "Value is 42" if url == URL_A else "Estimate is 40", "sources": [url, FAKE_URL], "confidence": "high"},
            ]}),
        ])


def settings(tmp_path):
    return Settings(db_path=str(tmp_path / "t.db"), lead_thinking_budget=0, request_max_retries=0)


def _vs(tmp_path):
    from veriloop.factory import VerifierSettings

    return VerifierSettings(local_verifier="lexical", policy_path=str(tmp_path / "none.json"), verdict_cache_path=":memory:",
                            audit_log_path=str(tmp_path / "audit.jsonl"), trace_path=None, page_cache_dir=str(tmp_path / "pc"))


def test_full_pipeline(tmp_path):
    fake = FakeMessages()
    client = NS(messages=fake)

    async def go():
        system = ResearchSystem(settings(tmp_path), Store(str(tmp_path / "t.db")), client)
        job = await system.submit("How big is X in 2026?", "low", "multi")
        return job, await system.run(job), system

    job_id, result, system = asyncio.run(go())

    # low effort => max 2 subagents per round, third task dropped
    assert len(result["subagents"]) == 2
    assert result["rounds"] == 1
    for s in result["subagents"]:
        assert s["status"] == "completed"
        f = s["findings"][0]
        assert f["unverified_sources"] == [FAKE_URL] and FAKE_URL not in f["sources"]

    rep = result["report"]
    assert "42 units [1]." in rep and "40 units [2]." in rep  # out-of-range [99] dropped
    assert "## Sources" in rep and FAKE_URL not in rep
    assert len(result["references"]) == 2
    assert result["usage"]

    job = asyncio.run(system.store.get_job(job_id))
    assert job["status"] == "completed"
    types = [e["type"] for e in asyncio.run(system.store.events_since(job_id))]
    for t in ["job_started", "plan_saved", "round_started", "subagent_started", "subagent_completed",
              "lead_completed", "citations_completed", "job_completed"]:
        assert t in types, t
    plan = asyncio.run(system.store.mem_get(job_id, "plan"))
    assert plan["approach"] == "two angles"


def test_citation_agent_cannot_alter_text(tmp_path):
    class Junk(FakeMessages):
        async def create(self, **kw):
            if "submit_citations" in [t.get("name") for t in kw.get("tools", [])]:
                return resp([tu("c", "submit_citations", {"citations": [{"sentence": 99, "sources": [1]},
                                                                         {"sentence": 1, "sources": [42]}]})])
            return await super().create(**kw)

    async def go():
        system = ResearchSystem(settings(tmp_path), Store(str(tmp_path / "t.db")), NS(messages=Junk()))
        return await system.run(await system.submit("q?", "low", "multi"))

    result = asyncio.run(go())
    import re
    plain = re.sub(r" \[[\d, ]+\]", "", result["report"])
    assert plain.startswith("# Answer\n\nThe 2026 figure is 42 units. ")  # unusable answer: words never change
    assert "## Sources" in result["report"]


def test_renumber():
    text, order, n = _renumber("a [3]. b [1, 3]. c [7].", 5)
    assert text == "a [1]. b [1, 2]. c." and order == [3, 1] and n == 2


def test_api(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from research_agent.api import create_app

    s = Settings(db_path=str(tmp_path / "api.db"), lead_thinking_budget=0, service_api_key="secret", default_mode="multi")
    app = create_app(s, NS(messages=FakeMessages()), _vs(tmp_path))
    with TestClient(app) as c:
        assert c.post("/research", json={"query": "hello?"}).status_code == 401
        r = c.post("/research", json={"query": "How big is X in 2026?", "effort": "low"}, headers={"X-API-Key": "secret"})
        assert r.status_code == 202
        job_id = r.json()["job_id"]
        for _ in range(50):
            job = c.get(f"/research/{job_id}", headers={"X-API-Key": "secret"}).json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert job["status"] == "completed", job
        body = c.get(f"/research/{job_id}/events?key=secret").text
        assert "event: job_completed" in body and "event: end" in body
        assert c.get("/").status_code == 200
