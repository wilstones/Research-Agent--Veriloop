# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
import json

from training.improve import collect, held_out, records


def _trace(claim, label, conf=0.9, grounded=True, tiers=("local", "haiku")):
    return {"claim": claim, "passages": ["p1 text here", "p2 text here"], "veto": False, "readable": True,
            "tiers": list(tiers), "outputs": {"local": {"probs": {}},
                                              tiers[-1]: {"label": label, "confidence": conf, "grounded": grounded,
                                                          "quote": "p1", "cost_usd": 0.001}}}


def test_collect_filters_and_dedupes(tmp_path):
    p = tmp_path / "t.jsonl"
    rows = [_trace("a b c d", "SUPPORTS"), _trace("a b c d", "REFUTES"),  # newest label wins
            _trace("low", "SUPPORTS", conf=0.5), _trace("ungrounded", "SUPPORTS", grounded=False),
            _trace("nei", "NOT ENOUGH INFO")]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n")
    items = collect(p)
    assert {i["claim"]: i["label"] for i in items} == {"a b c d": "REFUTES", "nei": "NOT ENOUGH INFO"}
    recs = records(items, [{"SUPPORTS": .2, "REFUTES": .7, "NOT ENOUGH INFO": .1}] * 2)
    assert recs[0]["tiers"] == ["local", "claude"] and recs[0]["outputs"]["claude"]["label"] == recs[0]["gold"]
    assert held_out("x") == held_out("x")  # stable split


def test_improve_endpoint_reports_labels(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from research_agent.api import create_app
    from veriloop.factory import VerifierSettings

    t = tmp_path / "t.jsonl"
    t.write_text(json.dumps(_trace("one two three", "SUPPORTS")) + "\n")
    monkeypatch.chdir(tmp_path)
    vs = VerifierSettings(trace_path=str(t), local_verifier="lexical", page_cache_dir=str(tmp_path / "pc"),
                          verdict_cache_path=str(tmp_path / "vc.db"), audit_log_path=str(tmp_path / "a.jsonl"))
    with TestClient(create_app(verifier_settings=vs)) as c:
        r = c.get("/api/improve").json()
        assert r["labels"] == 1 and r["needed"] == 150 and r["running"] is False


def test_citation_parsing_is_lenient_and_text_match_fallback():
    from research_agent.citation import apply_citations, citation_units, parse_pairs, text_match_pairs
    from research_agent.sources import Source

    pairs = parse_pairs({"citations": [{"sentence": "S2", "sources": ["[1]", 3]}, {"sentence": 9, "sources": [1]},
                                       {"s": 1, "source": "2"}]}, n_units=3, n_sources=3)
    assert pairs == {2: [1, 3], 1: [2]}
    report = "# T\n\nWebb launched on 25 December 2021 from Kourou. It cost about 10 billion dollars.\n"
    units = citation_units(report)
    src = [Source(url="https://a"), Source(url="https://b")]
    src[0].claims.append("JWST launched 25 December 2021 from Kourou, French Guiana")
    src[1].claims.append("The total cost was about 10 billion dollars")
    tm = text_match_pairs(units, src)
    assert tm == {1: [1], 2: [2]}
    out = apply_citations(report, units, tm)
    assert "Kourou [1]." in out and "dollars [2]." in out
