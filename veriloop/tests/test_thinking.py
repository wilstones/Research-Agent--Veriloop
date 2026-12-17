# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we asked for a test for every bug we reported, and run the suite before each release.
from veriloop.llm_tier import build_request
from veriloop.thinking import apply_thinking
from veriloop.types import Claim


def test_no_enabled_thinking_anywhere():
    r = apply_thinking({"model": "m"}, 6000)
    assert r["thinking"] == {"type": "adaptive"} and r["output_config"]["effort"] == "medium"
    r = apply_thinking({"output_config": {"format": {"type": "json_schema"}}}, 0, "low")
    assert "thinking" not in r and r["output_config"] == {"format": {"type": "json_schema"}, "effort": "low"}


def test_verify_request_uses_adaptive_and_headroom():
    c = Claim(id=0, text="X was founded in 1998.", urls=["https://example.com"])
    plain = build_request("claude-haiku-5-5", c, [])
    assert "thinking" not in plain and plain["output_config"]["effort"] == "low" and plain["max_tokens"] >= 4000
    deep = build_request("claude-sonnet-5-5", c, [], thinking_budget=8000)
    assert deep["thinking"] == {"type": "adaptive"} and deep["output_config"]["effort"] == "medium"
    assert "budget_tokens" not in str(deep)


def test_damaged_pdf_never_fails_a_job():
    from veriloop.fetch import pdf_to_text
    broken = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\ntrailer << /Root 1 0 R >>\n%%EOF"
    assert pdf_to_text(broken) == ""
    assert pdf_to_text(b"%PDF-garbage") == ""
