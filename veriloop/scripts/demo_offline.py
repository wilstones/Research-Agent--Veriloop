# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
"""Offline demo of the full VeriLoop web app: no API key and no internet needed.

What is real: the web app, job store, live progress, claim extraction, page passages, retrieval, Tier-0 rules,
the trained local verifier (models/pilot), the cascade and its policy, blame-aware repair planning, surgical
repair and re-verification. What is scripted: the Claude calls (lead, subagents, citation agent, the Claude
verifier tiers, the sentence rewriter) and the web pages, so the run is the same every time.

The scenario contains three planted errors of different origins:
  1. the lead writes 25 November although its subagent found 20 November        -> synthesis -> rewrite
  2. the citation agent cites the production notes for the budget figure          -> citation  -> re-attribute
  3. the subagent misreads the shooting length (ten weeks; the page says eight)   -> subagent  -> re-research

    python scripts/demo_offline.py          # then open http://127.0.0.1:8765
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("VERILOOP_DEMO", "1")

URL_A = "https://studio.example.com/news/holiday-comedy-release"
URL_B = "https://production.example.org/holiday-comedy/notes"
URL_C = "https://trade.example.net/2015/holiday-comedy-budget"
URL_D = "https://crew.example.org/holiday-comedy/shoot"
PAGES = {
    URL_A: ("Studio announcement. The holiday comedy finished filming in early spring and entered post-production in "
            "April. Good Universe and Point Grey Pictures are producing the film, which Columbia Pictures will release "
            "on November 20, 2015. A first trailer is expected in the summer, and the cast will tour in October."),
    URL_B: ("Production notes. Good Universe and Point Grey Pictures are producing the film, a holiday comedy written "
            "by the director. Principal photography took place in New York over eight weeks, mostly at night. The "
            "production designer rebuilt a department store on a sound stage in Brooklyn."),
    URL_C: ("Trade report. The holiday comedy from Columbia Pictures had a production budget of $35 million, according "
            "to two people familiar with the project. Tracking suggests an opening weekend in the high teens."),
    URL_D: ("Crew diary. We wrapped principal photography after eight weeks in New York. Night shoots made up most of "
            "the schedule, and the last day was spent on the department store set."),
}
TITLES = {URL_A: "Studio announcement", URL_B: "Production notes", URL_C: "Trade report: budget", URL_D: "Crew diary"}
QUERY = "When is the holiday comedy released, who is making it, and what did it cost?"
REPORT = ("# The holiday comedy: release, production and budget\n\n"
          "The movie will be released on 25 November 2015. Columbia Pictures will release the film. "
          "Good Universe and Point Grey Pictures are producing the film. Filming took place in New York over ten weeks. "
          "The film's production budget was $35 million.")
CITE = {"2015.": URL_A, "release the film.": URL_A, "producing the film.": URL_B, "ten weeks.": URL_B,
        "$35 million.": URL_B}  # the last one is the planted citation error


def _usage(inp=1500, out=250, searches=0):
    return NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=0, cache_creation_input_tokens=0,
              server_tool_use=NS(web_search_requests=searches))


def _resp(content, stop="tool_use", **u):
    return NS(content=content, stop_reason=stop, usage=_usage(**u))


def _tu(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


def _search_turn(url, query, finding_claims):
    sent = PAGES[url].split(". ")[1].strip() + "."
    return _resp([
        NS(type="server_tool_use", id="w1", name="web_search", input={"query": query}),
        NS(type="web_search_tool_result", tool_use_id="w1",
           content=[NS(type="web_search_result", url=url, title=TITLES[url], page_age="2015-06-01")]),
        NS(type="text", text="Found a primary source.", citations=[NS(type="web_search_result_location", url=url,
                                                                       title=TITLES[url], cited_text=sent)]),
        _tu("f1", "complete_task", {"summary": finding_claims[0][0], "findings": [
            {"claim": c, "sources": s, "confidence": "high"} for c, s in finding_claims]}),
    ], searches=1)


def _judge(claim: str, docs: list[dict]):
    """Scripted stand-in for a Claude verifier tier: quotes the best sentence with a real char_location citation."""
    from veriloop.retrieval import tokenize
    from veriloop.textnum import check_numbers

    best = None
    for di, d in enumerate(docs):
        text = d["source"]["data"]
        for m in re.finditer(r"[^.]+(?:\.\d[^.]*)*\.", text):
            s = m.group(0).strip()
            ov = len(set(tokenize(claim)) & set(tokenize(s))) / max(1, len(set(tokenize(claim))))
            if best is None or ov > best[0]:
                best = (ov, di, s, text.find(s))
    if not best or best[0] < 0.25:
        return "NOT ENOUGH INFO", 0.86, None
    ov, di, s, i = best
    num = check_numbers(claim, s).status
    if num == "conflict":
        label, conf = "REFUTES", 0.93
    elif ov >= 0.5 and num in ("match", "none"):
        label, conf = "SUPPORTS", 0.92
    else:
        label, conf = "NOT ENOUGH INFO", 0.8
    return label, conf, (di, s, i)


class ScriptedClaude:
    def __init__(self):
        self.lead_turn = 0

    async def create(self, **kw):
        await asyncio.sleep(0.35)  # so progress events stream visibly in the UI
        from veriloop.llm_tier import VERIFY_SYSTEM

        names = [t.get("name") for t in kw.get("tools", []) or []]
        msgs = kw["messages"]
        if kw.get("system") == VERIFY_SYSTEM:
            content = msgs[0]["content"]
            docs = [b for b in content if b.get("type") == "document"]
            claim = content[-1]["text"].split("\n")[0].replace("CLAIM: ", "")
            label, conf, q = _judge(claim, docs)
            blocks = [NS(type="text", text=f"verdict: {label}\nconfidence: {conf}\nevidence: ", citations=None)]
            if q:
                di, s, i = q
                blocks.append(NS(type="text", text=s, citations=[NS(type="char_location", cited_text=s, document_index=di,
                                                                     document_title=docs[di]["title"], start_char_index=i,
                                                                     end_char_index=i + len(s))]))
            else:
                blocks.append(NS(type="text", text="none", citations=None))
            blocks.append(NS(type="text", text="\nreason: compared the claim with the cited text.", citations=None))
            n_in = sum(len(d["source"]["data"]) for d in docs) // 4 + 400
            return NS(content=blocks, stop_reason="end_turn", usage=_usage(n_in, 90))
        if "replace_sentence" in names:
            finding = re.search(r"<supported_finding>\n(.*?)\n</supported_finding>", msgs[0]["content"], re.S).group(1)
            fixed = {"Columbia Pictures will release the film on November 20, 2015.": "The movie will be released on 20 November 2015.",
                     "Principal photography took place in New York over eight weeks.": "Filming took place in New York over eight weeks."}
            return _resp([_tu("r1", "replace_sentence", {"sentence": fixed.get(finding, finding)})])
        if "run_subagents" in names:
            self.lead_turn += 1
            if self.lead_turn == 1:
                return _resp([_tu("p1", "save_plan", {"approach": "Primary sources for the release date and producers; trade press for the budget.",
                                                      "subtasks": ["release date and distributor", "production and budget"]}),
                               _tu("s1", "run_subagents", {"tasks": [
                                   {"objective": "Find the release date and distributor of the holiday comedy", "output_format": "date + distributor"},
                                   {"objective": "Find who is producing the holiday comedy, where it was shot, and its budget", "output_format": "facts with sources"}]})])
            return _resp([_tu("c1", "complete_task", {"report": REPORT})])
        if "submit_citations" in names:
            prompt = msgs[0]["content"]
            numbers = {m.group(2): int(m.group(1)) for m in re.finditer(r"^\[(\d+)\] .*? — (\S+)", prompt, re.M)}
            sentences = {int(m.group(1)): m.group(2) for m in re.finditer(r"^S(\d+): (.*)$", prompt, re.M)}
            cites = []
            for i, sent in sentences.items():
                for end, url in CITE.items():
                    if sent.endswith(end) and url in numbers:
                        cites.append({"sentence": i, "sources": [numbers[url]]})
            return _resp([_tu("t1", "submit_citations", {"citations": cites})])
        # subagents (research and repair)
        obj = msgs[0]["content"] if isinstance(msgs[0]["content"], str) else ""
        if obj.startswith("## Objective\nCheck this statement"):
            return _search_turn(URL_D, "holiday comedy principal photography weeks",
                                [("Principal photography took place in New York over eight weeks.", [URL_D])])
        if "release date" in obj:
            return _search_turn(URL_A, "holiday comedy release date Columbia",
                                [("Columbia Pictures will release the film on November 20, 2015.", [URL_A])])
        turn = _search_turn(URL_B, "holiday comedy producers budget", [
            ("Good Universe and Point Grey Pictures are producing the film.", [URL_B]),
            ("Principal photography took place in New York over ten weeks.", [URL_B]),  # the subagent misread it
            ("The production budget was $35 million.", [URL_C])])
        # the subagent also saw the trade report in search results
        turn.content[1].content.append(NS(type="web_search_result", url=URL_C, title=TITLES[URL_C], page_age="2015-05-02"))
        turn.content[2].citations.append(NS(type="web_search_result_location", url=URL_C, title=TITLES[URL_C],
                                            cited_text="The holiday comedy from Columbia Pictures had a production budget of $35 million."))
        return turn


def make_app():
    import research_agent.api as api
    from research_agent.config import Settings
    from veriloop.cascade import Policy
    from veriloop.factory import VerifierSettings
    from veriloop.fetch import StaticPages

    data = Path(os.environ.get("DEMO_DATA", str(ROOT / "data" / "demo")))
    data.mkdir(parents=True, exist_ok=True)
    policy_path = data / "demo_policy.json"
    if not policy_path.exists():
        Policy(local_support=0.95, local_refute=0.9, llm={"haiku": 0.9}).save(policy_path)
    settings = Settings(db_path=str(data / "demo.db"), lead_thinking_budget=0, default_mode="veriloop",
                        anthropic_api_key="demo", request_max_retries=0, default_effort="low")
    local = "pilot" if (ROOT / "models" / "pilot" / "model.pt").exists() else "lexical"
    vs = VerifierSettings(local_verifier=local, local_verifier_path=None,  # the active model (models/active_local.json)
                          policy_path=str(policy_path), decompose="off", audit_rate=0.0,
                          verdict_cache_path=str(data / "verdicts.db"), audit_log_path=str(data / "audit.jsonl"),
                          page_cache_dir=str(data / "pages"))
    return api.create_app(settings, NS(messages=ScriptedClaude()), vs, StaticPages(PAGES, TITLES))


def main() -> None:
    import uvicorn

    port = int(os.environ.get("DEMO_PORT", "8765"))
    host = os.environ.get("HOST", "127.0.0.1")  # 0.0.0.0 inside Docker
    app = make_app()
    print(f"VeriLoop offline demo on http://{'localhost' if host == '0.0.0.0' else host}:{port}", flush=True)
    print(json.dumps({"question_to_try": QUERY}), flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
