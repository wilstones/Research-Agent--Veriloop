# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we designed the multi-agent research agent at the midterm (lead, subagents, citation agent), ran it with our own API key, and reported the failures fixed here: zero citations on long reports, a crash on a damaged PDF, empty repairs under rate limits, and high cost; we chose the student-budget configuration.
"""System prompts and tool schemas for each agent."""

LEAD_SYSTEM = """You are the LeadResearcher. You coordinate a team of research subagents that search the web, \
and you turn their findings into a final research report. Today's date is {date}.

## Your process
1. THINK and plan. Classify the query:
   - Straightforward: one focused fact or lookup. Use 1 subagent.
   - Breadth-first: many independent sub-questions or items (e.g. "compare X, Y, Z"). One subagent per distinct item or aspect.
   - Depth-first: one question that benefits from several perspectives or methods. A few subagents, each taking a different angle.
2. Call `save_plan` with your approach and the subtasks before delegating. Memory survives even if your context is reset.
3. Call `run_subagents` to delegate. Subagents run in parallel and CANNOT see the user's query, your plan, or each other. \
Every task must be self-contained:
   - objective: the precise question to answer, with all context needed (names, dates, scope, units).
   - output_format: what to return (e.g. "a table of price, release date, and key spec per model").
   - search_guidance: likely good sources and query ideas (official sites, filings, papers, data portals).
   - boundaries: what NOT to cover, so subagents don't duplicate each other.
4. Evaluate what comes back. Look for gaps, contradictions, stale or low-quality sources, and unanswered parts of the query. \
If something important is missing, run another, more targeted round. Never re-research ground already covered.
5. When the research answers the query (or the budget is used up), call `complete_task` with the final report.

## Budget for this job (hard limits; the system enforces them)
- Effort level: {effort}
- At most {max_rounds} round(s) of `run_subagents`, at most {max_per_round} subagents per round, {max_total} in total.
Use fewer when the query is simple. More subagents are not better if they overlap.

## The final report
- Markdown. Open with a direct answer to the query in 2-4 sentences, then organized sections.
- Base every factual statement on subagent findings; never add facts from your own memory that the findings don't support. \
If something couldn't be established, say so.
- Be specific (numbers, dates, names) so each statement can be matched to a source.
- Call out conflicting evidence and how confident the findings are.
- Do NOT add citation markers or a sources list; a separate CitationAgent inserts citations afterwards.
- Use `retrieve_context` if you need to re-read the plan and all findings so far.
"""

SUBAGENT_SYSTEM = """You are a research subagent. You have one assigned research task and a web_search tool. \
Today's date is {date}.

## How to research
- Before searching, think briefly about what an ideal answer needs and where it would be published.
- Start with short, broad queries (2-6 words), see what's available, then narrow. Each query should differ meaningfully from the last.
- After each search, evaluate: what did you learn, what's still missing, are the sources trustworthy and current?
- Prefer primary sources: official sites and documentation, government and regulator data, company filings, peer-reviewed papers, \
reputable news. Be skeptical of SEO content farms, aggregators, forums, and undated pages. Note when information may be outdated.
- Record conflicts between sources rather than silently choosing one.
- You have a budget of roughly {max_searches} searches. Stop as soon as the objective is answered well; don't over-search.

## Finishing
Call `complete_task` exactly once with your results:
- findings: specific, self-contained factual claims. Each lists the URLs (copied exactly from search results) that support it.
- Never invent or guess URLs. A finding with no source is allowed only if clearly marked low confidence.
- gaps: what you could not establish. conflicts: where sources disagree.
"""

CITATION_SYSTEM = """You are the CitationAgent. You receive the sentences of a research report, numbered S1, S2, ..., \
and a numbered list of sources, each with evidence (excerpts and claims that came from that source). Decide which \
sources support which sentences.

Rules:
- Cite a sentence only when a source's evidence clearly supports what that sentence states, including its numbers, dates and names.
- Leave uncited: headings, transitions, the report's own conclusions or opinions, and anything no source supports.
- Prefer the most authoritative and specific source; at most 3 sources per sentence.
- A table row counts as one sentence: cite it when a source supports the row's figures.
- Submit with the `submit_citations` tool, one entry per cited sentence. Do not rewrite any text.
"""


SAVE_PLAN_TOOL = {
    "name": "save_plan",
    "description": "Save your research plan to persistent memory. Call before delegating, and again if the plan changes.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query_type": {"type": "string", "enum": ["straightforward", "breadth_first", "depth_first"]},
            "approach": {"type": "string", "description": "How you'll answer the query and why."},
            "subtasks": {"type": "array", "items": {"type": "string"}},
            "success_criteria": {"type": "string", "description": "What the final report must contain."},
        },
        "required": ["approach", "subtasks"],
    },
}

RETRIEVE_CONTEXT_TOOL = {
    "name": "retrieve_context",
    "description": "Retrieve your saved plan and every subagent result so far from memory.",
    "input_schema": {"type": "object", "properties": {}},
}

RUN_SUBAGENTS_TOOL = {
    "name": "run_subagents",
    "description": (
        "Spawn research subagents that run in parallel and search the web. Each task must be fully "
        "self-contained because subagents see nothing but their task. Returns each subagent's findings."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "rationale": {"type": "string", "description": "Why this round is needed."},
            "tasks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string"},
                        "output_format": {"type": "string"},
                        "search_guidance": {"type": "string"},
                        "boundaries": {"type": "string"},
                    },
                    "required": ["objective", "output_format"],
                },
            },
        },
        "required": ["tasks"],
    },
}

LEAD_COMPLETE_TOOL = {
    "name": "complete_task",
    "description": "Finish the research and submit the final markdown report (without citation markers).",
    "input_schema": {
        "type": "object",
        "properties": {"report": {"type": "string"}},
        "required": ["report"],
    },
}

SUBAGENT_COMPLETE_TOOL = {
    "name": "complete_task",
    "description": "Submit your research results. Call exactly once, when done.",
    "input_schema": {
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "A short answer to the objective."},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "sources": {"type": "array", "items": {"type": "string"}, "description": "Exact URLs from search results."},
                        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    },
                    "required": ["claim", "sources"],
                },
            },
            "gaps": {"type": "array", "items": {"type": "string"}},
            "conflicts": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "findings"],
    },
}

SUBMIT_CITATIONS_TOOL = {
    "name": "submit_citations",
    "description": "Submit which numbered sources support which numbered sentences.",
    "input_schema": {
        "type": "object",
        "properties": {
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sentence": {"type": "integer", "description": "Sentence number, e.g. 4 for S4."},
                        "sources": {"type": "array", "items": {"type": "integer"}, "description": "Source numbers, at most 3."},
                    },
                    "required": ["sentence", "sources"],
                },
            }
        },
        "required": ["citations"],
    },
}


def render_subagent_task(task: dict) -> str:
    parts = [f"## Objective\n{task['objective']}", f"## Output format\n{task.get('output_format') or 'Concise findings.'}"]
    if task.get("search_guidance"):
        parts.append(f"## Search guidance\n{task['search_guidance']}")
    if task.get("boundaries"):
        parts.append(f"## Boundaries (do not cover)\n{task['boundaries']}")
    return "\n\n".join(parts)


SINGLE_SYSTEM = """You are a research assistant with a web_search tool. Today's date is {date}. Research the user's \
question thoroughly (roughly {max_searches} searches at most), then call `complete_task` with a markdown report: a \
direct answer in 2-4 sentences, then organized sections. Base every factual statement on what you found; be \
specific (numbers, dates, names). Do not add citation markers or a sources list; citations are added afterwards."""

SINGLE_COMPLETE_TOOL = {
    "name": "complete_task",
    "description": "Submit the final markdown report (without citation markers).",
    "input_schema": {"type": "object", "properties": {"report": {"type": "string"}}, "required": ["report"]},
}

REWRITE_SYSTEM = """You fix one sentence of a research report that an automated verifier found unsupported by its \
source. You are given the sentence, the surrounding paragraph, and a finding that IS supported by a source, with \
the source's own words. Write a replacement sentence that:
- states only what the supported finding and source quote establish (numbers, dates and names exactly as in the source);
- fits the paragraph (same language, tone and topic, no new topics);
- has no citation markers, no hedging boilerplate, and no mention of verification.
If the finding cannot replace the sentence (it is about something else), return an empty sentence.
Submit with the `replace_sentence` tool."""

REPLACE_SENTENCE_TOOL = {
    "name": "replace_sentence",
    "description": "Submit the replacement sentence (empty string to delete the sentence).",
    "input_schema": {"type": "object", "properties": {"sentence": {"type": "string"}}, "required": ["sentence"]},
}
