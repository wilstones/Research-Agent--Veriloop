# VeriLoop 2: calibrated citation checking for AI research agents

**Live deployment:** **https://research-agent-hlj5.onrender.com/**

**Authors:** Willie Matombo, Tino Abel Tembo, Thelma Munyuki · **Final report:** [`report/VeriLoop_Final_Report.pdf`](report/VeriLoop_Final_Report.pdf)

VeriLoop is a multi-agent research system that checks every cited sentence against the page it cites before
you read the report, and fixes the sentences that fail. Version 2 is built for a world where Claude can verify
claims well through the API. It uses Claude where Claude is needed, and gives a statistical guarantee on how
many errors can slip through.

```
            cited report
                 │
   ┌─────────────▼─────────────┐   free, deterministic
   │ Tier 0  rules             │   dead / blocked / unreadable source → "not enough info"
   │                           │   number, date or negation conflict → may not be auto-accepted
   └─────────────┬─────────────┘
   ┌─────────────▼─────────────┐   ~free, ~10 ms per claim
   │ Tier 1  trained verifier  │   our transformer (pilot) or transfer-learned DeBERTa-v3
   └─────────────┬─────────────┘   confident? decide.   unsure? escalate ↓
   ┌─────────────▼─────────────┐
   │ Tier 2  Claude Haiku      │   Citations API: must quote the page; quote is checked
   └─────────────┬─────────────┘   confident and grounded? decide.  else ↓
   ┌─────────────▼─────────────┐
   │ Tier 3  Claude Sonnet     │   final say (optionally with extended thinking / voting)
   └─────────────┬─────────────┘
                 ▼
   thresholds certified by Learn-then-Test:  P(miss rate > α) ≤ δ
                 ▼
   blame-aware repair: wrong citation → swap source | lead drifted from a correct finding → rewrite
                       subagent misread the page → targeted re-research | otherwise → flag or remove
                 ▼
   escalated claims + Claude's grounded verdicts → distillation data for Tier 1 (flywheel)
```

## Try it online

VeriLoop is deployed and can be used in the browser at **https://research-agent-hlj5.onrender.com/**, with
nothing to install.

* **Start research:** type a question. The agents search the web, write a cited report, check every cited
  sentence and repair the ones that fail. Progress (claims, which tier decided each one, repairs) streams live.
* **Check a report:** paste a report from any AI system that cites `[1]`, `[2]` and ends with a numbered
  `## Sources` list. VeriLoop checks each cited sentence against its source.
* **Monitor:** cost per run, how many claims each tier settled, the drift alarm, and **Improve now** for the
  trained model.

Notes for users of the hosted version:

* It runs on Render's free tier, which puts the service to sleep when nobody uses it. The first visit after a quiet
  period can take up to a minute while it wakes up; after that it responds normally.
* Research runs use the team's Claude API credit, in the low-cost Haiku configuration. If the site asks for an
  access key, ask one of the authors for it. To run on your own credit, use the Quick start below.
* Files saved on the free tier (job history, the "Improve now" data) are not permanent and can be lost when the
  service restarts or is redeployed.
* As with any checker, a "supported" verdict means the source says what the sentence says, not that the source
  is true (see Limitations).

## For the marker: where everything is

| What | Where |
|---|---|
| Live deployment | https://research-agent-hlj5.onrender.com/ |
| Final report | `report/VeriLoop_Final_Report.pdf` |
| Data description and preprocessing, with outputs | `notebooks/01_dataset_and_preprocessing.ipynb` |
| Training, debugging and parameter tuning, with outputs | `notebooks/02_training_debugging_and_tuning.ipynb` |
| Final evaluation, guarantee and comparison, with outputs | `notebooks/03_evaluation_and_comparison.ipynb` |
| Saved intermediate and final results | `results/` (`dataset_stats.json`, `tuning_log.json`, `final_results.json`, `figures/`, per-model folders) |
| Trained models and their training logs | `models/pilot` (v1), `models/pilot-v2` (final) |
| Authors and AI disclosure | `AUTHORS.md`, plus a header in every source file |
| Prompts we used, and the system's run-time prompts | `docs/PROMPTS.md` |
| Tests | `python -m pytest -q` (24 tests) |

## Why this design

| Real-world condition | What VeriLoop does |
|---|---|
| Claude verifies well but costs money and seconds per claim; a report has 30–100 claims | Cascade: most claims stop at free tiers; Claude sees only the uncertain ones |
| "Good enough" must be measurable | Learn-then-Test calibration on labelled claims: at most α of unsupported claims pass, with confidence 1−δ, end to end (Claude's own mistakes included) |
| LLM judges sometimes say "supported" without real backing | Citations API quotes are checked: a SUPPORTS verdict whose quote contradicts a number, year or date is not accepted |
| Web pages can contain prompt injection | Pages are passed as untrusted documents; grounding checks catch unbacked verdicts |
| Retrieval can miss the right paragraph | Claude tiers receive whole pages (up to 30k chars), with prompt caching across claims of the same page |
| Dead links, paywalls, JavaScript-only pages | Fetcher classifies failures; such claims are "unverifiable", not "false" |
| Live traffic drifts from calibration data | Online audit: a random 5% of locally accepted claims are re-checked by the top tier; drift alarm in /api/monitor |
| API outages and rate limits | Retries, circuit breaker, budgets; failures fall back to lower tiers and are marked outside the guarantee |
| Fixing a report can introduce new errors | Surgical repair: only failing sentences are edited, then re-verified |
| The small model is weakest on our own agent's claims | Distillation flywheel from escalated claims (`training/distill.py`) |

## Quick start (run it yourself)

**Offline demo (no API key, no internet):** `docker compose --profile demo up --build demo`, then open
http://localhost:8765 and click **Start research**. The agents and Claude tiers are scripted; the trained model,
rules, cascade, repair planning and re-verification are real. Three planted errors (a wrong date, a wrong citation,
a misread page) are caught and repaired.

**Full system:** `cp .env.example .env`, put your `ANTHROPIC_API_KEY` (and a `SERVICE_API_KEY` password) in it,
then `docker compose up --build -d` and open http://localhost:8000. Step-by-step instructions for Windows, macOS,
Linux and cloud hosting are in **INSTALL.md**.

**Check any report** (from any AI system): open **Check a report** in the web app, paste text that cites `[1]`,
`[2]` and ends with a numbered `## Sources` list, or call the API:

```bash
curl -X POST localhost:8000/api/verify -H "Content-Type: application/json" -H "X-API-Key: $KEY" \
  -d '{"text": "...report with [1] markers and a ## Sources list...", "tiers": "cascade"}'
```

## Running on a student budget, and making the trained model better

* **Budget.** `.env.example` now uses Claude Haiku 5.5 for every agent and as the final verifier tier (about 1/20
  of Sonnet's price). The paper's configuration (Opus lead, Sonnet agents, Haiku → Sonnet tiers) is in comments.
* **Improve now.** Every claim the trained model passes to Claude is saved with Claude's verdict. Once about 150
  exist, **Monitor → Trained model → Improve now** (or `python -m training.improve`) retrains the model on them
  with VitaminC replay, keeps the new model only if it agrees with Claude more often on held-out claims, and
  recalibrates the thresholds against Claude's verdicts. No restart needed.
* **Stronger model on a free GPU.** `notebooks/train_deberta_colab.ipynb` fine-tunes DeBERTa-v3 on Colab's free
  T4; drop the result into `models/` and set `LOCAL_VERIFIER=hf`.
* **Local model v2 (default).** The pilot was retrained for long pages (evidence hidden among other sentences, plus
  the hard negatives); pages are now cut into two-sentence windows. See paper Section 6.7 and `results/pilot-v2/`.

| Local model | VitaminC test | Changed numbers rejected | VeriInject caught (argmax) | False alarms at certified α = 10% |
|---|---|---|---|---|
| v1 (paper Sections 6.1–6.6) | 65.5% | 71.8% | 82.6% | 60.8% |
| v2 (default) | 64.3% | 82.7% | 90.3% | 54.3% |

## Research modes (for the evaluation)

| Mode | Pipeline |
|---|---|
| `single` (A) | one agent searches and writes; citation agent |
| `multi` (B) | lead + parallel subagents; citation agent |
| `veriloop_local` (C) | B + trained local verifier only + repair |
| `veriloop_llm` (D) | B + Claude checks every claim + repair (the API-only baseline) |
| `veriloop` (E) | B + calibrated cascade + blame-aware repair (proposed) |

## Training (what is learned, and where)

| Component | Data | Code |
|---|---|---|
| Pilot verifier, trained from scratch on CPU (7.36M parameters, match features with number normalization) | VitaminC (370,653 pairs) | `verifier/` |
| Transfer-learned verifier: DeBERTa-v3 NLI checkpoint, head reused zero-shot, then Stage 1 (VitaminC+FEVER), number markers, LoRA vs full, random-head ablation, Stage 2 (hard negatives + replay) | VitaminC, FEVER, 40k generated hard negatives | `training/train_verifier.py`, `training/hard_negatives.py` |
| Dense retriever (in-batch negatives) | VitaminC claim–evidence pairs | `training/train_retriever.py` |
| Calibration: temperature scaling; cascade thresholds by Learn-then-Test | labelled claims (human, or VitaminC proxy) | `training/calibrate.py`, `veriloop/conformal.py` |
| Distillation flywheel: Claude's grounded verdicts on escalated claims → Tier-1 fine-tuning | the system's own traffic | `training/distill.py` |

GPU pipeline: `bash scripts/train_all.sh` (or `docker compose --profile train run --rm train`); `QUICK=1` checks
the setup in about 15 minutes. CPU pilot: `make pilot eval-pilot`.

## Evaluation

```bash
make inject                                     # planted-error benchmark (VeriInject), local tier
python -m evaluation.inject run --checkers local,llm:haiku,llm:sonnet,cascade   # with an API key
python -m training.calibrate from-vitaminc && python -m training.calibrate collect --claims data/labels/vitaminc_calibration.jsonl
python -m training.calibrate fit --alpha 0.05 --delta 0.1     # policy + validity check + Pareto frontier
python -m evaluation.run_eval --limit 5 --repeats 1           # measure real cost first
python -m evaluation.run_eval --configs A,B,C,D,E --repeats 3 --token_budget 400000
python -m evaluation.score --judge claude-opus-5-5 && python -m evaluation.stats
python -m evaluation.labeling export --n 300                  # human labels → judge validation and calibration
```

## Results (CPU, no API calls; full details in the final report and `notebooks/03_evaluation_and_comparison.ipynb`)

| Experiment | v1 | v2 (final, default) |
|---|---|---|
| VitaminC test accuracy / macro F1 (55,197 pairs) | 65.5% / 60.7% | 64.3% / 59.6% |
| Baselines: always "supports" / TF-IDF / TF-IDF + our features | 50.1% / 51.7% / 62.7% | |
| Changed-number stress test, altered claims no longer accepted | 71.8% | 82.7% |
| VeriInject (700 planted errors), caught with the plain rule | 82.6% | 90.3% |
| Certified threshold, α = 10%, δ = 10%: miss rate / false alarms | 5.4% / 60.8% | 7.3% / 54.3% |
| Guarantee check: splits with miss rate above α (of 100, 10 allowed) | 5 | 0 |
| Semi-synthetic cascade, certified α = 5% | | $0.0119 vs $0.0139 per claim (all-to-Sonnet), about 14% cheaper |

The paper (`paper/`) reports these in full and specifies the API experiments (E1–E6). A certified local-only
threshold ships in `models/local_policy.json` (VitaminC proxy calibration); run `training.calibrate` on your own
labelled claims with an API key to certify the full cascade.

## Repository

```
research_agent/   agents (lead, subagents, citation, single), orchestrator (modes A–E), surgical repairer, API, web UI
veriloop/         verification engine: claims, fetch, retrieval, rules, local tier, Claude tier, cascade,
                  conformal calibration, repair planning, decomposition, batch API, pricing
verifier/         from-scratch pilot model: tokenizer, model, training, evaluation, baselines
training/         hard negatives, DeBERTa fine-tuning, evaluation, retriever, calibration, distillation
evaluation/       VeriInject benchmark, A–E runs, independent judge, statistics, human labelling
scripts/          offline demo, GPU pipeline, smoke test        tests/   offline test suite (pytest)
```

## Limitations

VeriLoop checks that a report says what its sources say (faithfulness), not that the sources are true. The
guarantee holds for claims distributed like the calibration claims; the online audit detects when that stops
being true, and calibration must then be repeated. Decisions made while a tier was down or over budget are
outside the guarantee and are marked as such.
