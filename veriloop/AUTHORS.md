# Authors and AI disclosure

**Team:** Willie Matombo, Tino Abel Tembo, Thelma Munyuki.

## How the code was written

Most of the source code in this repository was **generated with an AI assistant (Claude, Anthropic)**, working
from our instructions over many sessions. We did not type most of the code ourselves. Our technical contribution was
to decide what to build and how, to run the system on our own machines with our own API key, to find the
failures, and to direct the fixes and improvements. Every source file states this in a short header
(written by `scripts/stamp_headers.py`), together with what we contributed to that part.

The prompts we gave the assistant are in [`docs/PROMPTS.md`](docs/PROMPTS.md); the prompts the system itself sends
to Claude at run time are listed there too.

## Who owns which part

All three of us worked on every area together. If the marker needs one owner per area, edit the owners in `AREAS`
at the top of `scripts/stamp_headers.py` and run `python scripts/stamp_headers.py`; every header is rewritten.

| Area | Folder | Owners | What we contributed |
|---|---|---|---|
| Multi-agent research agent, API, web app | `research_agent/` | joint | Midterm design (lead, subagents, citation agent); live testing with our API key; reported zero-citation, PDF, rate-limit and cost problems; chose the budget configuration |
| Verification cascade and guarantee | `veriloop/` | joint | Chose the cascade-plus-guarantee direction; required API verification to be used only where needed, with a measured error bound; reviewed thresholds |
| Trained local verifier | `verifier/` | joint | Required our own trained model small enough for a CPU; asked for the long-page improvement after it settled 2 of 70 real claims; reviewed the data augmentation |
| Training pipelines | `training/` | joint | Asked for transfer learning (DeBERTa), one-command retraining from Claude's verdicts, and a free-GPU notebook; checked there is no test leakage |
| Evaluation | `evaluation/`, `notebooks/` | joint | Defined the evaluation questions and the planted-error benchmark idea; chose test questions; checked numbers against result files |
| Report, paper and slides | `paper/`, report PDF | joint | Structure, authors, references, review and editing |
| Deployment | `Dockerfile`, `docker-compose.yml`, scripts | joint | Deployed on Windows with Docker; reported port and configuration problems |
