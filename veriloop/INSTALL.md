# Installing, running and testing VeriLoop

| What | Command | Needs |
|---|---|---|
| Offline demo (try first) | `docker compose --profile demo up --build demo` → http://localhost:8765 | Docker |
| Full system | `docker compose up --build -d` → http://localhost:8000 | Docker, Anthropic API key |
| Tests | `docker compose --profile tools run --rm tools` | Docker |
| GPU training | `docker compose --profile train run --rm train` | NVIDIA GPU |
| Without Docker | `make install && make demo` | Python 3.10–3.12 |

Shortcuts: `start.bat` / `start.bat demo` (Windows), `./start.sh` / `./start.sh demo` (macOS, Linux).

## 1. Install Docker

* **Windows 10/11:** Docker Desktop (https://www.docker.com/products/docker-desktop/), keep "Use WSL 2" ticked,
  restart, start Docker Desktop and wait for "Engine running".
* **macOS:** Docker Desktop for Mac.
* **Linux:** Docker Engine + Compose plugin (https://docs.docker.com/engine/install/), then
  `sudo usermod -aG docker $USER` and log in again.

Check: `docker --version` and `docker compose version` (Compose 2.24 or newer). Give Docker at least 4 GB of
memory and 10 GB of disk.

## 2. Offline demo (no key, no internet)

Open a terminal in the `veriloop` folder and run:

```
docker compose --profile demo up --build demo
```

The first build takes a few minutes. Open http://localhost:8765 and click **Start research**. You will see the
agents work, the cascade decide each sentence (the ladder in the right margin shows which tier decided), and three
planted errors repaired: a date the lead changed (rewritten from the correct finding), a figure cited to the wrong
page (re-attributed), and a length the research agent misread (re-researched). The **Check a report** tab has a
**Load an example** button for the verification-only flow. Stop with Ctrl+C.

## 3. Full system

1. Create an API key at https://console.anthropic.com (API Keys). Billing must be set up and web search enabled
   for your organization. A Claude.ai subscription is separate from API credits.
2. `cp .env.example .env` (Windows: `copy .env.example .env`), then edit `.env`:
   * `ANTHROPIC_API_KEY=sk-ant-...`
   * `SERVICE_API_KEY=` a password of your choice (required if anyone else can reach the server)
3. `docker compose up --build -d`, open http://localhost:8000.

Useful commands:

```
docker compose logs -f veriloop        # logs
docker compose down                    # stop (data is kept in the veriloop-data volume)
docker compose up -d --force-recreate  # restart after editing .env
bash scripts/smoke_test.sh             # end-to-end check (set KEY=... if you set SERVICE_API_KEY)
```

Cost control: every verification job is capped by `VERIFY_MAX_LLM_CALLS` and `VERIFY_MAX_COST_USD`; research
jobs by `TOKEN_BUDGET` when set. Set a monthly limit in the Anthropic Console as well.

## 4. Make the trained model better (one button)

Every claim the trained model is unsure about goes up to Claude, and VeriLoop saves Claude's verdict with the
passages it read. Those are free labels from your own reports. Once about 150 have built up (a handful of Cascade
runs), open **Monitor → Trained model → Improve now**, or run:

```
docker compose exec veriloop python -m training.improve
```

It retrains the model on those labels (mixed with a VitaminC subset that ships in the image, so it does not
forget), keeps the new model only if it agrees with Claude more often on held-out claims, and recalibrates the
thresholds with Learn-then-Test. The guarantee is then stated against Claude's verdicts. It takes 15–30 minutes
on a laptop CPU; jobs keep running meanwhile, and no restart is needed. Results are in `models/improve_history.jsonl`.

For a guarantee against human judgement instead, label claims (`python -m evaluation.labeling`) and use
`python -m training.calibrate collect --claims <your labels> && python -m training.calibrate fit`.

## 5. A much stronger trained model on a free GPU (Colab)

Open `notebooks/train_deberta_colab.ipynb` in Google Colab (File → Upload notebook), choose a T4 GPU, Run all,
and upload `VeriLoop_complete.zip` when asked. About 1–1.5 hours later it downloads `deberta-veriloop.zip`.
Unzip it into `models/`, then in `.env` set `LOCAL_VERIFIER=hf` and `LOCAL_VERIFIER_PATH=models/deberta-veriloop`,
run `docker compose up --build -d`, and recalibrate (step 4).

## 6. GPU training

Needs an NVIDIA GPU with 16 GB or more (RTX 4090/3090, A10, L4, A100; Colab works). Linux: NVIDIA driver +
NVIDIA Container Toolkit; Windows: recent NVIDIA driver with Docker Desktop on WSL 2. Check:
`docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`.

```
docker compose --profile train run --rm -e QUICK=1 train   # ~15 min check on small subsets
docker compose --profile train run --rm train              # full pipeline; re-runnable, skips finished steps
```

Without Docker: `pip install torch` (for your CUDA), `pip install -r requirements-train.txt`, `bash scripts/train_all.sh`.

## 7. Without Docker

```
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
make install                                           # CPU PyTorch + requirements
make test                                              # offline tests
make demo                                              # http://127.0.0.1:8765
make run                                               # full system, reads .env
```

## 8. Put it on the web

* **Quick share from your laptop:** run the demo, then `cloudflared tunnel --url http://localhost:8765`.
* **Permanent:** push the folder to a private GitHub repository (never commit `.env`), then on Render choose
  New → Blueprint and select the repository; `render.yaml` creates the full system (set `ANTHROPIC_API_KEY` in the
  dashboard; a `SERVICE_API_KEY` is generated) and the offline demo. Any Docker host works the same way (Railway,
  Fly.io, Cloud Run): the image listens on `$PORT` and stores state in `/data`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "ANTHROPIC_API_KEY is not set" in a job | put the key in `.env`, then `docker compose up -d --force-recreate` |
| 401 in the browser | click **API key** (top right) and enter your `SERVICE_API_KEY` |
| "credit balance is too low" | API credits are separate from a Claude subscription: buy credits in the Console under Settings → Billing |
| Repairs show "research failed" / rate limit | new API accounts have low rate limits: lower `MAX_PARALLEL_SUBAGENTS` and `REPAIR_MAX_RESEARCH` in `.env` |
| Runs cost more than expected | use the student-budget settings in `.env.example` (Haiku everywhere); the Monitor page shows the cost per job |
| `port is already allocated` | change the left port in `docker-compose.yml`, e.g. `"8080:8000"` |
| "Outside guarantee" on some sentences | a Claude tier was unavailable or the job hit its budget; raise the limits or retry |
| Drift alarm in Monitor | live claims differ from the calibration claims: run Improve now on the Monitor page (step 4) |
| `could not select device driver "nvidia"` | GPU access is not set up (step 6) |
