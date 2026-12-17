# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we deployed the system with Docker on Windows and reported the port and configuration problems fixed here.
PY ?= python3
.PHONY: install test demo run docker docker-demo pilot eval-pilot baselines hardneg inject calib-proxy train-gpu smoke

install:            ## CPU install (PyTorch CPU wheel first)
	$(PY) -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.0
	$(PY) -m pip install -r requirements.txt pytest scikit-learn
test:
	$(PY) -m pytest -q
demo:               ## offline demo on http://127.0.0.1:8765
	$(PY) scripts/demo_offline.py
run:                ## full system on http://127.0.0.1:8000 (needs .env)
	set -a; [ -f .env ] && . ./.env; set +a; $(PY) -m uvicorn research_agent.api:app --port 8000
docker:
	docker compose up --build -d
docker-demo:
	docker compose --profile demo up --build demo
smoke:              ## end-to-end check of a running server
	bash scripts/smoke_test.sh
data:
	$(PY) -m training.download_data
pilot:              ## train the from-scratch verifier on CPU (about 80 minutes on 2 cores)
	$(PY) -m verifier.train_tokenizer --out models/pilot/tokenizer.json
	$(PY) -m verifier.train --tokenizer models/pilot/tokenizer.json --out models/pilot --max_steps 6000 --eval_every 500 --dev_limit 3000
eval-pilot:
	$(PY) -m verifier.evaluate --art models/pilot --out results/pilot --write_temperature
baselines:
	$(PY) -m verifier.baselines --out results/pilot/baselines.json
hardneg:
	$(PY) -m training.hard_negatives --out data/hard_negatives/train.jsonl
inject:             ## planted-error benchmark, local tier (add cascade when an API key is set)
	$(PY) -m evaluation.inject build --source vitaminc --n 800 --out data/inject/vitaminc_test.jsonl
	$(PY) -m evaluation.inject run --bench data/inject/vitaminc_test.jsonl --checkers local --out results/inject/local.json
calib-proxy:        ## calibrate on VitaminC dev claims (proxy for labelled agent claims)
	$(PY) -m training.calibrate from-vitaminc --n 2000
	$(PY) -m training.calibrate collect --claims data/labels/vitaminc_calibration.jsonl
	$(PY) -m training.calibrate fit
train-gpu:
	bash scripts/train_all.sh
