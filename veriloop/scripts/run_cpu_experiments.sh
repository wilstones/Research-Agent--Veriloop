#!/usr/bin/env bash
# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
# Every CPU experiment reported in the paper, in order (after `make pilot`). No API key needed.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m verifier.evaluate --art models/pilot --out results/pilot --write_temperature
python -m verifier.baselines --out results/pilot/baselines.json
python -m training.hard_negatives --split train --out data/hard_negatives/train.jsonl
python -m training.hard_negatives --split test --out data/hard_negatives/test.jsonl --max 4000 --seed 99
python -m evaluation.inject build --source vitaminc --split test --n 800 --out data/inject/vitaminc_test.jsonl
python -m training.calibrate from-vitaminc --n 3000 --out data/labels/vitaminc_calibration.jsonl
python -m training.calibrate collect --no_llm --claims data/labels/vitaminc_calibration.jsonl --out data/calibration/records_local.jsonl
python -m training.calibrate fit --records data/calibration/records_local.jsonl --tiers local --alpha 0.10 --delta 0.1 \
  --out results/calibration/policy_local_a10.json --report results/calibration/local_a10.json
python -m training.calibrate fit --records data/calibration/records_local.jsonl --tiers local --alpha 0.05 --delta 0.1 \
  --out results/calibration/policy_local_a05.json --report results/calibration/local_a05.json
python -m evaluation.simulate_cascade --records data/calibration/records_local.jsonl --out results/sim/cascade_sim.json
python -c "from veriloop.cascade import Policy; Policy(local_support=0.0).save('results/calibration/policy_local_argmax.json')"
for P in argmax a10 a05; do
  python -m evaluation.inject run --bench data/inject/vitaminc_test.jsonl --checkers local \
    --policy results/calibration/policy_local_$P.json --out results/inject/local_$P.json
done
python scripts/collect_results.py
cp results/calibration/policy_local_a10.json models/local_policy.json
