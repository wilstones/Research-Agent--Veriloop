#!/usr/bin/env bash
# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we ran these scripts on our own machines (Windows, Docker) and reported the problems that changed them.
# Full training pipeline on a GPU. QUICK=1 runs everything on small subsets (~15 min) to check the setup.
# Each step is skipped when its output exists, so the script can be stopped and re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
Q=${QUICK:-0}
LIM=""; STEPS=""; DEV=5000; EV=""
if [ "$Q" = "1" ]; then LIM="--train_limit 4000"; STEPS="--max_steps 150 --eval_every 75"; DEV=500; EV="--test_limit 2000 --skip_fever"; fi
BASE=${BASE_MODEL:-MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli}
run() { echo; echo "=== $*"; "$@"; }

[ -f data/vitaminc/train.jsonl ] || run python -m training.download_data
[ -f data/hard_negatives/train.jsonl ] || run python -m training.hard_negatives --out data/hard_negatives/train.jsonl
[ -f data/hard_negatives/test.jsonl ] || run python -m training.hard_negatives --split test --out data/hard_negatives/test.jsonl --max 4000 --seed 99
mkdir -p results/verifier

# Stage 0: zero-shot (reused NLI head)
[ -f results/verifier/stage0.json ] || run python -m training.eval_verifier --model "$BASE" --out results/verifier/stage0.json $EV
# Stage 1 and ablations
[ -d models/deberta-stage1 ] || run python -m training.train_verifier --base "$BASE" --train_sets vitaminc,fever:0.5 --out models/deberta-stage1 --dev_limit $DEV $LIM $STEPS --bf16
[ -d models/deberta-stage1-markers ] || run python -m training.train_verifier --base "$BASE" --train_sets vitaminc,fever:0.5 --mark_numbers --out models/deberta-stage1-markers --dev_limit $DEV $LIM $STEPS --bf16
[ -d models/deberta-stage1-lora ] || run python -m training.train_verifier --base "$BASE" --train_sets vitaminc,fever:0.5 --mark_numbers --lora --out models/deberta-stage1-lora --dev_limit $DEV $LIM $STEPS --bf16
[ -d models/deberta-stage1-randhead ] || run python -m training.train_verifier --base "$BASE" --train_sets vitaminc,fever:0.5 --mark_numbers --random_head --out models/deberta-stage1-randhead --dev_limit $DEV $LIM $STEPS --bf16
# Stage 2: hard negatives with replay, from the markers model
[ -d models/deberta-stage2 ] || run python -m training.train_verifier --init models/deberta-stage1-markers --train_sets hardneg,vitaminc:0.15 --out models/deberta-stage2 --lr 8e-6 --dev_limit $DEV $LIM $STEPS --bf16
for m in stage1 stage1-markers stage1-lora stage1-randhead stage2; do
  [ -f results/verifier/$m.json ] || run python -m training.eval_verifier --model models/deberta-$m --out results/verifier/$m.json $( [ "$m" = stage2 ] && echo --write_temperature ) $EV
done
# Dense retriever
[ -d models/retriever-veriloop ] || run python -m training.train_retriever --out models/retriever-veriloop $( [ "$Q" = 1 ] && echo --max_pairs 5000 )
echo; echo "Done. Use the trained models:"
echo "  LOCAL_VERIFIER=hf LOCAL_VERIFIER_PATH=models/deberta-stage2 RETRIEVER_MODEL=models/retriever-veriloop"
echo "Then calibrate the cascade: python -m training.calibrate collect ... && python -m training.calibrate fit"
