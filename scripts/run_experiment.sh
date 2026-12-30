#!/usr/bin/env bash
# Baseline -> QLoRA training -> evaluation for one model size. Safe to re-run after a crash.
# usage: run_experiment.sh 3b|7b [train options...]
set -euo pipefail
size="$1"; shift
cd "$(dirname "$0")/.."
export PYTHONPATH=src
py=~/allm/train/bin/python
model=~/allm/models/qwen${size}-bnb4
run=~/allm/runs/$size
batch=$([ "$size" = 3b ] && echo 16 || echo 8)
mkdir -p "$run" results/predictions
$py scripts/generate.py --model "$model" --batch "$batch" --out "results/predictions/${size}_base.jsonl"
[ -f "$run/train_summary.json" ] || $py scripts/train.py --model "$model" --out "$run" "$@"
cp "$run/train_log.jsonl" "results/train_${size}_log.jsonl"
cp "$run/train_summary.json" "results/train_${size}_summary.json"
$py scripts/generate.py --model "$model" --adapter "$run/adapter" --batch "$batch" --out "results/predictions/${size}_qlora.jsonl"
echo "EXPERIMENT $size DONE"
