#!/usr/bin/env bash
# Wording experiments on the checkpoint that is served. Usage: run_wording.sh nvfp4|bf16
set -uo pipefail
cd "$(dirname "$0")/.."
CK=$1
case $CK in nvfp4) MODEL=NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 ;; bf16) MODEL=NVIDIA-Nemotron-3.5-Decision-8B-BF16 ;; esac
for w in neutral-priority neutral-category; do
  echo "$(date +%T) $CK main wording $w util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" >> runs/NOTES.txt
  python3 bench/nd_run.py --model $MODEL --wording $w --concurrency 32 --out runs/$CK-wording-$w-c32.jsonl >> runs/NOTES.txt
done
for w in default bare neutral neutral-priority; do
  echo "$(date +%T) $CK holdout wording $w util $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)" >> runs/NOTES.txt
  python3 bench/nd_run.py --model $MODEL --wording $w --tickets holdout.jsonl --concurrency 4 --warmup 2 --out runs/$CK-holdout-$w.jsonl >> runs/NOTES.txt
done
