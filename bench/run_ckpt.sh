#!/usr/bin/env bash
# Full set of runs for the checkpoint that is currently served. Usage: run_ckpt.sh nvfp4|bf16
# Records GPU utilisation of the host before and after each run (the Spark is shared) in runs/NOTES.txt.
set -uo pipefail
cd "$(dirname "$0")/.."
CK=$1
case $CK in nvfp4) MODEL=NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 ;; bf16) MODEL=NVIDIA-Nemotron-3.5-Decision-8B-BF16 ;; esac
util() { for i in 1 2 3 4 5; do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits; sleep 0.3; done | tr '\n' ' '; }
run() { # label, args...
  local label=$1; shift
  echo "$(date +%T) $CK $label: gpu util before: $(util)" >> runs/NOTES.txt
  python3 bench/nd_run.py --model $MODEL --out runs/$CK-$label.jsonl "$@" >> runs/NOTES.txt
  echo "$(date +%T) $CK $label: gpu util after:  $(util)" >> runs/NOTES.txt
}
run default-c1 --concurrency 1
run default-c1-repeat --concurrency 1
run throughput-c1 --layout throughput --concurrency 1
run default-c32 --concurrency 32
echo "$(date +%T) $CK containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> runs/NOTES.txt
