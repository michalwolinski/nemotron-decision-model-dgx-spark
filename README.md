# Nemotron 3.5 Decision on a DGX Spark

Scripts and raw results for [Nemotron 3.5 Decision on a DGX Spark: A Model That Scores Options, Measured](https://wolinski.com/blog/nemotron-decision-model-dgx-spark.html)
by [Michał Woliński](https://wolinski.com).

Measured in December 2026 on one NVIDIA DGX Spark (GB10, 121 GB unified memory) with the vLLM image
`vllm/vllm-openai:nemotron-3.5-decision-8b`, version `0.35.0rc1.dev724+g910d7541d`
(`vllm/vllm-openai@sha256:5a518e6015c5a32d379bb63d1c6ec8786ff9f540199c9da49ef7660ec0ffc2cc`, [vllm-version.txt](runs/vllm-version.txt)).
The machine was shared with other work, so timed runs were started only when the GPU was idle ([NOTES.txt](runs/NOTES.txt) logs the utilisation before and after each run).
Other vLLM builds, GPUs or checkpoint revisions can give other numbers.

## Layout

| Path | What it is |
|---|---|
| `bench/tickets.jsonl` | the 1,000 support tickets of the [small language models article](https://github.com/michalwolinski/small-language-models-edge) with the expected category, priority and language |
| `bench/holdout.jsonl` | 60 tickets I wrote after seeing the model's errors and after the wording fix (20 per language) |
| `bench/nd_run.py` | sends each ticket as one `/v1/systemone` request with three `choice` questions and stores choices, probabilities, confidence and latency |
| `bench/serve.sh` | starts and stops the vLLM container for one checkpoint |
| `bench/run_ckpt.sh`, `bench/run_wording.sh` | the runs of the article, one script per group |
| `bench/latency_probe.py` | one, two and three questions per request, default and throughput layout, 300 requests each |
| `bench/nd_report.py` | recomputes every number from `runs/*.jsonl` and writes `runs/summary.json` |
| `runs/` | the raw output: one `.jsonl` per run with its `.meta.json`, the two latency probes, `NOTES.txt`, `summary.json`, the model's `config.json` |
| `runs/other/` | the runs of the other models, copied from the [earlier repository](https://github.com/michalwolinski/small-language-models-edge) (commit `c494180`) |

## Recompute the numbers (no GPU needed)

```sh
python3 bench/nd_report.py      # Python 3, standard library only; rewrites runs/summary.json
git diff --stat runs/summary.json   # empty: the committed summary is what the script produces
```

## Run it again (needs a Blackwell GPU and Docker)

The checkpoints, at the revisions used:

```sh
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --revision ef1a265d1bb1cf78685ef48cf249a9e3e0b28535 \
  --local-dir ~/nemotron-decision/models/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 --revision 23d5cfcfa6df559b92b1d4be81c7d980055f829e \
  --local-dir ~/nemotron-decision/models/NVIDIA-Nemotron-3.5-Decision-8B-BF16
```

Then, per checkpoint (the NVFP4 server takes about 7 minutes to start, BF16 about 75 seconds):

```sh
bench/serve.sh start nvfp4          # or bf16; --gpu-memory-utilization is 0.25 because the Spark was shared
bench/run_ckpt.sh nvfp4             # sequential runs, repeat, throughput layout, concurrency 32
bench/run_wording.sh nvfp4          # the wording variants on the 1,000 tickets and on the holdout
python3 bench/latency_probe.py --model NVIDIA-Nemotron-3.5-Decision-8B-NVFP4 --out runs/latency-nvfp4.json
bench/serve.sh stop
```

`serve.sh` removes only the container it names (`nd-vllm`). `run_ckpt.sh` and `run_wording.sh` change into the repository root themselves and expect the server to be up.

## Claim to file

| Claim in the article | Where to see it |
|---|---|
| All three fields right on 1,000 tickets: BF16 98.3 %, NVFP4 95.3 % | [bf16-default-c1.jsonl](runs/bf16-default-c1.jsonl), [nvfp4-default-c1.jsonl](runs/nvfp4-default-c1.jsonl), `summary.json` → `runs` |
| Claude Haiku 5.5 92.2 %, Apple Foundation Models 37.5 %, Llama 3.2 3B 32.2 % on the same three fields | [runs/other/](runs/other), `summary.json` → `other_models` |
| Option ids as the only description: 64.6 % (BF16) and 64.3 % (NVFP4) | [bf16-wording-bare-c32.jsonl](runs/bf16-wording-bare-c32.jsonl), [nvfp4-wording-bare-c32.jsonl](runs/nvfp4-wording-bare-c32.jsonl) |
| Holdout with the default wording 90.0 % / 91.7 %, with the rewritten "normal" option 100 % / 100 % | `runs/*-holdout-default.jsonl`, `runs/*-holdout-neutral-priority.jsonl` |
| Cutoff 0.9 on the lowest confidence keeps 840 (BF16) and 824 (NVFP4) tickets with none wrong; every wrong answer (17 and 47) goes on | `summary.json` → `escalation`, `escalation_split` |
| 4-bit costs 3.0 points; 38 tickets get a different choice | `summary.json` → `checkpoint_diff` |
| Throughput layout: NVFP4 94.7 %, BF16 94.4 %, median 57.4 ms for NVFP4 | [nvfp4-throughput-c1.jsonl](runs/nvfp4-throughput-c1.jsonl), [bf16-throughput-c1.jsonl](runs/bf16-throughput-c1.jsonl), `summary.json` → `layout_diff_nvfp4` |
| Median latency for one question 39.8 ms (NVFP4), 105.0 ms (BF16) | [latency-nvfp4.json](runs/latency-nvfp4.json), [latency-bf16.json](runs/latency-bf16.json) |
| Concurrency 32: 15.5 tickets/s (NVFP4), 8.7 (BF16) | [nvfp4-default-c32.jsonl](runs/nvfp4-default-c32.jsonl), [bf16-default-c32.jsonl](runs/bf16-default-c32.jsonl) |
| Lower bound on the time to read the weights: 7.09 GB at 273 GB/s = 26 ms | `summary.json` → `weights_gb`, `spark_bandwidth_gb_s`, `floor_ms`; [config-bf16.json](runs/config-bf16.json) for the two embedding tables |

The model cards are not copied here; the article cites them. The cards and `config.json` belong to NVIDIA; the checkpoints are under the OpenMDW-1.1 licence they carry.

## Author

[Michał Woliński](https://wolinski.com), developer. Code under the [MIT licence](LICENSE).
