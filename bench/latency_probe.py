#!/usr/bin/env python3
"""Latency of one request by number of questions (1, 2, 3) and attention layout, sequential client, 300 requests each.

    python3 latency_probe.py --model NAME --out ../runs/latency-nvfp4.json
Questions are taken in order category, priority, language from nd_run.QUESTIONS; tickets t0000..t0299 of the main set.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nd_run import QUESTIONS, post  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tickets = [json.loads(l) for l in (Path(__file__).parent / "tickets.jsonl").read_text().splitlines()][:300]
names = list(QUESTIONS)
res = {}
for layout in ("default", "throughput"):
    for n in (1, 2, 3):
        extra = {"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}} if layout == "throughput" else {}
        qs = {k: QUESTIONS[k] for k in names[:n]}
        for t in tickets[:10]:
            post(a.url, {"model": a.model, "state": {"ticket": t["text"]}, "questions": qs, **extra})
        secs, toks = [], []
        for t in tickets:
            data, s = post(a.url, {"model": a.model, "state": {"ticket": t["text"]}, "questions": qs, **extra})
            secs.append(s * 1000)
            toks.append(data["usage"]["input_tokens"])
        ss = sorted(secs)
        res[f"{layout}-{n}q"] = {"requests": len(ss), "median_ms": round(st.median(ss), 1), "p95_ms": round(ss[int(.95 * len(ss)) - 1], 1), "p99_ms": round(ss[int(.99 * len(ss)) - 1], 1),
                                 "min_ms": round(ss[0], 1), "input_tokens_median": st.median(toks)}
        print(layout, n, res[f"{layout}-{n}q"], flush=True)
Path(a.out).write_text(json.dumps(res, indent=1))
