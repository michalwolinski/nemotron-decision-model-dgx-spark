#!/usr/bin/env python3
"""Runs the 1,000 support tickets of the small-language-models article through Nemotron 3.5 Decision on a vLLM /v1/systemone endpoint.

Each ticket becomes one request with three `choice` questions (category, priority, language). The answer options carry the same
rules as the instructions the generating models got in that article (bench/task.py there). order_id is not asked: a decision model
scores options, it does not extract text.

    python3 nd_run.py --url http://127.0.0.1:8000 --model NAME --out ../runs/nvfp4-default-c1.jsonl [--layout throughput] [--concurrency 1] [--limit N]
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent

QUESTIONS = {
    "category": {
        "type": "choice",
        "instructions": "What does the customer ask for?",
        "criteria": {
            "delivery": "Where an order is, or a missing parcel",
            "refund": "Money back",
            "billing": "Charges and invoices",
            "technical": "The app, the website or logging in",
            "other": "Anything else",
        },
    },
    "priority": {
        "type": "choice",
        "instructions": "How urgent is the ticket?",
        "criteria": {
            "high": "The customer says it is urgent or needs it soon",
            "low": "The customer says there is no rush",
            "normal": "Anything else",
        },
    },
    "language": {
        "type": "choice",
        "instructions": "Which language is the ticket written in?",
        "criteria": {"pl": "Polish", "en": "English", "de": "German"},
    },
}


def variant(name: str) -> dict:
    """The same three questions with different option wording, to measure how much the wording matters."""
    import copy
    q = copy.deepcopy(QUESTIONS)
    if name == "default":
        return q
    if name == "bare":  # the option id is the only description
        for question in q.values():
            question["criteria"] = {k: k for k in question["criteria"]}
        return q
    if name == "neutral-priority":  # only the priority fix: it says nothing about the data
        q["priority"]["criteria"]["normal"] = "The customer mentions no deadline and does not say there is no rush"
        return q
    if name == "neutral-category":  # only the category fix: it names the two ambiguous templates of the main set
        q["category"]["criteria"]["other"] = "Any other request, for example about the account or about shipping options"
        return q
    if name == "neutral":  # 'normal' says what is true of the ticket instead of "anything else"
        q["priority"]["criteria"]["normal"] = "The customer mentions no deadline and does not say there is no rush"
        q["category"]["criteria"]["other"] = "Any other request, for example about the account or about shipping options"
        return q
    raise SystemExit(f"unknown wording {name}")


def post(url: str, body: dict, timeout: float = 120) -> tuple[dict, float]:
    req = urllib.request.Request(url + "/v1/systemone", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data, time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", choices=["default", "throughput"], default="default")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--wording", default="default")
    ap.add_argument("--tickets", default="tickets.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    tickets = [json.loads(line) for line in (HERE / a.tickets).read_text().splitlines()]
    if a.limit:
        tickets = tickets[: a.limit]
    questions = variant(a.wording)
    extra = {"read_kwargs": {"decision_attention_layout": "state_sees_no_questions"}} if a.layout == "throughput" else {}

    def ask(t: dict) -> dict:
        body = {"model": a.model, "state": {"ticket": t["text"]}, "questions": questions, **extra}
        data, secs = post(a.url, body)
        return {"id": t["id"], "seconds": round(secs, 5), "answers": data.get("answers"), "usage": data.get("usage")}

    for t in tickets[: a.warmup]:  # not recorded: first requests pay for lazy initialisation
        ask(t)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(ask, tickets))
    wall = time.perf_counter() - t0
    Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
    meta = {"layout": a.layout, "wording": a.wording, "concurrency": a.concurrency, "tickets": len(rows), "wall_s": round(wall, 3), "tickets_per_s": round(len(rows) / wall, 2), "model": a.model}
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
