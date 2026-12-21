"""Compare identical chat prompts and per-request random seeds on two local workers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

from bench_concurrent import client

TEMPERATURES = (0, 0.2, 0.5, 0.7, 1.0)
EFFORTS = ("none", "medium")
ROOT = Path(__file__).resolve().parents[1]


def cases(tokenizer):
    sys.path.insert(0, str(ROOT / "server"))
    from serve import Formatter
    fmt = Formatter(tokenizer)
    examples = json.loads((ROOT / "tests/concurrent_cases.json").read_text())
    questions = [examples[i]["body"]["messages"][0]["content"] for i in (0, 1)]
    questions.append("A server has 8 independent workers. Jobs arrive in batches of 3 every 2 seconds. "
                     "Each job takes exactly 5 seconds. Starting empty at time zero, determine whether "
                     "the queue is bounded. Prove your answer, work out the repeating schedule and "
                     "generalize to arbitrary integer parameters with detailed examples.")
    for effort in EFFORTS:
        for i, (name, question) in enumerate(zip(("code", "prose", "math"), questions)):
            prompt = fmt.template.render(messages=[dict(role="user", content=question)],
                                         enable_thinking=effort != "none", reasoning_effort=effort,
                                         add_generation_prompt=True)
            ids = fmt.tok.encode(prompt, add_special_tokens=False).ids
            yield dict(tag=name, tokens=len(ids), effort=effort,
                       digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                       body=dict(prompt=ids, top_p=1.0, seed=17531+i))


def summarize(rows):
    for effort in EFFORTS:
        for t in TEMPERATURES:
            group = [r for r in rows if r["effort"] == effort and r["temperature"] == t]
            if not group:
                continue
            speed = sum(r["completion"]-1 for r in group) / sum(r["seconds"] for r in group)
            print(effort, t, {r["tag"]: round(r["speed"], 2) for r in group}, "pooled", round(speed, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18081/v1")
    args = parser.parse_args()
    inputs = list(cases(args.tokenizer))
    reference = []
    if args.reference:
        reference = list(map(json.loads, args.reference.read_text().splitlines()))
        if len(reference) != len(TEMPERATURES)*len(inputs):
            parser.error("incomplete reference")
    rows = []
    differences = 0
    with args.output.open("x") as log:
        client(args.url, dict(inputs[0], body=dict(inputs[0]["body"], temperature=0)),
               32, threading.Barrier(1), 0)
        for t in TEMPERATURES:
            for case in inputs:
                body = dict(case["body"], temperature=t)
                key = dict(tag=case["tag"], temperature=t, effort=case["effort"], seed=body["seed"],
                           top_p=body["top_p"], limit=args.tokens, digest=case["digest"])
                if reference:
                    ref = reference[len(rows)]
                    if any(ref[k] != v for k, v in key.items()):
                        raise ValueError("inputs or settings changed")
                r = client(args.url, dict(case, body=body), args.tokens, threading.Barrier(1), 0)
                seconds = r["server"]["decode_seconds"]
                row = dict(key, seconds=seconds, speed=(r["completion"]-1)/seconds,
                           prompt_seconds=r["server"]["prompt_seconds"], wall=r["duration"],
                           **{k: r[k] for k in ("prompt", "completion", "reason", "text_sha256", "ttft")})
                if reference:
                    row["matched"] = all(row[k] == ref[k] for k in ("text_sha256", "reason", "completion", "prompt"))
                    differences += int(not row["matched"])
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                print(time.ctime(), t, case["effort"], case["tag"], row["completion"],
                      round(row["speed"], 2), row.get("matched", ""), flush=True)
    summarize(rows)
    if differences:
        raise SystemExit(f"{differences} responses differ from reference")


if __name__ == "__main__":
    main()
