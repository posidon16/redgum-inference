"""Measure complete medium-thinking replies and time to the first visible answer.

Use the local worker on 18081 with v0.4 defaults, with no other traffic.
Record metrics and output digests only. Never execute generated code.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from bench_temperature import TEMPERATURES

TASKS = {
    "code": "Write a short Python function merge_intervals(intervals) to merge overlapping closed "
            "integer intervals. Do not mutate the input. Include three assert examples. Code only.",
    "prose": "Write one paragraph of about 120 words describing sunrise over a Tasmanian fishing "
             "village from a lighthouse keeper's perspective.",
    "math": "What is the least positive integer that leaves remainder 2 when divided by 5 and "
            "remainder 3 when divided by 7? Explain the solution in at most four sentences."
}


def measure(name, prompt, seed, temperature):
    data = dict(model="deepseek-v4.1-flash-1214", messages=[dict(role="user", content=prompt)],
                temperature=temperature, seed=seed, stream=True, stream_options=dict(include_usage=True),
                max_tokens=2048, cache_prompt=False)
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request("http://127.0.0.1:18081/v1/chat/completions", json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    first = visible = finish = usage = timing = None
    digest = hashlib.sha256()
    start = time.monotonic()
    with http.open(req, timeout=420) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage, timing = event["usage"], event["timings"]
            for choice in event["choices"]:
                delta = choice["delta"]
                text = delta.get("content") or ""
                elapsed = time.monotonic()-start
                if first is None and (text or delta.get("reasoning_content")):
                    first = elapsed
                if visible is None and text.strip():
                    visible = elapsed
                digest.update(text.encode())
                finish = choice.get("finish_reason") or finish
        else:
            raise RuntimeError("unfinished stream")
    wall = time.monotonic()-start
    if not first or not usage or not finish or timing["cache_n"]:
        raise RuntimeError("missing data or reused prompt")
    return dict(task=name, temperature=temperature, seed=seed, first=first, answer=visible, wall=wall,
                completion=usage["completion_tokens"], seconds=timing["decode_seconds"],
                reasoning=usage["completion_tokens_details"]["reasoning_tokens"], finish=finish,
                answer_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as log:
        for t in TEMPERATURES:
            for i, (name, prompt) in enumerate(TASKS.items()):
                row = measure(name, prompt, 8500+i, t)
                print(json.dumps(row), file=log, flush=True)
                print(t, name, row["finish"], row["completion"], row["reasoning"], row["answer"], flush=True)


if __name__ == "__main__":
    main()
