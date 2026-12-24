"""Exercise independent coding chats through the loopback adapter."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.request

WORDS = ("amber", "silver", "maple", "copper")
NAMES = ("north", "south", "east", "west")
MODEL = "deepseek-v4.1-flash-1214"


def tools():
    return [dict(type="function", function=dict(
        name=f"job_{i:03d}", description=f"Look up a status record in project group {i}. Use the exact job identifier from the registry.",
        parameters=dict(type="object", properties=dict(job_id=dict(type="string", description="Identifier to find"),
                                                       verbose=dict(type="boolean", description="Return additional details")),
                        required=["job_id"]))) for i in range(85)]


def request(url, identity, messages, tag, word, barrier, *, limit=32, seed=None):
    body = dict(model=MODEL, messages=messages, tools=tools(), temperature=0, reasoning_effort="none", max_tokens=limit,
                stream=True, stream_options=dict(include_usage=True))
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(url+"/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    conn = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if barrier is not None:
        barrier.wait(timeout=10)
    start = time.monotonic()
    first = usage = reason = None
    answer = ""
    with conn.open(req, timeout=1200) as res:
        for line in res:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                piece = choice["delta"].get("content") or ""
                answer += piece
                if piece.strip() and first is None:
                    first = time.monotonic()
                reason = choice["finish_reason"] or reason
            usage = data.get("usage") or usage
        else:
            raise RuntimeError("truncated response")
    if not usage or first is None:
        raise RuntimeError("missing timing or usage")
    return dict(submitted=start, first=first, client=identity, tag=tag, expected=word, result=answer, match=answer.strip()==word,
                reason=reason, ttft=first-start, wall=time.monotonic()-start, prompt=usage["prompt_tokens"],
                cache=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18082/v1")
    p.add_argument("--width", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    tags = ["seed", "repeat", "follow", "branch", "resume", "follow", "branch", "resume"]
    histories = [[dict(role="system", content=f"You are the {name} coding assistant. Follow short instructions exactly. Only use a tool if explicitly requested.")] for name in NAMES]
    rows = []
    with args.output.open("x") as log, ThreadPoolExecutor(args.width) as pool:
        for turn, tag in enumerate(tags):
            tasks = []
            barrier = threading.Barrier(args.width)
            for i in range(args.width):
                word = WORDS[i]
                messages = histories[i].copy()
                if tag in ("seed", "repeat"):
                    messages = messages[:1]
                    text = f"{word} is my project code. Respond with only that lowercase word."
                elif tag == "resume":
                    text = "What was my first project code? Give that word only."
                else:
                    if tag == "branch":
                        messages = messages[:1]
                    word = ("river", "green", "gold", "lemon")[(i+turn)%4]
                    text = f"Copy the following word in lowercase with no other text or punctuation. The word is {word}."
                messages.append(dict(role="user", content=text))
                tasks.append(pool.submit(request, args.url, i, messages, tag, word, barrier))
                if tag not in ("branch", "repeat"):
                    histories[i] = messages
            group = [f.result() for f in tasks]
            for row in group:
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)
                if tag not in ("branch", "repeat"):
                    histories[row["client"]].append(dict(role="assistant", content=row["result"]))
            print(time.ctime(), tag, [round(r["ttft"], 3) for r in group], [r["cache"] for r in group],
                  [r["result"] for r in group if not r["match"]], flush=True)
    for kind in set(tags):
        print(kind, statistics.median(r["ttft"] for r in rows if r["tag"] == kind))
    if not all(r["match"] and r["reason"] == "stop" for r in rows):
        raise RuntimeError("chat isolation or response mismatch")


if __name__ == "__main__":
    main()
