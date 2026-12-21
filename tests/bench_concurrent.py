"""Compare streaming clients using independently generated requests and a common wall clock."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time
import urllib.request


def percentile(items, quantile):
    if not items:
        return None
    values = sorted(items)
    return values[round((len(values)-1)*quantile)]


def client(url, case, limit, barrier, offset):
    body = dict(case["body"], max_tokens=limit, stream=True, stream_options={"include_usage": True},
                cache_prompt=False, model="deepseek-v4.1-flash-1214")
    endpoint = "chat/completions" if "messages" in body else "completions"
    req = urllib.request.Request(url+"/"+endpoint, json.dumps(body).encode(), {"Content-Type": "application/json"})
    conn = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    barrier.wait(timeout=10)
    if offset:
        time.sleep(offset)
    start = time.monotonic()
    chunks, stamps = [], []
    usage = timing = reason = None
    with conn.open(req, timeout=900) as res:
        for line in res:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                text = choice.get("text") or choice.get("delta", {}).get("content")
                if text:
                    stamps.append(time.monotonic())
                    chunks.append(text)
                reason = choice.get("finish_reason") or reason
            if data.get("usage"):
                timing, usage = data["timings"], data["usage"]
        else:
            raise RuntimeError("truncated response")
    end = time.monotonic()
    if not stamps or not usage or not timing or timing["cache_n"] or usage["prompt_tokens"] != case["tokens"]:
        raise RuntimeError("missing or inconsistent stream metadata")
    count = usage["completion_tokens"]
    if not (1 < count <= limit and reason in ("stop", "length")):
        raise RuntimeError("bad completion length or stop condition")
    gaps = [b-a for a,b in zip(stamps, stamps[1:])]
    return dict(tag=case["tag"], start=start, first=stamps[0], end=end, ttft=stamps[0]-start,
                duration=end-start, completion=count, reason=reason, prompt=usage["prompt_tokens"],
                server=timing, client_decode=(count-1)/(end-stamps[0]), fragments=len(stamps),
                gap_p95=percentile(gaps, .95), gap_max=max(gaps, default=0),
                text_sha256=hashlib.sha256("".join(chunks).encode()).hexdigest(), stamps=stamps)


def summary(rows):
    begin = min(r["start"] for r in rows)
    finish = max(r["end"] for r in rows)
    first = min(r["first"] for r in rows)
    shared = max(0., min(r["end"] for r in rows) - max(r["first"] for r in rows))
    joint = {}
    times = [r["server"].get("local_token_groups") for r in rows]
    if all(times):
        begin_all = max(t[0][0] for t in times)
        end_all = min(t[-1][0] for t in times)
        if end_all > begin_all:
            def at(t, when):
                return max(c for s,c in t if s <= when)
            actual = [(at(t, end_all)-at(t, begin_all))/(end_all-begin_all) for t in times]
            joint = dict(joint_s=end_all-begin_all, joint_decode=sum(actual),
                         joint_users=[round(x, 2) for x in actual])
    return dict(**joint, wall=finish-begin, shared_s=shared, n=len(rows),
                output_per_s=sum(r["completion"] for r in rows)/(finish-begin),
                group_decode=sum(r["completion"]-1 for r in rows)/(finish-first),
                ttft50=statistics.median(r["ttft"] for r in rows),
                ttft95=percentile([r["ttft"] for r in rows], .95),
                users=[round(r["client_decode"], 2) for r in rows],
                counts=[r["completion"] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--url", default="http://127.0.0.1:18081/v1")
    ap.add_argument("--check-reference", action="store_true", help="Require the included v0.2.0 512-token greedy results")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--stagger", type=float, default=0.)
    ap.add_argument("--widths", nargs="+", type=int, choices=range(1,5), default=[1,2,3,4])
    ap.add_argument("--tags", nargs="+", default=["general-typescript-768-1","general-fiction-768-1",
                                                "general-sql-768-1","general-explain-768-1"])
    args = ap.parse_args()
    cases = {x["tag"]: x for x in json.loads(args.cases.read_text())}
    if len(args.tags) < max(args.widths):
        ap.error("too few tags for requested clients")
    if args.tokens <= 1 or args.rounds < 1 or args.stagger < 0:
        ap.error("invalid token count, rounds or stagger")
    if args.check_reference and (args.tokens != 512 or any("v02_reference" not in cases[t] for t in args.tags)):
        ap.error("reference comparison requires tests/concurrent_cases.json and 512 tokens")
    with args.output.open("x") as log, ThreadPoolExecutor(4) as pool:
        for rep in range(args.rounds):
            for width in args.widths:
                barrier = threading.Barrier(width)
                reqs = [pool.submit(client, args.url, cases[t], args.tokens, barrier, i*args.stagger)
                        for i,t in enumerate(args.tags[:width])]
                rows = [req.result() for req in reqs]
                metrics = summary(rows)
                print(json.dumps(dict(rep=rep, metrics=metrics, rows=rows)), file=log, flush=True)
                print(time.ctime(),rep,metrics,flush=True)
                if args.check_reference:
                    for row in rows:
                        ref = cases[row["tag"]]["v02_reference"]
                        if (row["completion"] != ref["tokens"] or row["reason"] != ref["reason"]
                                or row["text_sha256"] != ref["text_sha256"]):
                            raise RuntimeError(f"serial reference mismatch for {row['tag']}")


if __name__ == "__main__":
    main()
