"""Run a queue of independent greedy requests, replacing clients as soon as they finish."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import queue
import statistics
import threading
import time

from bench_concurrent import client, percentile


def intervals(results):
    """Classify time and output groups by the number of simultaneous decoders."""
    events = []
    for index, row in enumerate(results):
        groups = row["server"]["local_token_groups"]
        if groups[0][1] != 1 or groups[-1][1] != row["completion"]:
            raise ValueError("invalid response groups")
        events.append((groups[0][0], index, 0, False))
        for (t0, a), (t1, b) in zip(groups, groups[1:]):
            if b <= a or t0 > t1:
                raise ValueError("invalid response timeline")
            events.append((t1, index, b-a, b == row["completion"]))
    active = set()
    last = min(events)[0]
    elapsed, tokens = {}, {}
    for now, index, issued, finished in sorted(events):
        if active:
            width = len(active)
            elapsed[width] = elapsed.get(width, 0.) + now-last
            tokens[width] = tokens.get(width, 0) + issued
        if issued == 0:
            active.add(index)
        elif index not in active:
            raise ValueError("missing first token")
        if finished:
            active.remove(index)
        last = now
    if active:
        raise ValueError("unfinished streams")
    return {k: dict(seconds=v, tokens=tokens[k], rate=tokens[k]/v if v else None)
            for k,v in elapsed.items()}


def check(row, case, reference):
    if reference:
        path = reference / (case["tag"]+".json")
        if path.parent.resolve() != reference.resolve():
            raise ValueError("invalid fixture tag")
        control = json.loads(path.read_text())
        expected = (hashlib.sha256(control["text"].encode()).hexdigest(),
                    control["usage"]["completion_tokens"], control["reason"])
    else:
        control = case["v02_reference"]
        expected = (control["text_sha256"], control["tokens"], control["reason"])
    return (row["text_sha256"], row["completion"], row["reason"]) == expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18081/v1")
    p.add_argument("--width", type=int, choices=range(1, 5), default=4)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--reference", type=Path, help="Serial suite directory with one control file per tag")
    args = p.parse_args()
    work = queue.Queue()
    for case in json.loads(args.cases.read_text())*args.cycles:
        work.put(case)
    if work.qsize() < args.width:
        p.error("insufficient cases")
    start = threading.Barrier(args.width)
    rows = []
    lock = threading.Lock()
    with args.output.open("x") as f:
        def lane(i):
            ready = start
            while True:
                try:
                    case = work.get_nowait()
                except queue.Empty:
                    return
                limit = case["body"]["max_tokens"] if args.reference else case["v02_reference"]["tokens"]
                row = client(args.url, case, limit, ready, 0)
                row.update(match=check(row, case, args.reference), lane=i)
                with lock:
                    rows.append(row)
                    print(json.dumps(row), file=f, flush=True)
                    print(time.ctime(), len(rows), i, row["tag"], row["match"], round(row["ttft"], 3),
                          round(row["client_decode"], 2), flush=True)
                ready = threading.Barrier(1)
        with ThreadPoolExecutor(args.width) as pool:
            list(pool.map(lane, range(args.width)))
    wall = max(r["end"] for r in rows)-min(r["start"] for r in rows)
    metrics = dict(n=len(rows), matches=sum(r["match"] for r in rows), wall=wall,
                   total_generated_per_s=sum(r["completion"] for r in rows)/wall,
                   ttft50=statistics.median(r["ttft"] for r in rows),
                   ttft95=percentile([r["ttft"] for r in rows], .95),
                   max_gap=max(r["gap_max"] for r in rows))
    if all(r["server"].get("local_token_groups") for r in rows):
        metrics["decoders"] = intervals(rows)
    print(json.dumps(metrics))
    if metrics["matches"] != len(rows):
        raise RuntimeError("serial response mismatch")


if __name__ == "__main__":
    main()
