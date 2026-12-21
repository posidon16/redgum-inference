"""Compare four overlapping top-p streams against the same seeded requests in isolation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

from bench_concurrent import client, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18081/v1")
    p.add_argument("--reference", type=Path, help="Previously measured isolated requests")
    p.add_argument("--tokens", type=int, default=256)
    args = p.parse_args()
    cases = json.loads(Path(__file__).with_name("concurrent_cases.json").read_text())
    for i, case in enumerate(cases):
        case["body"].update(temperature=.75, top_p=.95, seed=17531+i)
    with args.output.open("x") as out:
        if args.reference:
            isolated = json.loads(args.reference.read_text().splitlines()[0])["isolated"]
        else:
            isolated = [client(args.url, c, args.tokens, threading.Barrier(1), 0) for c in cases]
        print(json.dumps(dict(isolated=isolated)), file=out, flush=True)
        barrier = threading.Barrier(len(cases))
        with ThreadPoolExecutor(len(cases)) as pool:
            tasks = [pool.submit(client, args.url, c, args.tokens, barrier, 0) for c in cases]
            rows = [task.result() for task in tasks]
        keys = ["tag", "prompt", "completion", "reason", "text_sha256"]
        reference = {r["tag"]: r for r in isolated}
        matches = [all(row[k] == reference[row["tag"]][k] for k in keys) for row in rows]
        metrics = summary(rows)
        print(json.dumps(dict(metrics=metrics, rows=rows, matches=matches)), file=out)
        print(time.ctime(), matches, metrics)
        if not all(matches) or not metrics["shared_s"]:
            raise RuntimeError("missing overlap or drift in sampled responses")


if __name__ == "__main__":
    main()
