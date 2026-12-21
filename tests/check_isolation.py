"""Verify sampled and greedy output, client disconnects and slot reuse on localhost."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading
import time
import urllib.request


def request(i, url, barrier=None, cancel=False):
    body = dict(prompt=f"Write 40 distinct names for project number {i+7}.\n1.", max_tokens=96,
                temperature=0.75 if i % 2 else 0, top_p=.95, seed=3191+i, stream=True,
                cache_prompt=False, stream_options=dict(include_usage=True))
    req = urllib.request.Request(url+"/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    conn = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if barrier:
        barrier.wait(timeout=5)
    chunks = []
    usage = reason = None
    with conn.open(req, timeout=300) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                chunks.append(choice.get("text") or "")
                reason = choice.get("finish_reason") or reason
                if cancel and len(chunks) >= 4:
                    return None
            usage = data.get("usage") or usage
        else:
            raise RuntimeError("truncated stream")
    if not usage or usage["completion_tokens"] <= 4 or not reason:
        raise RuntimeError("incomplete response")
    return hashlib.sha256("".join(chunks).encode()).hexdigest(), usage, reason


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:18081/v1")
    args = p.parse_args()
    ref = [request(i, args.url) for i in range(4)]
    print(time.ctime(), "serial", [x[0][:10] for x in ref], flush=True)
    with ThreadPoolExecutor(4) as pool:
        for cancel in [-1, 1, 2, -1]:
            barrier = threading.Barrier(4)
            jobs = [pool.submit(request, i, args.url, barrier, i==cancel) for i in range(4)]
            values = [job.result() for job in jobs]
            matches = [x == (None if i==cancel else ref[i]) for i,x in enumerate(values)]
            print(time.ctime(), "disconnect", cancel, "matches", matches, flush=True)
            if not all(matches):
                raise RuntimeError("concurrent response drift")


if __name__ == "__main__":
    main()
