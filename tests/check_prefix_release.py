"""Check that a no-cache completion leaves no reusable prefix on the worker."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import urllib.request


def call(i, reuse, barrier):
    prompt = [31278, 566, 12740, 16+i] * 128
    body = dict(prompt=prompt, max_tokens=8, temperature=0, cache_prompt=reuse)
    req = urllib.request.Request("http://127.0.0.1:18081/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    conn = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    barrier.wait(timeout=10)
    with conn.open(req, timeout=180) as resp:
        result = json.load(resp)
    assert result["usage"]["prompt_tokens"] == len(prompt)
    return result["choices"][0], result["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        control = None
        for reuse, expected in [(False, 0), (True, 0), (True, 512), (False, 0), (True, 0)]:
            barrier = threading.Barrier(4)
            tasks = [pool.submit(call, i, reuse, barrier) for i in range(4)]
            replies, hits = zip(*(task.result() for task in tasks))
            print("cache_prompt", reuse, "cached", hits, flush=True)
            if control is None:
                control = replies
            if replies != control or hits != (expected,)*4:
                raise RuntimeError("unexpected completion or stale prefix reuse")
