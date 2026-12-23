"""Require distinct screenshot answers on four simultaneous adapter requests."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import urllib.request
from vision_screens import make


def query(index, barrier):
    data = base64.b64encode(make((640, 480), index)).decode()
    content = [dict(type="image_url", image_url=dict(url="data:image/png;base64,"+data)),
               dict(type="text", text="What is the error code? Respond with just the code including the letter.")]
    body = dict(model="deepseek-v4.1-flash-1214", temperature=0, reasoning_effort="none", max_tokens=12,
                messages=[dict(role="user", content=content)])
    req = urllib.request.Request("http://127.0.0.1:18082/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    barrier.wait(timeout=10)
    with http.open(req, timeout=180) as response:
        data = json.load(response)
    return data["choices"][0]["message"]["content"].strip(), data["usage"]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for order in ([0, 1, 2, 3], [3, 2, 1, 0], [5, 4, 7, 6]):
            barrier = threading.Barrier(4)
            jobs = [pool.submit(query, i, barrier) for i in order]
            results = [f.result() for f in jobs]
            print(results, flush=True)
            if [r[0] for r in results] != [f"E{323+i}" for i in order]:
                raise RuntimeError("screenshot answer mismatch")
