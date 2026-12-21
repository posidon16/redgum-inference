"""Disconnect during a full reservation, then time a queued short request."""
import http.client
import json
import time


def send(body):
    conn = http.client.HTTPConnection("127.0.0.1", 18081, timeout=400)
    conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError(response.status)
    return conn, response


if __name__ == "__main__":
    # A competing request cannot be admitted until this full reservation is released.
    conn, response = send(dict(prompt=[31278, 566, 12740, 16]*65535, max_tokens=4,
                               stream=True, cache_prompt=False))
    time.sleep(1.)
    response.close()
    conn.close()
    start = time.monotonic()
    conn, response = send(dict(prompt="The capital of Australia is", max_tokens=8,
                               cache_prompt=False, temperature=0))
    data = json.load(response)
    response.close()
    conn.close()
    elapsed = time.monotonic()-start
    print(time.ctime(), "queued request completed in", round(elapsed, 3), "seconds",
          data.get("usage"), flush=True)
    if not data.get("usage", {}).get("completion_tokens") or elapsed >= 60:
        raise RuntimeError("full reservation was not released promptly after disconnect")
