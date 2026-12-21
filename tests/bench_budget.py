"""Check isolation with concurrent prompts reserving exact 128-aligned context extents."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time
import urllib.request


def make_cases(folder, width, extent, output, sustain=False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
    from serve import Formatter
    fmt = Formatter(folder)

    def encode(text):
        return fmt.tok.encode(text, add_special_tokens=False).ids

    cases = []
    for i, key in enumerate(("amber", "silver", "copper", "maple")[:width]):
        instruction = f"My repository codename is {key}. What is my repository codename? Return just that lowercase word."
        if sustain:
            topic = ("TypeScript CI runner", "build engineer mystery story",
                     "PostgreSQL ingestion service", "technical introduction to compilers")[i]
            instruction = (f"My project codename is {key}. Begin with just that lowercase word on a line of its own. "
                           f"Then write a 1500-word article about this topic: {topic}.")
        messages = [dict(role="system", content=f"You are assistant {i}. Follow the final instruction."),
                    dict(role="user", content="Below are archived build logs.\nSECTION_BREAK\n"+instruction)]
        raw = fmt.template.render(messages=messages, enable_thinking=False, add_generation_prompt=True)
        before, after = map(encode, raw.split("SECTION_BREAK"))
        pad = encode("".join(f"Job {j} on host {i} finished building library {j%9} successfully.\n" for j in range(401)))
        need = extent-output-len(before)-len(after)
        if need <= 0:
            raise ValueError("insufficient space in test context")
        ids = before + (pad*(1+need//len(pad)))[:need] + after
        assert len(ids)+output == extent
        cases.append((key, dict(prompt=ids, temperature=0, max_tokens=output, cache_prompt=False, stream=True,
                                stream_options=dict(include_usage=True))))
    return cases


def query(url, case, barrier):
    key, body = case
    conn = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url+"/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    barrier.wait(timeout=30)
    start = time.monotonic()
    usage = first = reason = timings = None
    output = ""
    with conn.open(req, timeout=2400) as res:
        for line in res:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                output += choice.get("text") or ""
                if first is None and output.strip():
                    first = time.monotonic()
                reason = choice.get("finish_reason") or reason
            if data.get("usage"):
                usage, timings = data["usage"], data["timings"]
        else:
            raise RuntimeError("truncated stream")
    if not usage or first is None or usage["prompt_tokens"] != len(body["prompt"]) or timings["cache_n"]:
        raise RuntimeError("invalid response metadata")
    return dict(expected=key, result=output, usage=usage, reason=reason, ttft=first-start,
                start=start, first=first, end=time.monotonic(), timings=timings)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Tokenizer folder")
    p.add_argument("output", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:18081/v1")
    p.add_argument("--width", type=int, choices=(1, 2, 4), default=4)
    p.add_argument("--extent", type=int, default=65536)
    p.add_argument("--reserve", type=int, default=32)
    p.add_argument("--sustain", action="store_true",
                   help="Request long answers, require the entire reserve and measure simultaneous decode")
    args = p.parse_args()
    if args.extent % 128 or not 0 < args.reserve < args.extent <= 262144:
        p.error("invalid extent or generation reserve")
    cases = make_cases(args.folder, args.width, args.extent, args.reserve, args.sustain)
    barrier = threading.Barrier(args.width)
    with args.output.open("x") as out, ThreadPoolExecutor(args.width) as executor:
        print(time.ctime(), "start", args.width, args.extent, flush=True)
        futures = [executor.submit(query, args.url, case, barrier) for case in cases]
        results = [f.result() for f in futures]
        elapsed = max(r["first"] for r in results)-min(r["start"] for r in results)
        pp = sum(r["usage"]["prompt_tokens"] for r in results)/elapsed
        if args.sustain:
            from bench_concurrent import summary
            metrics = summary([dict(r, server=r["timings"], completion=r["usage"]["completion_tokens"],
                                    client_decode=(r["usage"]["completion_tokens"]-1)/(r["end"]-r["first"]))
                               for r in results])
            print(json.dumps(dict(total_prompt_per_s=pp, results=results, metrics=metrics)), file=out)
            print(time.ctime(), round(pp, 2), metrics, flush=True)
            for row in results:
                answer = row["result"].strip()
                if (not answer or answer.splitlines()[0].strip() != row["expected"] or
                        row["usage"]["completion_tokens"] != args.reserve or row["reason"] != "length"):
                    raise RuntimeError("wrong project or incomplete long decode")
            if not metrics.get("joint_s"):
                raise RuntimeError("no concurrent decode interval measured, check REDGUM_PROFILE_TIME")
            return
        print(json.dumps(dict(total_prompt_per_s=pp, results=results)), file=out)
        print(time.ctime(), round(pp, 2), [(round(r["ttft"], 2), r["result"]) for r in results])
        if not all(r["expected"] == r["result"].strip() and r["reason"] == "stop" for r in results):
            raise RuntimeError("context test failed")


if __name__ == "__main__":
    main()
