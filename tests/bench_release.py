"""Replay the v0.2.0 code and prose benchmark on one local worker."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from check_release import CASES

ROOT = Path(__file__).resolve().parents[1]
REVISION = "331464827c1a3d937509575fef001f08be0fad8d"
QUESTIONS = (
    "Write a complete Python 3 client for benchmarking the Redgum completions API. "
    "Use only the standard library. Implement streaming, handling of network errors, "
    "command line arguments, per-request timing metrics and CSV export. Include tests "
    "using mock streams. Produce at least 100 lines of working Python. Start with the "
    "imports and output only Python code.",
    "Write a 1000-word magazine feature for general readers about the challenge of "
    "running a huge language model on two graphics cards in a home workstation. "
    "Use the project above as background. Open on a concrete scene, then explain the "
    "engineering in clear, engaging prose with a narrative arc. Write continuous "
    "paragraphs only. No title, headings, code, lists or commentary.",
)


def prompts(fmt):
    def encode(text):
        return fmt.tok.encode(text, add_special_tokens=False).ids

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

    # The input must stay fixed as the engine and this benchmark evolve.
    names = git("ls-tree", "-r", "--name-only", REVISION).splitlines()
    paths = ["src/prompt.hpp", "src/engram_reads.hpp", "src/prefix_cache.hpp"]
    for folder in ("src", "server", "tests", "tools", "scripts", "docs"):
        for path in names:
            if path.startswith(folder + "/") and path not in paths and Path(path).suffix in (
                    ".h", ".hpp", ".hip", ".cpp", ".inc", ".py", ".sh", ".md", ".c"):
                paths.append(path)
    pool = []
    for path in paths:
        text = git("show", REVISION + ":" + path)
        pool.extend(encode("\n### " + path + "\n" + text.replace("<｜deepseek_image｜>", "< |deepseek_image| >")))
        if len(pool) >= max(n for _, n in CASES):
            break
    for task, n in CASES:
        messages = [
            dict(role="system", content="Use the project files as reference material and follow the final instructions."),
            dict(role="user", content="Project reference:\nREPO_CONTENT_SLOT\n\n" + QUESTIONS[task]),
        ]
        rendered = fmt.template.render(messages=messages, enable_thinking=False, add_generation_prompt=True)
        prefix, suffix = map(encode, rendered.split("REPO_CONTENT_SLOT"))
        ids = prefix + pool[:n-len(prefix)-len(suffix)] + suffix
        if len(ids) != n or 129264 in ids:
            raise ValueError(f"invalid input for {task}/{n}")
        yield task, n, ids, hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def measure(model, ids):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = dict(prompt=ids, model=model, temperature=0, max_tokens=256, cache_prompt=False,
                stream=True, stream_options=dict(include_usage=True))
    req = urllib.request.Request("http://127.0.0.1:18081/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first = finish = usage = timings = None
    text = ""
    start = time.perf_counter()
    with http.open(req, timeout=750) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            data = json.loads(line[6:])
            if "error" in data:
                raise RuntimeError(data["error"])
            for choice in data["choices"]:
                fragment = choice.get("text") or ""
                if fragment and first is None:
                    first = time.perf_counter() - start
                text += fragment
                finish = choice.get("finish_reason") or finish
            if data.get("usage"):
                usage, timings = data["usage"], data["timings"]
        else:
            raise RuntimeError("truncated stream")
    wall = time.perf_counter() - start
    if not first or not usage or not timings or not finish:
        raise RuntimeError("missing response data")
    return text, dict(ttft=first, finish=finish, wall=wall, **usage, **timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path, help="New results directory on the benchmark SSD")
    parser.add_argument("--worker", required=True, help="Served worker revision and settings")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "server"))
    import serve
    fmt = serve.Formatter(args.tokenizer)
    args.output.mkdir()
    with (args.output / "results.jsonl").open("x") as log:
        for task, n, ids, digest in prompts(fmt):
            print(time.ctime(), task, n, digest, flush=True)
            text, values = measure(serve.NAME, ids)
            row = dict(task=task, n=n, revision=REVISION, worker=args.worker, hash=digest, **values)
            (args.output / f"answer-{task}-{n}.txt").write_bytes(text.encode())
            print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    main()
