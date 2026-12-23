"""Check the local package without opening any GPU or model weights."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_build():
    worker = ROOT / "build/bin/worker"
    if not worker.is_file() or not worker.stat().st_mode & 0o111:
        raise SystemExit("Run make first to build the worker")
    profile = (ROOT / "profiles/expert-order.txt").read_bytes()
    if sorted(map(int, profile.split())) != list(range(40 * 384)):
        raise SystemExit("Expected a permutation of all 15,360 expert IDs")
    if (ROOT / "build/fixtures/order").read_bytes() != profile:
        raise SystemExit("Staged expert order differs from the reference profile")
    print("Worker and placement profile present, 15,360 unique expert IDs")


def check_formatter():
    sys.path.insert(0, str(ROOT / "server"))
    import adapter

    if adapter.HOST != "127.0.0.1" or adapter.serve.MAX_CTX != 262144:
        raise SystemExit("Unexpected bind address or context size")
    messages = [{"role": "user", "content": "Reply with just OK"}]
    function = {"name": "lookup", "parameters": {"type": "object", "properties": {}}}
    for tools in ([], [{"type": "function", "function": function}]):
        data, names = adapter.prepare(
            {"model": adapter.serve.NAME, "messages": messages, "tools": tools}
        )
        rendered = adapter.FMT.template.render(
            messages=messages, tools=tools, add_generation_prompt=True,
            **adapter.generation.template_options({})
        )
        expected = adapter.FMT.tok.encode(rendered, add_special_tokens=False).ids
        if data["prompt"] != expected or names != ({"lookup"} if tools else set()):
            raise SystemExit("Adapter and reference rendering disagree")
    print("Loopback adapter, context and prompt IDs with and without tools passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formatter", action="store_true")
    if parser.parse_args().formatter:
        check_formatter()
    check_build()
