"""Check a short branch and immediate return on an isolated adaptive server.

The main chat and the side question straddle the 8,192-position boundary.
The time includes the whole side reply and ends on the first nonblank text
when back on the main thread. Run on an idle server with an empty cache.
"""
import argparse
import json
import statistics

from bench_sessions import NAMES, WORDS, request


def conversation(i):
    word = WORDS[i % 4]
    other = ("river", "green", "gold", "lemon")[i % 4]
    name = NAMES[i % 4]
    system = dict(role="system", content=f"You are the {name} coding assistant. Follow short instructions "
                   "exactly. Only use a tool if explicitly requested.")
    module = "\n".join(
        f"def build_job_{j:03d}(config):\n    return Job(config, retry={j % 4}, verbose=False)"
        for j in range(40)
    )
    initial = [system, dict(role="user", content=f"Here is our build module.\n```python\n{module}\n```\n"
                           f"The project code is {word}. Say only that lowercase word.")]
    side = [system, dict(role="user", content="Copy the following word in lowercase with no other text or "
                         f"punctuation. The word is {other}.")]
    resume = initial + [dict(role="assistant", content=word),
                        dict(role="user", content="What was the original project code? Give that word only.")]
    return (initial, word), (side, other), (resume, word)


def cycle(url, i):
    rows = [request(url, i, messages, tag, word, None, limit=128, seed=95000 + i*3 + j)
            for j, (tag, (messages, word)) in enumerate(zip(("main", "side", "resume"), conversation(i)))]
    main, side, resume = rows
    if not all(r["match"] and r["reason"] == "stop" for r in rows):
        raise RuntimeError(f"incorrect or incomplete answer in cycle {i + 1}")
    if not side["prompt"] + 128 <= 8192 < main["prompt"]:
        raise RuntimeError("the rendered prompts no longer cross the reservation boundary")
    if main["cache"]:
        raise RuntimeError("the initial request was already cached")
    total = resume["first"] - side["submitted"]
    retained = 0 <= side["prompt"] - side["cache"] <= 128 and resume["cache"] >= main["prompt"]
    return dict(cycle=i + 1, elapsed=total, retained=retained, turns=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18082/v1")
    parser.add_argument("--cycles", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--allow-miss", action="store_true", help="Measure an earlier release")
    args = parser.parse_args()
    results = []
    for i in range(args.cycles):
        row = cycle(args.url, i)
        results.append(row)
        print(json.dumps(row), flush=True)
    print("Median seconds", statistics.median(r["elapsed"] for r in results))
    if not args.allow_miss and not all(r["retained"] for r in results):
        raise RuntimeError("the short branch displaced a reusable checkpoint")


if __name__ == "__main__":
    main()
