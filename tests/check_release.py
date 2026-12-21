"""Strict single-client comparison for the eight cold v0.2.0 code/prose cases."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

CASES = [(task, n) for i, n in enumerate((9216, 36864, 128000, 261888))
         for task in ((1, 0) if i % 2 else (0, 1))]
METRICS = ("prefill tok/s", "decode tok/s", "first text s", "wall s")


def read_run(folder):
    if folder is None:
        rows = json.loads(Path(__file__).with_name("release_cases.json").read_text())
    else:
        rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    if len(rows) != len(CASES):
        raise ValueError(f"{folder}: expected {len(CASES)} results, found {len(rows)}")
    for (task, n), row in zip(CASES, rows):
        expected = dict(task=task, n=n, prompt_tokens=n, completion_tokens=256,
                        total_tokens=n + 256, finish="length", cache_n=0)
        for key, value in expected.items():
            if type(row[key]) is not type(value) or row[key] != value:
                raise ValueError(f"{folder}: expected {key}={value} for {task}/{n}")
        if not re.fullmatch("[0-9a-f]{64}", row["hash"]):
            raise ValueError(f"{folder}: invalid input digest for {task}/{n}")
        for key in ("prompt_seconds", "decode_seconds", "ttft", "wall"):
            x = row[key]
            if type(x) not in (int, float) or not math.isfinite(x) or x <= 0:
                raise ValueError(f"{folder}: invalid {key} for {task}/{n}")
        if row["ttft"] > row["wall"]:
            raise ValueError(f"{folder}: first text after completion for {task}/{n}")
        if folder is not None:
            answer = (folder / f"answer-{task}-{n}.txt").read_bytes()
            if not answer:
                raise ValueError(f"{folder}: missing output for {task}/{n}")
            row["answer_sha256"] = hashlib.sha256(answer).hexdigest()
        if not re.fullmatch("[0-9a-f]{64}", row["answer_sha256"]):
            raise ValueError(f"{folder}: invalid output digest for {task}/{n}")
    return rows


def metrics(rows):
    def total(key):
        return sum(row[key] for row in rows)
    # The first generated token belongs to prompt processing.
    return (total("prompt_tokens") / total("prompt_seconds"),
            (total("completion_tokens") - len(rows)) / total("decode_seconds"),
            total("ttft") / len(rows), total("wall"))


def compare(reference, candidate):
    baseline, trial = read_run(reference), read_run(candidate)
    pairs = []
    for (task, n), before, after in zip(CASES, baseline, trial):
        name = f"{('code', 'prose')[task]} {n}"
        for key in ("hash", "answer_sha256"):
            if before[key] != after[key]:
                raise ValueError(f"{name}: {key} mismatch")
        pairs.append((name, metrics([before]), metrics([after])))
    pairs.append(("all", metrics(baseline), metrics(trial)))
    return pairs


def report(pairs):
    print("Matched input and output hashes, token counts and finish reasons.")
    print("All uses pooled rates, mean first-text latency and summed wall time.")
    print(f"{'case':<14}" + "".join(f"{label:>31}" for label in METRICS))
    failed = False
    for name, before, after in pairs:
        line = f"{name:<14}"
        for i, (a, b) in enumerate(zip(before, after)):
            worse = b < a if i < 2 else b > a
            failed |= worse
            cell = f"{a:.2f} -> {b:.2f} ({(b/a-1):+.2%}){'*' if worse else ' '}"
            line += f"{cell:>31}"
        print(line)
    if failed:
        print("* Slower observation. Repeat the comparison before attributing a cause.")
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="?", help="Defaults to the bundled HomeOne v0.2.0 run")
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        if args.reference and args.reference.samefile(args.candidate):
            raise ValueError("use separate run directories")
        return report(compare(args.reference, args.candidate))
    except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
