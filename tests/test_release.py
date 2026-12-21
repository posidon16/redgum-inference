"""Prove that a pooled speedup cannot hide a worse case or changed answer."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_release import REVISION
from check_release import CASES, compare, metrics, read_run, report


class ReleaseParity(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base, self.new = [Path(temp.name) / name for name in ("base", "new")]
        self.rows = [
            dict(task=task, n=n, prompt_tokens=n, completion_tokens=256, total_tokens=n+256,
                 finish="length", cache_n=0, hash="c"*64, prompt_seconds=n/1024,
                 decode_seconds=5, ttft=n/1024, wall=n/1024+5)
            for task, n in CASES
        ]
        for folder in (self.base, self.new):
            folder.mkdir()
            for task, n in CASES:
                (folder / f"answer-{task}-{n}.txt").write_bytes(b"ok\n")
            self.write(folder)

    def write(self, folder):
        (folder / "results.jsonl").write_text("".join(json.dumps(row)+"\n" for row in self.rows))

    def status(self):
        self.write(self.new)
        with redirect_stdout(io.StringIO()):
            return report(compare(self.base, self.new))

    def test_published_control(self):
        data = read_run(None)
        self.assertEqual({item["revision"] for item in data}, {REVISION})
        self.assertEqual(tuple(round(x, 2) for x in metrics(data)), (1112.67, 50.55, 98.04, 824.77))

    def test_matched(self):
        self.assertEqual(self.status(), 0)
        pooled = compare(self.base, self.new)[-1][1]
        self.assertEqual(pooled[:2], (1024, 51))
        self.assertEqual(pooled[3], sum(row["wall"] for row in self.rows))

    def test_slower_case_despite_faster_average(self):
        for key in ("prompt_seconds", "decode_seconds", "ttft", "wall"):
            with self.subTest(key=key):
                before = self.rows[0][key], self.rows[1][key]
                self.rows[0][key] += 0.1
                self.rows[1][key] -= 0.2
                try:
                    self.assertEqual(self.status(), 1)
                finally:
                    self.rows[0][key], self.rows[1][key] = before

    def test_answer_bytes(self):
        (self.new / "answer-0-9216.txt").write_bytes(b"ok\r\n")
        with self.assertRaisesRegex(ValueError, "answer_sha256 mismatch"):
            self.status()

    def test_incomplete_or_reordered(self):
        self.rows.reverse()
        with self.assertRaises(ValueError):
            self.status()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "expected 8 results"):
            self.status()

    def test_invalid_data(self):
        for key, value in (("finish", "stop"), ("cache_n", 1), ("hash", "a"*64),
                           ("prompt_seconds", 0), ("wall", float("nan")),
                           ("completion_tokens", 255), ("ttft", 123)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                old = self.rows[0][key]
                self.rows[0][key] = value
                try:
                    self.status()
                finally:
                    self.rows[0][key] = old
