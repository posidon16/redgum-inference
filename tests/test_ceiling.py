"""Validate the optimistic trace replay against exhaustive cache choices."""
from array import array
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from route_ceiling import groups, oracle, parse


def exhaustive(blocks, capacity):
    @lru_cache(None)
    def solve(i, live):
        if i == len(blocks):
            return 0
        current = blocks[i]
        avail = sorted(set(live) | current)
        return len(current-set(live)) + min(
            solve(i+1, state) for state in combinations(avail, min(capacity, len(avail))))
    return solve(0, ())


class Cache(unittest.TestCase):
    def test_oracle(self):
        rng = random.Random(840)
        for _ in range(50):
            blocks = [set(rng.sample(range(6), rng.randint(1, 5))) for i in range(9)]
            for capacity in range(5):
                self.assertEqual(oracle(blocks, capacity), exhaustive(blocks, capacity))

    def test_parse(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path) / "trace"
            raw = array("H", (x for i in range(80) for x in [i%40, 5, *range(6)]))
            p.write_bytes(raw.tobytes())
            refs, hits = parse(p, 0, 1280)
            self.assertEqual(len(refs), 480)
            self.assertEqual(hits, 400)
            self.assertEqual(len(list(groups(refs, 2))[0]), 240)
            with self.assertRaises(ValueError):
                parse(p, 16, 656)
            with self.assertRaises(ValueError):
                parse(p, 0, 640+16)
