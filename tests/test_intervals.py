"""Validate shared decode accounting when sessions join and leave."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_continuous import intervals


def result(*groups):
    return dict(completion=groups[-1][1], server=dict(local_token_groups=groups))


class Intervals(unittest.TestCase):
    def test_overlap(self):
        timeline = intervals([result((1, 1), (3, 5), (6, 8)), result((2, 1), (4, 4))])
        self.assertEqual(timeline[1], dict(seconds=3, tokens=3, rate=1))
        self.assertEqual(timeline[2], dict(seconds=2, tokens=7, rate=3.5))

    def test_queued(self):
        timeline = intervals([result((1, 1), (2, 2)), result((20, 1), (22, 6))])
        self.assertEqual(timeline, {1: dict(seconds=3, tokens=6, rate=2)})

    def test_invalid(self):
        with self.assertRaises(ValueError):
            intervals([result((3, 1), (2, 3))])
