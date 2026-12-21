"""CPU-only checks for four-way admission, packet routing and fairness."""
import io
from pathlib import Path
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
from scheduler import Request, Scheduler, reserve


def job(n):
    return Request(([10], n-1, 0, 1, 0), False, ())


class Allocation(unittest.TestCase):
    def test_boundaries(self):
        for n in (1, 2, 4):
            active = []
            for i in range(n):
                req = job(262144//n)
                self.assertTrue(reserve(req, active, 262144))
                self.assertEqual((req.slot, req.base), (i, i*req.extent))
                active.append(req)
            self.assertFalse(reserve(job(1), active, 262144))

    def test_replace_and_fragment(self):
        active = []
        for n in [100, 201, 300, 243]:
            req = job(n)
            self.assertTrue(reserve(req, active, 1024))
            active.append(req)
        active.pop(1)
        self.assertFalse(reserve(job(257), active, 1024))
        new = job(255)
        self.assertTrue(reserve(new, active, 1024))
        self.assertEqual((new.slot, new.base), (1, 128))


class Echo:
    """Fake a worker that can yield prefill, then stream groups or cancel."""
    def __init__(self):
        self.stdin = io.StringIO()
        self.steps = {}
        self.records = []
        self.first = threading.Event()
        self.release = threading.Event()
        self.pending = None

    def readline(self):
        if self.pending:
            line, self.pending = self.pending, None
            return line
        command = self.stdin.getvalue().splitlines()[-1].split()
        verb, slot = command[:2]
        self.records.append((verb, slot))
        if verb == "begin":
            self.first.set()
            if not self.release.wait(4):
                raise TimeoutError()
            self.steps[slot] = (int(command[10]), 0)
            return f"prefill {slot} 256\n"
        if verb == "cancel":
            del self.steps[slot]
            return f"cancelled {slot}\n"
        token, pos = self.steps[slot]
        self.steps[slot] = token, pos+1
        if pos == 30:
            self.pending = "time .2 .4 0\n"
            del self.steps[slot]
            return f"tokens {slot} 1\n"
        return f"tokens {slot} {token} {token}\n"


class Streams(unittest.TestCase):
    def test_overlapping_output_and_cancel(self):
        ipc = Echo()
        scheduler = Scheduler(ipc, ipc, 262144)
        self.addCleanup(scheduler.close)
        results = [[], [], [], []]

        def request(i):
            def emit(token):
                if i==1:
                    raise BrokenPipeError()
                results[i].append(token)
            return scheduler.generate(([10+i]*300, 128, 0., 1., i), emit, False, ())

        with ThreadPoolExecutor(4) as pool:
            batches = [pool.submit(request, i) for i in range(4)]
            self.assertTrue(ipc.first.wait(2))
            with scheduler.wake:
                self.assertTrue(scheduler.wake.wait_for(lambda: len(scheduler.waiting)==3, 2))
            ipc.release.set()
            for i, future in enumerate(batches):
                if i == 1:
                    with self.assertRaises(BrokenPipeError):
                        future.result(timeout=4)
                else:
                    count, reason, timing = future.result(timeout=4)
                    self.assertEqual((count, reason, timing["cache_n"]), (61, "stop", 0))
                    self.assertEqual(results[i], [10+i]*60)
        self.assertEqual({s for verb,s in ipc.records[:6] if verb=="begin"}, {"0","1","2","3"})
        self.assertIn("cancel", [v for v,s in ipc.records])
        self.assertFalse(ipc.steps)
        self.assertIsNone(scheduler.failure)
