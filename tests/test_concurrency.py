"""Check admission and generation separately, without starting a second worker."""
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'server'))
import adapter
import serve


class Admission(unittest.TestCase):
    def test_fifth_post_returns_busy(self):
        request = SimpleNamespace(path='/v1/chat/completions', allowed=lambda: True, error=Mock())
        for _ in range(4):
            self.assertTrue(adapter.BUSY.acquire(False))
            self.addCleanup(adapter.BUSY.release)
        adapter.Chat.do_POST(request)
        request.error.assert_called_once_with(429, 'Server busy')

    def test_second_generation_waits_until_first_has_its_timings(self):
        blocked = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()
        output = io.StringIO()
        lines = iter(['42', 'time 0 0 0', '43', 'time 0 0 0'])

        def readline():
            line = next(lines)
            if line.startswith('time') and not blocked.is_set():
                blocked.set()
                self.assertTrue(release.wait(5))
            return line

        class ObservedLock:
            def __init__(self):
                self.lock = threading.Lock()

            def __enter__(self):
                if self.lock.locked():
                    second_entered.set()
                self.lock.acquire()

            def __exit__(self, *args):
                self.lock.release()

        proc = SimpleNamespace(stdin=output)
        with patch.object(serve.os, 'pipe', return_value=(1, 2)), \
             patch.object(serve.os, 'fdopen', return_value=io.StringIO('ready\n')), \
             patch.object(serve.os, 'close'), patch.object(serve.subprocess, 'Popen', return_value=proc), \
             patch.dict(serve.os.environ, {'REDGUM_VISION':'', 'DS_LOCAL_POLICY':''}):
            worker = serve.Worker('example.rad', 28, 2464)
        self.assertIsInstance(worker.lock, type(threading.Lock()))
        worker.lock = ObservedLock()
        worker.reader = SimpleNamespace(readline=readline)
        tokens = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(worker.generate, ([10], 1, 0, 1, 1), tokens.append)
            try:
                self.assertTrue(blocked.wait(3))
                second = pool.submit(worker.generate, ([11], 1, 0, 1, 1), tokens.append)
                self.assertTrue(second_entered.wait(3))
                self.assertEqual(output.getvalue(), '1 1 0 1 1 10\nstop\n')
            finally:
                release.set()
            first.result()
            second.result()
        self.assertEqual(tokens, [42, 43])
        self.assertEqual(output.getvalue().splitlines()[-2:], ['1 1 0 1 1 11', 'stop'])
