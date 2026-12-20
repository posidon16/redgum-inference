"""Exercise conversion guardrails without access to the model or network."""
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/conversion'))
from convert import workspace
from inputs import Inputs, PINS, fetch, sha, shard
from planner import BATCHES, COUNTS, DRAFT, layers


class Conversion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_batches(self):
        shards = [i for batch in BATCHES for i in batch] + list(DRAFT)
        self.assertEqual(sorted(shards), list(range(2,49)))
        self.assertEqual(sorted(i for b in BATCHES for i in layers(b)), list(range(40)))
        self.assertEqual(sum(COUNTS), 31847)
        self.assertEqual(set(PINS['shards']), {shard(i) for i in range(1,49)})

    def test_workspace_is_exclusive_and_rejects_unowned_data(self):
        with workspace(self.root):
            with self.assertRaises(BlockingIOError), workspace(self.root):
                pass
        (self.root/'link').symlink_to(self.root)
        with self.assertRaises(ValueError), workspace(self.root):
            pass
        unrelated = self.root/'separate'
        unrelated.mkdir()
        (unrelated/'main.rad').touch()
        with self.assertRaises(ValueError), workspace(unrelated):
            pass

    def test_offline_rejects_missing_and_corrupted_files(self):
        inputs = Inputs(self.root, offline=True)
        with patch('urllib.request.urlopen') as network:
            with self.assertRaises(ValueError):
                inputs.prepare_one(shard(1))
            (inputs.meta/'config.json').write_bytes(b'{}')
            with self.assertRaises(ValueError):
                inputs.prepare_one('config.json')
            network.assert_not_called()

    def test_partial_download_restarts_at_exact_byte(self):
        name = shard(44)
        inputs = Inputs(self.root)
        (inputs.cache/(name+'.part')).write_bytes(b'abc')
        pin = {'size': 6, 'sha256': sha(b'abcdef')}
        response = io.BytesIO(b'def')
        response.status, response.headers = 206, {'Content-Range':'bytes 3-5/6'}
        with patch.dict(PINS['shards'], {name:pin}), patch('inputs.reserve'), \
             patch('urllib.request.urlopen', return_value=response) as network:
            path = inputs.materialize(name)
            self.assertEqual(path.read_bytes(), b'abcdef')
            self.assertEqual(network.call_args.args[0].get_header('Range'), 'bytes=3-5')
            inputs.release([name])
            self.assertFalse(path.exists())

    def test_original_shard_survives_release(self):
        name = shard(45)
        source = self.root/'original'
        source.mkdir()
        (source/name).write_bytes(b'abc')
        target = self.root/'work'
        target.mkdir()
        inputs = Inputs(target, source, offline=True)
        with patch.dict(PINS['shards'], {name:{'size':3,'sha256':sha(b'abc')}}):
            self.assertEqual(inputs.materialize(name), source/name)
            inputs.release([name])
            self.assertEqual((source/name).read_bytes(), b'abc')

    def test_wrong_range_rejected_before_write(self):
        response = io.BytesIO(b'stale')
        response.status, response.headers = 206, {'Content-Range':'bytes 0-4/5'}
        out = io.BytesIO()
        with patch('urllib.request.urlopen', return_value=response), self.assertRaises(ValueError):
            fetch(shard(2), 10, 15, out)
        self.assertEqual(out.tell(), 0)

    def test_resume_at_verified_boundary_and_publish_once(self):
        # Substitute tiny files for the native converter. Exercise the actual
        # batch selection, state files, retirement and resume logic.
        from types import SimpleNamespace
        from convert import convert

        inputs = Inputs(self.root, offline=True)
        rows = {f'blk.{i}.test': {'layer': i} for i in range(40)}
        rows['shared'] = {'layer': -1}
        plan = SimpleNamespace(inputs=inputs, root=self.root, rows=rows)
        pins = {}
        for batch in BATCHES:
            for i in batch:
                data = bytes([i])
                pins[shard(i)] = {'size': 1, 'sha256': sha(data)}
                (inputs.cache/shard(i)).write_bytes(data)
        calls = []

        def append(plan, files, path, index, draft):
            calls.append(index)
            if calls == [0, 1, 2]:
                raise InterruptedError
            self.assertFalse((self.root/'main.rad').exists())
            self.assertEqual(set(files), {shard(i) for i in BATCHES[index]})
            with path.open('ab') as f:
                f.write(bytes([index]))

        def layout(plan, path):
            result = {'shared': [[0, 1]]}
            for index in path.read_bytes():
                for i in layers(BATCHES[index]):
                    result[f'blk.{i}.test'] = [[index, 1]]
            return result

        def verify(plan, path, rows, required, old, files):
            actual = layout(plan, path)
            self.assertEqual(required, set(actual))
            return actual

        with patch.dict(PINS['shards'], pins), patch('convert.SIZES', (5, 0)), \
             patch('convert.run_batch', append), patch('convert.verify', verify), \
             patch('convert.planes', layout), patch('convert.reserve'):
            with self.assertRaises(InterruptedError):
                convert(plan, False)
            self.assertFalse((inputs.cache/shard(2)).exists())
            self.assertTrue((inputs.cache/shard(14)).exists())
            convert(plan, False)
            convert(plan, False)
        self.assertEqual(calls, [0, 1, 2, 2, 3, 4])
        self.assertEqual((self.root/'main.rad').read_bytes(), bytes(range(5)))
        self.assertFalse(any(inputs.cache.iterdir()))
