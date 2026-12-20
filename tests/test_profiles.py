"""Verify Bash launcher selection with a stand-in for the Python worker."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LaunchProfile(unittest.TestCase):
    def test_magic_selects_slots_and_draft_representation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts').mkdir()
            launcher = root / 'scripts/serve.sh'
            shutil.copy(ROOT / 'scripts/serve.sh', launcher)
            shutil.copytree(ROOT / 'profiles', root / 'profiles')
            runner = root / 'build/venv/bin/python'
            runner.parent.mkdir(parents=True)
            runner.write_text("""#!/usr/bin/env bash
set -eu
if [[ "$1" == -u ]]; then
    echo "$DS_SPARK_PROJECTION $DS_SPINS $DS_WIDE_WAIT ${DS_STAGGER_ARM_AFTER_ATTN:-0}"
    echo "$@"
fi
""")
            runner.chmod(0o700)
            directory = root / 'weights with spaces'
            directory.mkdir()
            env = {'PATH': os.environ['PATH'], 'REDGUM_DIR': str(directory),
                   'DS_SPARK_PROJECTION': '4', 'DS_STAGGER_ARM_AFTER_ATTN': '1'}
            for filename, header, profile, slots in (
                ('main.rad', b'RAD1\x02\0\0\0', '1 256 4096 0', 2464),
                ('selected.rad', b'RGM1214\0', '5 32 2048 1', 2384),
            ):
                model = directory / filename
                model.write_bytes(header)
                if filename != 'main.rad':
                    env['REDGUM_MODEL'] = str(model)
                result = subprocess.check_output(['bash', launcher, 'worker'], env=env, text=True)
                selected, command = result.strip().splitlines()
                self.assertEqual(selected, profile)
                self.assertIn(f'--workers 28 --slots {slots} --port 18081', command)
                self.assertIn(str(model), command)
