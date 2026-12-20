"""Prepare DeepSeek V4.1 Flash 1214 on a dedicated Linux SSD."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile

from inputs import Inputs, GIB, atomic, check, reserve, shard
from planner import Planner, BATCHES, DRAFT, SIZES, layers, selected
from verify import TOKEN_MAP, planes, read_at, tensor, verify

VERSION = b'redgum-1214-v1\n'


@contextmanager
def workspace(root):
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root/'.redgum-conversion'
        if not any(root.iterdir()):
            atomic(marker, VERSION)
        check(marker.is_file() and marker.read_bytes() == VERSION, 'Use an empty output directory')
        for directory in (root, root/'metadata', root/'downloads'):
            if directory.is_dir():
                check(not any(p.is_symlink() for p in directory.iterdir()), f'Link in {directory}')
        yield
    finally:
        os.close(fd)


def defer(cmd, patterns):
    return cmd + [item for pattern in patterns for item in ('--defer', pattern)]


def smoke(plan):
    with tempfile.TemporaryDirectory(dir=plan.root) as tmp:
        folder = Path(tmp)
        plan.inputs.stage(folder, {})
        out = folder/'test.rad'
        cmd = defer(plan.command(folder), ['blk.*', 'output.weight', 'token_embd.weight',
                                            'per_layer_token_embd.weight'])
        subprocess.run(cmd+['--defer', 'output_norm.weight', '-o', out], check=True)
        old = verify(plan, out, plan.rows, {TOKEN_MAP}, {}, {})
        subprocess.run(cmd+['--reuse', out, '--in-place'], check=True)
        name = 'output_norm.weight'
        result = verify(plan, out, plan.rows, {TOKEN_MAP, name}, old, {})
        norm = tensor(folder/'norm.weight.safetensors', 'norm.weight')
        expanded = bytearray(len(norm)*2)
        expanded[2::4], expanded[3::4] = norm[::2], norm[1::2]
        with out.open('rb') as f:
            check(read_at(f, *result[name][0]) == expanded, 'Normalization weight mismatch')
        print('Passed two-stage conversion and byte comparison')


def run_batch(plan, files, path, index, draft):
    with tempfile.TemporaryDirectory(dir=plan.root) as tmp:
        folder = Path(tmp)
        plan.inputs.stage(folder, files)
        if draft:
            skip = [f'blk.{i}.*' for i in range(40)]
            skip.extend(name for name in plan.rows if not name.startswith('blk.'))
        else:
            skip = [f'blk.{i}.*' for batch in BATCHES[index+1:] for i in layers(batch)]
        cmd = defer(plan.command(folder, draft), skip)
        if index:
            cmd.extend(['--reuse', path, '--in-place'])
        else:
            if path.exists():
                check(Path(str(path)+'.journal').is_file(), 'No conversion journal')
                cmd.append('--resume')
            cmd.extend(['-o', path])
        subprocess.run(cmd, check=True)
    with path.open('rb') as f:
        os.fsync(f.fileno())


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


def convert(plan, draft):
    label = 'draft' if draft else 'main'
    final = plan.root/(label+'.rad')
    partial = plan.root/(label+'.partial.rad')
    rows = plan.draft if draft else plan.rows
    batches = (DRAFT,) if draft else BATCHES
    size = SIZES[int(draft)]
    check(not (final.exists() and partial.exists()), 'Conflicting checkpoint files')
    target = final if final.exists() else partial
    old, required = {}, set()
    for i, batch in enumerate(batches):
        print(f'{label} batch {i+1}/{len(batches)}', flush=True)
        required.update(rows if draft else selected(rows, i))
        names = list(map(shard, batch))
        state = plan.root/f'{label}-{i+1}.json'
        if state.exists():
            record = json.loads(state.read_bytes())
            old = record['planes']
            check(old.keys() == required and target.stat().st_ino == record['inode'],
                  'Checkpoint does not match saved state')
            existing = planes(plan, target)
            check(all(existing.get(n) == p for n, p in old.items()), 'Verified planes moved')
        else:
            check(not final.exists(), 'Unrecognized published file')
            existing = {}
            if partial.exists() and (i or not Path(str(partial)+'.journal').exists()):
                existing = planes(plan, partial)
                check(existing.keys() == required or (i and existing == old),
                      'Unrecognized partial checkpoint')
            ceiling = (9 if draft else (388, 458, 528, 598, 642)[i])*GIB
            used = partial.stat().st_blocks*512 if partial.exists() else 0
            growth = max(0, ceiling-used)
            reserve(plan.root, growth + 20*GIB + plan.inputs.missing_bytes(names))
            files = {name: plan.inputs.materialize(name) for name in names}
            fingerprints = {name: identity(p) for name,p in files.items()}
            reserve(plan.root, growth + 20*GIB)
            if existing.keys() != required:
                run_batch(plan, files, partial, i, draft)
            old = verify(plan, partial, rows, required, old, files)
            check(fingerprints == {name: identity(p) for name,p in files.items()}, 'Source changed')
            if i == len(batches)-1:
                check(partial.stat().st_size == size, 'Unexpected final checkpoint size')
            record = dict(planes=old, inode=partial.stat().st_ino, files=fingerprints)
            atomic(state, json.dumps(record).encode())
        for name in names:
            cached = plan.inputs.cache/name
            if cached.exists() and not plan.inputs.local(name):
                check(identity(cached) == record['files'][name], 'Unexpected download file')
                plan.inputs.release([name])
    check(target.stat().st_size == size and planes(plan, target) == old, 'Bad final checkpoint')
    if target == partial:
        partial.rename(final)
    print('Ready:', final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'smoke', 'main', 'draft', 'all'])
    parser.add_argument('--tools', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--source', type=Path, help='Read-only directory of original release files')
    parser.add_argument('--offline', action='store_true', help='Forbid network requests')
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    root = args.output.resolve()
    source = args.source.resolve() if args.source else None
    with workspace(root):
        reserve(root, GIB)
        plan = Planner(args.tools.resolve(), Inputs(root, source, args.offline))
        plan.prepare()
        if args.action == 'smoke':
            smoke(plan)
        if args.action in ('main', 'all'):
            convert(plan, False)
        if args.action in ('draft', 'all'):
            convert(plan, True)


if __name__ == '__main__':
    main()
