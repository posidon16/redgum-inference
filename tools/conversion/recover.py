"""Fetch pinned source ranges omitted by a native MXFP4 text checkpoint.

The downloaded ranges remain untrusted until the complete upstream shard
(including the local planes and any reconstructed bytes) passes SHA-256.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import time

from inputs import PINS, GIB, check, fetch, header, reserve, sha, shard


@dataclass(frozen=True)
class Interval:
    offset: int
    end: int
    source: str


def describe(folder, number):
    name = shard(number)
    path = folder/(name+'.header')
    raw = header(path if path.is_file() else folder/name)
    pin = PINS['shards'][name]
    check(sha(raw) == pin['header'], f'Header mismatch in {name}')
    meta = json.loads(raw[8:])
    meta.pop('__metadata__', None)
    runs = []
    pos = len(raw)
    for key, desc in sorted(meta.items(), key=lambda kv: kv[1]['data_offsets'][0]):
        lo, hi = desc['data_offsets']
        check(pos == len(raw)+lo and hi > lo, 'Non-contiguous source')
        kind = 'download'
        if 3 <= number <= 42 and '.ffn.experts.' in key:
            kind = 'expert'
        if number in (47, 48) and key.endswith('.engram.embed.weight'):
            kind = 'table'
        start = runs.pop().offset if runs and runs[-1].source == kind else pos
        pos = len(raw)+hi
        runs.append(Interval(start, pos, kind))
    check(pos == pin['size'], 'Unexpected file extent')
    return raw, meta, runs


def range_path(root, number, run):
    return root/f'{number:02}-{run.offset}-{run.end}.bin'


def obtain(root, number, run):
    dest = range_path(root, number, run)
    part = dest.with_suffix('.part')
    size = run.end - run.offset
    check(not dest.is_symlink() and not part.is_symlink(), 'Unexpected link in range cache')
    if dest.exists():
        check(dest.stat().st_size == size, f'Bad length in {dest}')
        return 0
    with part.open('ab') as f:
        check(f.tell() <= size and os.fstat(f.fileno()).st_nlink == 1, 'Unexpected partial range')
        start = f.tell()
        while f.tell() < size:
            reserve(root, 4*GIB)
            end = min(size, f.tell() + (256 << 20))
            fetch(shard(number), run.offset+f.tell(), run.offset+end, f)
            check(f.tell() == end, 'Truncated range')
            f.flush()
            os.fsync(f.fileno())
    part.rename(dest)
    return size-start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('headers', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('--jobs', type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True)
    lock = os.open(args.cache, os.O_DIRECTORY)
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    order = (47, 48, 3, 4, 2, 43, *range(5, 43))
    work = [(n, r) for n in order for r in describe(args.headers,n)[2] if r.source == 'download']
    needed = sum(r.end-r.offset for n,r in work if not range_path(args.cache,n,r).exists())
    reserve(args.cache, needed+4*GIB)
    print(f'{len(work)} original ranges, up to {needed/GIB:.3f} GiB remaining', flush=True)
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(obtain, args.cache, n, r) for n,r in work]
        done = 0
        for i, future in enumerate(futures):
            done += future.result()
            print(f'{i+1}/{len(work)} received {done/GIB:.3f} GiB, '
                  f'{done/1e6/(time.monotonic()-t):.1f} MB/s', flush=True)
    os.close(lock)


if __name__ == '__main__':
    main()
