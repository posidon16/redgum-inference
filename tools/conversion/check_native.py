"""Read-only, streaming verification of a migrated Redgum native checkpoint.

Compare against the local conversion digests. Optionally check Engram bytes
against records from independent reconstruction of the upstream shards.
This detects storage errors. Keep the original trusted digests separately.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

from core import MAGIC, EXPERT_BYTES, START, aligned
from dense import verify_index
from inputs import GIB, PINS, check, sha, shard
from native_table import COUNTS, PAGE, length, preamble, unpack_buffer
from reassemble import ROWS, read, throttle


def stream(fd, n, offset):
    block = read(fd, n, offset)
    os.posix_fadvise(fd, offset, n, os.POSIX_FADV_DONTNEED)
    return block


def verify_table(path, packing, hashes, sensor=None):
    check(packing in (0, 15), 'Unsupported table packing')
    offset = PAGE
    index = 0
    with path.open('rb') as f:
        fd = f.fileno()
        check(read(fd, PAGE, 0) == preamble(COUNTS, packing), 'Table preamble')
        for count in COUNTS:
            for start in range(0, count, ROWS):
                throttle(sensor)
                n = min(ROWS, count - start)
                data = stream(fd, length(n, packing), offset)
                digest = sha(unpack_buffer(data, n, packing))
                check(index < len(hashes) and digest == hashes[index], f'Engram chunk {index}')
                offset += len(data)
                index += 1
                if index % 512 == 0:
                    print(f'Engram chunks {index}/{len(hashes)}', flush=True)
        check(index == len(hashes) and os.fstat(fd).st_size == offset, 'Table extent')
    print(f'Checked {sum(COUNTS):,} Engram rows including all scales', flush=True)


def verify_core(path, metadata, hashes, sensor=None):
    with path.open('rb') as f:
        fd = f.fileno()
        size = os.fstat(fd).st_size
        header = read(fd, 240, 0)
        h = struct.unpack('<30Q', header)
        check(h[0] == MAGIC and h[1] == h[19] == size and h[14] == 62002, 'Core header')
        check(0 < size - h[7] < 64 << 20 and h[7] <= h[13] < size, 'Core index extent')
        index = read(fd, size - h[7], h[7])
        checksum = hashlib.sha256(header)
        pos = START
        for i in range(562):
            off, n = struct.unpack_from('<QQ', index, h[13] - h[7] + i * 16)
            check(off == aligned(pos, 64) and 0 < n <= GIB and off + n <= h[7], 'Plain tensor extent')
            checksum.update(stream(fd, n, off))
            pos = off + n
        checksum.update(index)
        check(checksum.hexdigest() == metadata, 'Core metadata or plain tensor digest')
        pos = aligned(pos)
        chunk = 4 * EXPERT_BYTES
        check(len(hashes) == 3840 and pos + len(hashes) * chunk == h[7], 'Expert layout')
        for i, digest in enumerate(hashes):
            throttle(sensor)
            check(sha(stream(fd, chunk, pos)) == digest, f'Expert chunk {i}')
            pos += chunk
            if (i + 1) % 480 == 0:
                print(f'Checked {(i + 1) * 4:,} of 15,360 experts', flush=True)


def collect(root, verified=None):
    record = json.loads((root / 'native.json').read_bytes())
    expected = {str(i): PINS['shards'][shard(i)]['sha256'] for i in (*range(2, 44), 47, 48)}
    check(record['complete'] is True and record['source_sha256'] == expected, 'Checkpoint provenance')
    table = root / 'engram.rge'
    core = root / 'core.rgm'
    dense = root / 'dense.rgd'
    size = sum(p.stat().st_size for p in (table, core, dense))
    check(table.stat().st_size == record['engram_bytes'] < 196 * GIB and
          core.stat().st_size == record['core_bytes'] and size == record['main_bytes'] < 475 * GIB,
          'Checkpoint extent')
    groups = {'table': [], 'expert': []}
    for kind, i, digest in record['chunks']:
        check(kind in groups and i == len(groups[kind]), 'Missing or repeated chunk')
        groups[kind].append(digest)
    if verified:
        proof = []
        for i in (47, 48):
            src = json.loads((verified / f'shard-{i}.json').read_bytes())
            check(src['sha256'] == expected[str(i)] and src['rows'] == ROWS, 'Table provenance')
            proof.extend(src['chunks'])
        check(proof == groups['table'], 'Table migration digests disagree with source')
    return record, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--verified', type=Path, help='Directory of original reconstruction digests')
    parser.add_argument('--sensor', type=Path)
    parser.add_argument('--only', choices=('core', 'table', 'dense'))
    args = parser.parse_args()
    record, groups = collect(args.root, args.verified)
    if args.only in (None, 'dense'):
        verify_index(args.root / 'dense.rgd')
        print('Checked all 564 dense matrices', flush=True)
    if args.only in (None, 'core'):
        verify_core(args.root / 'core.rgm', record['metadata'], groups['expert'], args.sensor)
    if args.only in (None, 'table'):
        verify_table(args.root / 'engram.rge', record['packing'], groups['table'], args.sensor)
    print('All requested checks passed')


if __name__ == '__main__':
    main()
