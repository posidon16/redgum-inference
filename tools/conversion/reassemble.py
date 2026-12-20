"""Verify the pinned 1214 shards from original ranges and a local RAD file.

This pass is read-only with respect to the input checkpoint. Every reconstructed
shard must match the exact SHA-256 in the source manifest. Per-chunk digests
allow subsequent bounded-space conversion to check bytes again before reuse.
"""
import argparse
import ctypes as ct
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import time

from inputs import PINS, atomic, check, sha, shard
from recover import describe, range_path

TABLE = 'per_layer_token_embd.weight'
ROWS = 15 * 8192
WEIGHT = struct.Struct('<3Q2I6q3iI5Q')


def read(fd, n, offset):
    buf = os.pread(fd, n, offset)
    check(len(buf) == n, f'Short read at {offset}')
    return buf


class Layout:
    def __init__(self, fp, draft=False):
        self.fd = fp.fileno()
        h = struct.unpack('<30Q', read(self.fd, 240, 0))
        check(h[0] == 0x0000000231444152 and h[1] == os.fstat(self.fd).st_size
              and h[12] == (854 if draft else 31847) and h[14] == (1622 if draft else 63981)
              and h[8] < (32 << 20), 'Unexpected 1214 RAD')
        self.header = h
        self.names = read(self.fd, h[8], h[7])
        self.records = {}
        self.planes = list(struct.iter_unpack('<QQ', read(self.fd, h[14]*16, h[13])))
        for w in WEIGHT.iter_unpack(read(self.fd, WEIGHT.size*h[12], h[11])):
            name = self.names[w[0]:self.names.index(b'\0', w[0])].decode()
            self.records[name] = w
        check(len(self.records) == h[12], 'Duplicate names')
        if draft:
            return
        self.table, size = self.parts(TABLE)[0]
        check(size == 768022850*512 and not self.table%4096, 'Unexpected table extent')

    def parts(self, name):
        w = self.records[name]
        n, index = w[14:16]
        parts = self.planes[index:index+n]
        check(n and len(parts) == n and all(self.header[21] <= start and
              start+size <= self.header[1] for start,size in parts), 'Invalid plane')
        return parts

    def expert(self, name, size):
        match = re.fullmatch(r'layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.(weight|scale)',name)
        check(match, f'Unknown expert {name}')
        layer, expert, piece, kind = match.groups()
        matrix = 'down' if piece == '2' else 'gate_up'
        target = f'blk.{layer}.ffn_{matrix}_exps.{expert}.weight'
        offset, length = self.parts(target)[kind == 'scale']
        check(length == size*(1 if piece == '2' else 2), 'Bad expert extent')
        return offset+(size if piece == '3' else 0)


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns]


class Codec:
    def __init__(self, path):
        self.recover = ct.CDLL(str(path.resolve())).recover_codes
        self.recover.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]
        self.recover.restype = ct.c_int

    def codes(self, bf, scales):
        check(len(bf) == len(scales)*64, 'Wrong number of Engram scales')
        data = ct.create_string_buffer(len(bf)//2)
        check(self.recover(bf, scales, data, len(scales)) == 0, 'Source is not exactly representable')
        return data.raw


def throttle(sensor):
    if not sensor:
        return
    if int(sensor.read_text()) >= 71000:
        print('Cooling SSD',flush=True)
        while int(sensor.read_text()) > 64000:
            time.sleep(10)


def segments(layout, meta, start, stop, header_size):
    spans = []
    for key,t in meta.items():
        a,b = t['data_offsets']
        if start <= header_size+a < stop:
            spans.append((header_size+a,layout.expert(key,b-a),b-a))
    pos = start
    for at, offset, size in sorted(spans):
        check(pos == at, 'Gap in expert stream')
        yield offset, size
        pos += size
    check(pos == stop, 'Incomplete expert stream')


def verify(args, layout, number, codec):
    raw, meta, runs = describe(args.headers,number)
    paths = {r:range_path(args.cache,number,r) for r in runs if r.source=='download'}
    files = {p.name:identity(p) for p in paths.values()}
    record = args.output/f'shard-{number:02}.json'
    expected = PINS['shards'][shard(number)]['sha256']
    info = dict(sha256=expected,files=files,model=identity(args.model))
    if record.exists():
        saved = json.loads(record.read_bytes())
        if all(saved.get(k)==v for k,v in info.items()):
            print('Already verified', number, flush=True)
            return
    clock = time.monotonic()
    result = hashlib.sha256(raw)
    chunks = []
    for run in runs:
        throttle(args.sensor)
        if run.source == 'download':
            path = paths[run]
            check(path.stat().st_size == run.end-run.offset, f'Bad range size {path}')
            with path.open('rb') as f:
                while buf := f.read(8 << 20):
                    result.update(buf)
        elif run.source == 'expert':
            # Expert planes are stored together by expert, while upstream
            # shards sort all scales ahead of all weights. Drop each range
            # just read to avoid displacing the active worker's hot pages.
            for j,(offset,size) in enumerate(segments(layout,meta,run.offset,run.end,len(raw))):
                if j%256==0:
                    throttle(args.sensor)
                result.update(read(layout.fd,size,offset))
                os.posix_fadvise(layout.fd,offset,size,os.POSIX_FADV_DONTNEED)
        elif run.source == 'table':
            first = 0 if number==47 else 384006168
            total = (run.end-run.offset)//256
            check(total == (384006168 if number==47 else 384016682), 'Bad table length')
            with paths[runs[1]].open('rb') as tail:
                for i in range(0,total,ROWS):
                    if i % (ROWS*32) == 0:
                        throttle(args.sensor)
                    n = min(total-i,ROWS)
                    offset = layout.table+(first+i)*512
                    bf = read(layout.fd,n*512,offset)
                    scales = tail.read(n*8)
                    codes = codec.codes(bf,scales)
                    result.update(codes)
                    chunks.append(sha(codes+scales))
                    os.posix_fadvise(layout.fd,offset,n*512,os.POSIX_FADV_DONTNEED)
                    if i % (ROWS*128) == 0:
                        print(f'Engram shard {number} at {i/total:.1%}',flush=True)
    check(result.hexdigest() == expected, f'Shard {number} SHA-256 mismatch: {result.hexdigest()}')
    check(info['model'] == identity(args.model) and files == {p.name:identity(p) for p in paths.values()},
          'Inputs changed while checking')
    atomic(record,json.dumps(dict(**info,chunks=chunks,rows=ROWS)).encode())
    print(f'Verified shard {number} against original SHA-256 in {time.monotonic()-clock:.2f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('headers','model','cache','codec','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--sensor',type=Path)
    parser.add_argument('--shards',type=int,nargs='+',choices=(*range(2,44),47,48))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    lock = os.open(args.output, os.O_DIRECTORY)
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    codec = Codec(args.codec)
    with args.model.open('rb') as fp:
        layout = Layout(fp)
        for number in args.shards or (2,43,47,48,*range(3,43)):
            verify(args,layout,number,codec)


if __name__=='__main__':
    main()
