"""Check RAD metadata, native expert bytes and representative Engram rows."""
from collections import defaultdict
import json
import subprocess

from inputs import check, header, shard

TABLE = 'per_layer_token_embd.weight'
TOKEN_MAP = 'deepseek41.engram.token_map'


def planes(plan, path):
    result = defaultdict(list)
    size = path.stat().st_size
    lines = subprocess.check_output([plan.binary/'rad-info', '--planes', '*', path], text=True)
    for line in lines.splitlines():
        offset, length, name = line.split()
        start, count = int(offset), int(length)
        check(start >= 0 and count > 0 and start + count <= size, f'Invalid plane {name}')
        result[name].append([start, count])
    return dict(result)


def layout(plan, path, rows, required, old):
    actual = planes(plan, path)
    check(actual.keys() == required, f'Unexpected weights in {path}')
    for name, parts in old.items():
        check(actual.get(name) == parts, f'Plane moved during append: {name}')
    lines = subprocess.check_output([plan.binary/'rad-info', '-v', path], text=True, errors='replace')
    seen = set()
    for line in lines.splitlines():
        cols = line.split()
        if len(cols) >= 3 and cols[0] in actual:
            name = cols[0]
            row = rows[name]
            check(cols[1] == row['encoding'] and cols[2] == 'x'.join(map(str, row['shape'])),
                  f'Wrong encoding or shape: {name}')
            seen.add(name)
    check(seen == required, 'Missing weight descriptions')
    return actual


def read_at(f, offset, size):
    f.seek(offset)
    chunk = f.read(size)
    check(len(chunk) == size, 'Short read')
    return chunk


def tensor(path, key):
    h = header(path)
    lo, hi = json.loads(h[8:])[key]['data_offsets']
    with path.open('rb') as f:
        return read_at(f, len(h)+lo, hi-lo)


def check_engram(out, offset, files):
    import numpy as np
    # Decode E4M3 independently and apply the E8M0 multiplier per 32 columns.
    lut = np.array([(-1 if i & 128 else 1) * ((i & 7)/512 if (i & 120) == 0 else
                    (1+(i & 7)/8)*2**(((i >> 3) & 15)-7)) for i in range(256)], dtype='<f4')
    first = 0
    for layer, index in [(1, 47), (14, 48)]:
        path = files[shard(index)]
        h = header(path)
        info = json.loads(h[8:])
        key = f'layers.{layer}.engram.embed.'
        wt, sc = info[key+'weight'], info[key+'scale']
        count = wt['shape'][0]
        check(wt['shape'] == [count, 256] and sc['shape'] == [count, 8], 'Unexpected table')
        with path.open('rb') as src:
            for i in [0, 1, 65535, 65536, count-2, count-1, *range(count//31, count, count//31)]:
                codes = read_at(src, len(h)+wt['data_offsets'][0]+i*256, 256)
                scales = read_at(src, len(h)+sc['data_offsets'][0]+i*8, 8)
                exp = np.frombuffer(scales, 'u1').astype('i4') - 127
                decoded = np.ldexp(lut[np.frombuffer(codes, 'u1')], np.repeat(exp, 32))
                raw = read_at(out, offset+(first+i)*512, 512)
                restored = (np.frombuffer(raw, '<u2').astype('<u4') << 16).view('<f4')
                check(np.array_equal(restored, decoded), f'Engram mismatch {layer}, row {i}')
        first += count
    check(first == 768022850, 'Wrong Engram length')


def experts(out, files, rows, names, actual, layer):
    path = files[shard(layer + (3 if layer < 40 else 4))]
    h = header(path)
    info = json.loads(h[8:])
    check(len(names) == (768 if layer < 40 else 256), f'Unexpected expert count: {layer}')
    with path.open('rb') as src:
        for name in sorted(names):
            row = rows[name]
            check(row['encoding'] == 'fp4_e2m1*e8m0[1x32]', f'Expected MXFP4: {name}')
            for key, (offset, size) in zip(('pieces', 'scales'), actual[name], strict=True):
                out.seek(offset)
                for piece in row[key]:
                    lo, hi = info[piece['tensor']]['data_offsets']
                    original = read_at(src, len(h)+lo, hi-lo)
                    check(out.read(len(original)) == original, f'Native bytes differ: {name}')
                check(out.tell() == offset+size, f'Wrong size: {name}')
    print(f'Checked every expert weight and scale in layer {layer}', flush=True)


def verify(plan, path, rows, required, old, files):
    actual = layout(plan, path, rows, required, old)
    fresh = required - old.keys()
    with path.open('rb') as out:
        if TABLE in fresh:
            (offset, size), = actual[TABLE]
            check(size == 768022850*512, 'Unexpected size for BF16 Engram')
            check_engram(out, offset, files)
        if TOKEN_MAP in fresh:
            (part,) = actual[TOKEN_MAP]
            expected = tensor(plan.inputs.meta/'engram.safetensors', 'engram.token_map')
            check(read_at(out, *part) == expected, 'Token map mismatch')
        by_layer = defaultdict(list)
        for name in fresh:
            if '_exps.' in name:
                by_layer[rows[name]['layer']].append(name)
        for layer, names in sorted(by_layer.items()):
            experts(out, files, rows, names, actual, layer)
    print(f'Checked {len(required):,} weights', flush=True)
    return actual
