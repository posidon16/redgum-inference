"""Pinned 1214 inputs, resumable downloads and read-protected sparse descriptors."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import urllib.request

PINS = json.loads(Path(__file__).with_name('1214.json').read_text())
BASE = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/' + PINS['revision'] + '/'
GIB = 1 << 30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def header(path):
    with path.open('rb') as f:
        prefix = f.read(8)
        length, = struct.unpack('<Q', prefix)
        check(0 < length < 524280, 'Bad safetensors header length')
        return prefix + f.read(length)


def pack(tensors):
    raw = json.dumps(tensors, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw


def shard(i):
    return f'model-{i:05}-of-00048.safetensors'


def reserve(root, need):
    free = shutil.disk_usage(root).free
    if free < need:
        raise RuntimeError(f'{root} needs {need/GIB:.2f} GiB free, has {free/GIB:.2f} GiB')


def fetch(name, begin, end, out):
    # The range is half-open. Retry only the missing suffix of a partial response.
    pos = out.tell()
    for attempt in range(6):
        start = begin + out.tell() - pos
        if start == end:
            return
        headers = {'Accept-Encoding': 'identity'}
        if name in PINS['shards']:
            headers['Range'] = f'bytes={start}-{end-1}'
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE+name, headers=headers), timeout=100) as r:
                if 'Range' in headers:
                    expected = f"bytes {start}-{end-1}/{PINS['shards'][name]['size']}"
                    check(r.status == 206 and r.headers.get('Content-Range') == expected,
                          f'Unexpected range response for {name}')
                else:
                    check(r.status == 200, f'Unexpected response for {name}')
                written = 0
                while chunk := r.read(1 << 20):
                    written += len(chunk)
                    check(written <= end-start, f'Oversized response for {name}')
                    out.write(chunk)
                if 'Range' in headers and written != end-start:
                    raise OSError('Truncated range')
                return
        except (OSError, http.client.IncompleteRead):
            if attempt == 5:
                raise
            if 'Range' not in headers:
                out.seek(pos)
                out.truncate()
            time.sleep(2**attempt)


class Inputs:
    def __init__(self, root, source=None, offline=False):
        self.root = root
        self.source = source
        self.offline = offline
        self.meta = root/'metadata'
        self.cache = root/'downloads'
        if source is not None:
            check(source.is_dir() and not (source/'DO-NOT-CONVERT').exists(),
                  'Expected original release files, not planning descriptors')
            check(not source.is_relative_to(root), 'Keep the source outside the conversion directory')
        for directory in [self.meta, self.cache]:
            check(not directory.is_symlink(), f'Unexpected symlink {directory}')
            directory.mkdir(exist_ok=True)

    def local(self, name):
        if self.source and (self.source/name).is_file():
            return self.source/name
        return None

    def small(self, name, start=0, stop=32 << 20):
        import io
        local = self.local(name)
        if local:
            with local.open('rb') as f:
                f.seek(start)
                return f.read(stop-start)
        check(not self.offline, f'Missing offline input {name}')
        data = io.BytesIO()
        fetch(name, start, stop, data)
        return data.getvalue()

    def prepare_one(self, name):
        is_shard = name in PINS['shards']
        path = self.meta/(name+'.header' if is_shard else name)
        if path.exists():
            raw = path.read_bytes()
        elif is_shard:
            prefix = self.small(name, 0, 524288)
            length, = struct.unpack_from('<Q', prefix)
            raw = prefix[:8+length]
        else:
            raw = self.small(name)
        expected = PINS['shards'][name]['header'] if is_shard else PINS['metadata'][name]
        check(sha(raw) == expected, f'Bad pinned metadata {name}')
        if not path.exists():
            atomic(path, raw)
        if is_shard:
            tensors = json.loads(raw[8:])
            for key in tensors.keys() & PINS['tensors'].keys():
                t = tensors[key]
                lo, hi = t['data_offsets']
                small = self.meta/(key+'.safetensors')
                tensor = dict(t, data_offsets=[0, hi-lo])
                if small.exists():
                    check(header(small) == pack({key:tensor}), f'Bad descriptor for {key}')
                    data = small.read_bytes()[len(header(small)):]
                else:
                    data = self.small(name, len(raw)+lo, len(raw)+hi)
                check(sha(data) == PINS['tensors'][key], f'Bad tensor {key}')
                if not small.exists():
                    atomic(small, pack({key:tensor})+data)

    def prepare(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(self.prepare_one, [*PINS['metadata'], *PINS['shards']]))
        cfg = json.loads((self.meta/'config.json').read_bytes())
        cfg.pop('vision_config')
        atomic(self.meta/'text.json', json.dumps(cfg).encode())
        print('Verified release metadata, 48 headers and 5 small tensors', flush=True)

    def stage(self, directory, materialized):
        idx = json.loads((self.meta/'model.safetensors.index.json').read_bytes())
        mapping = idx['weight_map']
        for name in ('tokenizer_config.json','tokenizer.json','chat_template.jinja'):
            shutil.copyfile(self.meta/name, directory/name)
        shutil.copyfile(self.meta/'text.json', directory/'config.json')
        for name in sorted(set(mapping.values())):
            if name in materialized:
                (directory/name).symlink_to(materialized[name])
                continue
            tensors = json.loads((self.meta/(name+'.header')).read_bytes()[8:])
            for key in tensors.keys() & PINS['tensors'].keys():
                del tensors[key]
                mapping[key] = key+'.safetensors'
                shutil.copyfile(self.meta/mapping[key], directory/mapping[key])
            desc = name.replace('.safetensors', '.metadata-only.safetensors')
            for key in tensors.keys() - {'__metadata__'}:
                mapping[key] = desc
            extent = max(t['data_offsets'][1] for k,t in tensors.items() if k != '__metadata__')
            with (directory/desc).open('xb') as f:
                f.write(pack(tensors))
                f.truncate(f.tell() + extent)
        (directory/'model.safetensors.index.json').write_text(json.dumps(idx))

    def missing_bytes(self, names):
        missing = 0
        for name in names:
            if self.local(name) or (self.cache/name).exists():
                continue
            partial = self.cache/(name+'.part')
            missing += max(0, PINS['shards'][name]['size'] - (partial.stat().st_size if partial.exists() else 0))
        return missing

    def materialize(self, name):
        pin = PINS['shards'][name]
        size = pin['size']
        path = self.local(name) or self.cache/name
        partial = self.cache/(name+'.part')
        check(not partial.is_symlink(), 'Unexpected partial download link')
        if not path.exists():
            check(not self.offline, f'Missing offline shard {name}')
            with partial.open('ab') as out:
                check(out.tell() <= size, f'Oversized partial file {partial}')
                while out.tell() < size:
                    reserve(self.root, (4 << 30) + min(512 << 20, size-out.tell()))
                    fetch(name, out.tell(), min(size, out.tell()+(512 << 20)), out)
                    out.flush()
                    os.fsync(out.fileno())
            check(digest(partial) == pin['sha256'], f'Checksum mismatch, inspect {partial}')
            partial.rename(path)
        else:
            check(path.stat().st_size == size and digest(path) == pin['sha256'],
                  f'Checksum mismatch for {path}')
        print('Verified', name, flush=True)
        return path.resolve()

    def release(self, names):
        # Only exact, validated downloads owned by this workspace are disposable.
        for name in names:
            path = self.cache/name
            if path.is_file() and not path.is_symlink() and not self.local(name):
                check(path.stat().st_nlink == 1 and path.stat().st_size == PINS['shards'][name]['size'],
                      f'Unexpected cache entry {path}')
                path.unlink()
