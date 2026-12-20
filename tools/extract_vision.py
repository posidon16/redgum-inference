"""Extract only the BF16 vision tower, aligner, delimiters and FP32 VL router biases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
from urllib.request import Request, urlopen

REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
BASE = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/" + REVISION
EXPECTED = "738f4fb1c922d8abe4a62c77c1bf82d58791c9ae18b5fbe1dba4f6cfa821cc2b"
PREFIX = 524288


def schema():
    yield "vision.patch_embed.proj.weight", [1024, 588]
    yield "vision.patch_embed.proj.bias", [1024]
    for layer in range(32):
        for name, shape in [
            ("norm1.weight", [1024]), ("attn.wqkv.weight", [3072, 1024]),
            ("attn.wqkv.bias", [3072]), ("attn.wo.weight", [1024, 1024]),
            ("attn.wo.bias", [1024]), ("norm2.weight", [1024]),
            ("mlp.w1.weight", [5632, 1024]), ("mlp.w2.weight", [1024, 2816]),
        ]:
            yield f"vision.blocks.{layer}.{name}", shape
    yield "vision.norm.weight", [1024]
    for proj, width in [("w1", 9216), ("w2", 5120)]:
        yield f"aligner.{proj}.weight", [5120, width]
        yield f"aligner.{proj}.bias", [5120]
    for kind in ["start", "end", "newline"]:
        yield f"image_{kind}", [5120]
    for layer in range(40):
        yield f"layers.{layer}.ffn.gate.bias_vl", [384]


def layout():
    offset = 0
    table = {}
    for name, shape in schema():
        fp32 = name.endswith("bias_vl")
        end = offset + math.prod(shape) * (4 if fp32 else 2)
        table[name] = dict(dtype="F32" if fp32 else "BF16", shape=shape, data_offsets=[offset, end])
        offset = end
    body = json.dumps(table, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 64)
    return table, struct.pack("<Q", len(body)) + body, offset


def read_range(name, start, end, source):
    if source:
        with (source / name).open("rb") as f:
            f.seek(start)
            data = f.read(end - start)
        if len(data) != end - start:
            raise ValueError(f"Short local file {name}")
        return data
    for attempt in range(5):
        try:
            req = Request(f"{BASE}/{name}", headers={"Range": f"bytes={start}-{end-1}",
                                                      "Accept-Encoding": "identity"})
            with urlopen(req, timeout=90) as resp:
                if resp.status != 206 or not resp.headers.get("Content-Range", "").startswith(
                        f"bytes {start}-{end-1}/"):
                    raise ValueError(f"Unexpected range response for {name}")
                data = resp.read(end - start + 1)
                if len(data) != end - start:
                    raise OSError("Truncated range")
                return data
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def extract(path, source=None, jobs=3):
    if path.exists():
        raise FileExistsError(path)
    if source and (source / "DO-NOT-CONVERT").exists():
        raise ValueError("Sparse header files contain no weights")
    table, header, size = layout()
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "vision.part"
        with temp.open("xb", buffering=0) as out:
            out.write(header)
            out.truncate(len(header) + size)

            def shard(num):
                name = f"model-{num:05d}-of-00048.safetensors"
                prefix = read_range(name, 0, PREFIX, source)
                n = struct.unpack_from("<Q", prefix)[0] + 8
                if n > len(prefix):
                    raise ValueError("Unexpected shard metadata size")
                meta = json.loads(prefix[8:n])
                chunks = []
                for k in table.keys() & meta.keys():
                    src, dst = meta[k], table[k]
                    a, b = src["data_offsets"]
                    c, d = dst["data_offsets"]
                    if (src["shape"] != dst["shape"] or src["dtype"] != dst["dtype"]
                            or b - a != d - c or a < 0):
                        raise ValueError(f"Unexpected tensor layout {k}")
                    chunks.append((a+n, b+n, c+len(header), k))
                chunks.sort()
                groups = []
                for a, b, offset, k in chunks:
                    if not groups or a != groups[-1][-1][1]:
                        groups.append([])
                    groups[-1].append((a, b, offset, k))
                for group in groups:
                    first, last = group[0][0], group[-1][1]
                    data = prefix if last <= PREFIX else read_range(name, first, last, source)
                    origin = 0 if last <= PREFIX else first
                    for a, b, offset, k in group:
                        part = memoryview(data)[a-origin:b-origin]
                        if os.pwrite(out.fileno(), part, offset) != b-a:
                            raise OSError("Short output write")
                print(f"Shard {num:02d}  {len(chunks)} tensors", flush=True)
                return [c[-1] for c in chunks]

            with ThreadPoolExecutor(jobs) as pool:
                found = [k for group in pool.map(shard, range(1, 43)) for k in group]
            if sorted(found) != sorted(table):
                raise ValueError("Incomplete or duplicate tensor set")
            os.fsync(out.fileno())
        with temp.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        print(len(table), "tensors", size, "payload bytes", digest)
        if digest != EXPECTED:
            raise ValueError("Vision file checksum mismatch")
        os.link(temp, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Local full shard directory instead of HTTPS")
    args = parser.parse_args()
    extract(args.output, args.source)
