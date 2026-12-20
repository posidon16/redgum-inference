"""Build the original dense sidecar of a Redgum 1214 checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct

from inputs import GIB, atomic, check, reserve, shard, PINS
from recover import describe, range_path
from reassemble import identity

# The same sidecar is used to test original dense weights on a legacy
# checkpoint before replacing the large table. Matrix shapes are implicit
# in the index. All quantization tiles are whole 32x32 blocks.
PREAMBLE = struct.Struct('<8sQQ')
ENTRY = struct.Struct('<64sIIQQ')
START = 65536


def matrices():
    yield 'token_embd.weight', 2, ['embed'], 0, 129280, 5120
    yield 'output.weight', 43, ['head'], 0, 129280, 5120
    for i in range(40):
        prefix = f'blk.{i}.'
        def matrix(name, parts, n, k, start=0, num=i+3):
            return (prefix+name+'.weight', num, [f'layers.{i}.'+p for p in parts], start,n,k)
        yield matrix('attn_q_a',['attn.wq_a'],1280,5120)
        yield matrix('attn_q_b',['attn.wq_b'],32768,1280)
        yield matrix('attn_kv',['attn.wkv'],512,5120)
        for g in range(8):
            yield matrix(f'attn_output_a.g{g}',['attn.wo_a'],1024,4096,1024*g)
        yield matrix('attn_output_b',['attn.wo_b'],5120,8192)
        yield matrix('ffn_gate_up_shexp',['ffn.shared_experts.w1','ffn.shared_experts.w3'],4608,5120)
        yield matrix('ffn_down_shexp',['ffn.shared_experts.w2'],5120,2304)
        if i in (1,14):
            yield matrix('engram_kv',['engram.wkv'],25600,6144,num=47 if i==1 else 48)


class Sources:
    def __init__(self, headers, cache):
        self.locations = {}
        self.files = {}
        for i in (*range(2,44),47,48):
            raw,meta,runs = describe(headers,i)
            self.files[i] = {}
            for run in runs:
                if run.source != 'download':
                    continue
                path = range_path(cache,i,run)
                self.files[i][path.name] = identity(path)
                for name,t in meta.items():
                    a,b = t['data_offsets']
                    if run.offset <= a+len(raw) and b+len(raw) <= run.end:
                        self.locations[i,name] = path,a+len(raw)-run.offset,t

    def verified(self, folder):
        for i,files in self.files.items():
            record=json.loads((folder/f'shard-{i:02}.json').read_bytes())
            check(record['files']==files and record['sha256']==PINS['shards'][shard(i)]['sha256'],
                  f'Unverified source {i}')

    def extent(self, i, key, start, rows, width, dtype):
        path,off,meta = self.locations[i,key]
        check(meta['dtype']==dtype and meta['shape'][1]==width and
              start+rows<=meta['shape'][0], f'Wrong layout for {key}')
        stride=width*(2 if dtype=='BF16' else 1)
        return path,off+start*stride,rows*stride


def spans(inputs, spec):
    name,i,parts,start,rows,width=spec
    bf=i in (2,43)
    n=rows//len(parts)
    for part in parts:
        yield inputs.extent(i,part+'.weight',start,n,width,'BF16' if bf else 'F8_E4M3')
    if not bf:
        for part in parts:
            yield inputs.extent(i,part+'.scale',start//32,n//32,width//32,'F8_E8M0')


def build(inputs, dest):
    reserve(dest.parent, 11*GIB)
    check(not dest.exists() and not dest.is_symlink(), 'Refusing to overwrite dense file')
    tmp=dest.with_suffix('.building')
    side=dest.with_suffix('.hashes.json')
    check(not side.exists() and not side.is_symlink(), 'Dense hash file already exists')
    entries=[]
    hashes={}
    with tmp.open('xb') as out:
        out.seek(START)
        for spec in matrices():
            name,number,_,_,rows,cols=spec
            pos=out.tell()
            digest=hashlib.sha256()
            for path,offset,size in spans(inputs,spec):
                with path.open('rb') as src:
                    src.seek(offset)
                    while size:
                        chunk=src.read(min(8<<20,size))
                        check(chunk, f'Short read in {path}')
                        digest.update(chunk)
                        out.write(chunk)
                        size-=len(chunk)
            n=out.tell()-pos
            check(n==(2*rows*cols if number in (2,43) else rows*cols*1025//1024),name)
            entries.append(ENTRY.pack(name.encode(),rows,cols,pos,n))
            hashes[name]=digest.hexdigest()
        end=out.tell()
        check(len(entries)==len(hashes)==564 and end<=9*GIB,'Dense coverage mismatch')
        out.seek(0)
        out.write(PREAMBLE.pack(b'RGD1214\0',end,len(entries)))
        out.write(b''.join(entries))
        check(out.tell()<=START, 'Index too long')
        out.flush()
        os.fsync(out.fileno())
    with tmp.open('rb') as f:
        for entry in entries:
            name,_,_,pos,n=ENTRY.unpack(entry)
            name=name.rstrip(b'\0').decode()
            digest=hashlib.sha256()
            f.seek(pos)
            while n:
                block=f.read(min(8<<20,n))
                check(block, 'Incomplete dense file')
                digest.update(block)
                n-=len(block)
            check(digest.hexdigest()==hashes[name], f'Bad output {name}')
    atomic(side,json.dumps(hashes,indent=2).encode())
    os.link(tmp,dest)
    tmp.unlink()
    d=os.open(dest.parent,os.O_DIRECTORY)
    try:
        os.fsync(d)
    finally:
        os.close(d)
    print(f'Wrote {len(entries)} original matrices, {end/GIB:.5f} GiB')


def verify_index(path):
    """Check the complete sidecar against its post-assembly independent readback."""
    hashes=json.loads(path.with_suffix('.hashes.json').read_bytes())
    check(len(hashes)==564 and not path.is_symlink(),'Missing dense digests')
    with path.open('rb') as f:
        size=path.stat().st_size
        check(f.read(PREAMBLE.size)==PREAMBLE.pack(b'RGD1214\0',size,564),'Dense preamble')
        entries=[f.read(ENTRY.size) for _ in range(564)]
        f.seek(START)
        for raw,spec in zip(entries,matrices(),strict=True):
            name,num,_,_,rows,cols=spec
            n=2*rows*cols if num in (2,43) else rows*cols*1025//1024
            check(raw==ENTRY.pack(name.encode(),rows,cols,f.tell(),n),'Dense index '+name)
            h=hashlib.sha256()
            while n:
                b=f.read(min(8<<20,n))
                check(b,'Short dense file')
                h.update(b)
                n-=len(b)
            check(h.hexdigest()==hashes[name], 'Dense digest '+name)
        check(f.tell()==size,'Dense tail')
    return hashes


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('headers','cache','verified','dest'):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    inputs=Sources(args.headers,args.cache)
    inputs.verified(args.verified)
    build(inputs,args.dest)
