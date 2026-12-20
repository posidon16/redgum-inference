"""Compare retained plain tensors to their sources, including DSpark and the indexer."""
import argparse
import json
import math
from pathlib import Path
import re

import numpy as np

from dense import Sources
from inputs import PINS, check, digest, header, shard
from reassemble import Layout, TABLE, read, throttle


def incorporate(mapping,path,expected):
    check(digest(path)==expected, f'Bad source digest for {path.name}')
    raw=header(path)
    for name,t in json.loads(raw[8:]).items():
        if name!='__metadata__':
            mapping[name]=path,len(raw)+t['data_offsets'][0],t


def piece(mapping,spec):
    key=spec['tensor']
    path,start,desc=mapping[key]
    shape=spec['shape']
    a,b=desc['data_offsets']
    size=(b-a)//math.prod(desc['shape'])
    check(size*math.prod(desc['shape'])==b-a and size in (1,2,4,8),'Bad item size')
    if key!=spec['name']:
        m=re.fullmatch(re.escape(key)+r'\[(\d+):(\d+)\]',spec['name'])
        check(m, 'Bad slice '+spec['name'])
        i,j=map(int,m.groups())
        check(0<=i<j<=desc['shape'][0] and [j-i]+desc['shape'][1:]==shape, 'Unexpected slice')
        start+=size*i*math.prod(shape[1:])
    else:
        check(shape==desc['shape'], 'Unexpected shape '+key)
    with path.open('rb') as f:
        return read(f.fileno(),size*math.prod(shape),start)


def expand(codes,scales,shape):
    n,k=shape
    check(n%32==0 and k%32==0 and len(scales)==n*k//1024,'Bad tile shape')
    # Independent OCP E4M3 decoder. Every scaled coefficient must be
    # representable without rounding when written into the BF16 mirror.
    codes=np.frombuffer(codes,'u1').reshape(n,k)
    scales=np.frombuffer(scales,'u1').reshape(n//32,k//32)
    table=np.arange(256,dtype=np.int32)
    e=(table>>3)&15
    m=table&7
    lut=np.ldexp((m+np.where(e,8,0)).astype('f4'),np.where(e,e-10,-9))
    lut[128:]*=-1
    for row in range(0,n,256):
        tile=codes[row:row+256]
        exps=scales[row//32:row//32+8].astype('i4')-127
        check(not np.any((tile&127)==127) and exps.min()>=-117 and exps.max()<=118,'Invalid MXFP8')
        values=np.ldexp(lut[tile].reshape(-1,32,k//32,32),exps[:,None,:,None])
        bits=values.view('u4')
        check(not np.any(bits&65535),'Not losslessly representable')
        yield (bits>>16).astype('<u2').tobytes()


def blocks(mapping,d):
    for p,s in zip(d['pieces'],d['scales'],strict=True):
        raw=piece(mapping,p)
        if d['form']=='derived':
            check(d['name'].endswith('.engram_gate.weight'),'Unknown derivation')
            k=p.copy()
            k['name']=k['tensor']=k['name'].replace('.q_weight','.k_weight')
            a,b=[(np.frombuffer(x,'<u2').astype('u4')<<16).view('f4') for x in (raw,piece(mapping,k))]
            yield (a*b).tobytes()
        elif d['encoding']==p['dtype']:
            yield raw
        elif d['encoding']=='f32' and p['dtype']=='bf16':
            yield (np.frombuffer(raw,'<u2').astype('u4')<<16).tobytes()
        elif d['encoding']=='bf16' and p['dtype']=='fp8_e4m3':
            yield from expand(raw,piece(mapping,s),p['shape'])
        else:
            raise ValueError('Unexpected type '+d['name'])


def compare(mapping,model,recipe,draft,sensor):
    seen=set()
    with model.open('rb') as f, recipe.open() as recipes:
        layout=Layout(f,draft)
        for d in map(json.loads,recipes):
            key=d['name']
            if key not in layout.records or key==TABLE or d['encoding'] not in ('f32','bf16','i32','i64'):
                continue
            check(key not in seen and len(layout.parts(key))==1,'Bad key '+key)
            pos,n=layout.parts(key)[0]
            stop=pos+n
            if len(seen)%16==0:
                throttle(sensor)
            for data in blocks(mapping,d):
                check(pos+len(data)<=stop and read(f.fileno(),len(data),pos)==data,'Mismatch '+key)
                pos+=len(data)
            check(pos==stop,'Incomplete '+key)
            seen.add(key)
    check(len(seen)==(86 if draft else 562), 'Incomplete scan')
    print(f'{model.name}: all {len(seen)} retained plain tensors match',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('headers','cache','verified','model','recipes','draft','inputs'):
        p.add_argument(name,type=Path)
    p.add_argument('--sensor',type=Path)
    p.add_argument('--check-sources-later',action='store_true')
    args=p.parse_args()
    inputs=Sources(args.headers,args.cache)
    if args.check_sources_later:
        print('Preliminary comparison only, pinned source verification pending',flush=True)
    else:
        inputs.verified(args.verified)
    mapping={name:value for (_,name),value in inputs.locations.items()}
    incorporate(mapping,args.recipes/'engram.safetensors',
                '0d5be0cd82d004bb218e910e6d2bec172af45330b116d9f178b9a42006c5d3cf')
    compare(mapping,args.model,args.recipes/'sources.jsonl',False,args.sensor)
    for i in (44,45,46):
        throttle(args.sensor)
        incorporate(mapping,args.inputs/shard(i),PINS['shards'][shard(i)]['sha256'])
    compare(mapping,args.draft,args.recipes/'dspark.jsonl',True,args.sensor)


if __name__=='__main__':
    main()
