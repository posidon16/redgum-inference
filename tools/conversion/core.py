"""Lay out the 1214 native core. No quantized dense payloads are copied."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import struct

from dense import matrices
from inputs import GIB, check
from reassemble import Layout, TABLE, WEIGHT, read

MAGIC=int.from_bytes(b'RGM1214\0','little')
EXPERT_BYTES=6*5120*1152//32*17
START=4<<20


def aligned(n, stride=4096):
    return ((n+stride-1)//stride)*stride


@dataclass(frozen=True)
class Copy:
    source:int
    dest:int
    size:int


class Core:
    def __init__(self,layout):
        h=list(layout.header)
        self.plain=[]
        self.layers=[]
        self.records={}
        self.planes=[]
        pos=START
        external={name:(rows,cols) for name,_,_,_,rows,cols in matrices()}
        external[TABLE]=(768022850,256)
        for key,source in layout.records.items():
            w=list(source)
            if key in external:
                check(w[4]==2 and w[5:7]==list(external[key]), 'External dimensions '+key)
                w[3]=9 if key==TABLE else 8
                w[14:18]=[0]*4
            elif '_exps.' not in key:
                check(w[14]==1 and w[3] in (0,2,3,5),'Unexpected retained weight '+key)
                off,n=layout.parts(key)[0]
                pos=aligned(pos,64)
                self.plain.append(Copy(off,pos,n))
                w[15:18]=[len(self.planes),pos,n]
                self.planes.append((pos,n))
                pos+=n
            else:
                continue
            self.records[key]=w
        check(len(self.plain)==562 and len(self.records)==1127,'Incomplete plain tensors')
        pos=aligned(pos)
        self.expert_start=pos
        for layer in range(40):
            start=pos
            initial=None
            for expert in range(384):
                for name in ('gate_up','down'):
                    key=f'blk.{layer}.ffn_{name}_exps.{expert}.weight'
                    w=list(layout.records[key])
                    check(w[3]==4 and w[14]==2,'Bad expert type')
                    w[15:17]=[len(self.planes),pos]
                    for off,n in layout.parts(key):
                        if initial is None:
                            initial=off
                        check(off==initial+pos-start and off%4096==0 and n%4096==0,
                              'Unexpected expert extent '+key)
                        self.planes.append((pos,n))
                        pos+=n
                    check(w[17]==pos-w[16], 'Expert plane gap')
                    self.records[key]=w
            check(pos-start==384*EXPERT_BYTES,'Incomplete expert layer')
            self.layers.append(Copy(initial,start,pos-start))
        check(len(self.planes)==62002 and len(self.records)==len(layout.records),'Bad native index')
        taken=sorted((s.source,s.source+s.size) for s in self.layers)
        check(taken[0][0]>=layout.table+768022850*512 and
              all(b<=c for (_,b),(c,_) in zip(taken,taken[1:])),'Expert overlap')
        self.index_offset=pos
        h[0]=MAGIC
        h[21:23]=[START,pos-START]
        h[14]=len(self.planes)
        index=bytearray()
        def put(field,buf):
            index.extend(bytes(-len(index)%8))
            h[field]=pos+len(index)
            index.extend(buf)
        put(7,layout.names)
        put(9,read(layout.fd,h[10]*24,h[9]))
        put(11,b''.join(WEIGHT.pack(*self.records[k]) for k in layout.records))
        put(13,b''.join(struct.pack('<QQ',*p) for p in self.planes))
        put(15,read(layout.fd,h[16]*568,h[15]))
        put(17,read(layout.fd,h[18],h[17]))
        h[1]=h[19]=self.size=pos+len(index)
        check(h[20]==0 and self.size<270*GIB,'Unexpected trailer')
        self.header=struct.pack('<30Q',*h)
        self.index=bytes(index)

    def metadata(self,source,output,write=False):
        digest=hashlib.sha256()
        def checked(pos,data):
            if write:
                check(os.pwrite(output,data,pos)==len(data),'Short metadata write')
            check(read(output,len(data),pos)==data,'Metadata readback')
            digest.update(data)
        checked(0,self.header)
        for item in self.plain:
            checked(item.dest,read(source,item.size,item.source))
        checked(self.index_offset,self.index)
        check(os.fstat(output).st_size==self.size,'Bad core size')
        if write:
            os.fsync(output)
        return digest.hexdigest()

    def chunks(self,experts=4):
        check(384%experts==0,'Bad chunk size')
        size=experts*EXPERT_BYTES
        for layer in self.layers:
            for j in range(0,layer.size,size):
                yield Copy(layer.source+j,layer.dest+j,size)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    args=p.parse_args()
    with args.source.open('rb') as f:
        plan=Core(Layout(f))
        print(f'{len(plan.plain)} plain, {len(plan.layers)} expert layers, {plan.size/GIB:.5f} GiB')
