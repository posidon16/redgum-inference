"""Losslessly encode original Engram values and scales in three testable layouts."""
import argparse
import ctypes as ct
import os
from pathlib import Path
import struct

import numpy as np

from inputs import GIB, check, reserve
from reassemble import Codec, Layout, ROWS, read, throttle
from recover import describe, range_path

COUNTS=(384006168,384016682)
PAGE=4096


def length(n, packing):
    return (n+14)//15*PAGE if packing==15 else n*264


def preamble(counts, packing):
    size=PAGE+sum(length(n,packing) for n in counts)
    return struct.pack('<8s5Q', b'RGE1214',1,packing,*counts,size).ljust(PAGE,b'\0')


def pack_rows(codes, scales, packing):
    n=len(scales)//8
    check(n and len(codes)==256*n and len(scales)==8*n, 'Incorrect row length')
    if packing==16:
        return codes,scales
    check(packing in (0,15),'Unsupported packing')
    buf=np.zeros(length(n,packing),dtype=np.uint8)
    if packing==15:
        view=buf.reshape(-1,PAGE)[:,:3960].reshape(-1,15,264)
        check(np.shares_memory(view,buf),'Unexpected Engram page copy')
        full=n//15
        if full:
            view[:full,:,:256]=np.frombuffer(codes,'u1',count=full*15*256).reshape(full,15,256)
            view[:full,:,256:]=np.frombuffer(scales,'u1',count=full*15*8).reshape(full,15,8)
        if n%15:
            view[-1,:n%15,:256]=np.frombuffer(codes,'u1',offset=full*15*256).reshape(-1,256)
            view[-1,:n%15,256:]=np.frombuffer(scales,'u1',offset=full*15*8).reshape(-1,8)
    else:
        buf.reshape(n,264)[:,:256]=np.frombuffer(codes,'u1').reshape(n,256)
        buf.reshape(n,264)[:,256:]=np.frombuffer(scales,'u1').reshape(n,8)
    return (buf.tobytes(),)


def unpack_buffer(block,n,packing,buffer=None):
    raw=np.frombuffer(block,'u1')
    check(packing in (0,15) and raw.size==length(n,packing),'Invalid packed extent')
    if buffer is None:
        buffer=np.empty(n*264,dtype=np.uint8)
    codes=buffer[:n*256].reshape(n,256)
    scales=buffer[n*256:n*264].reshape(n,8)
    if packing==15:
        pages=raw.reshape(-1,PAGE)
        check(not np.any(pages[:,3960:]),'Bad page padding')
        vals=pages[:,:3960].reshape(-1,15,264)
        full=n//15
        if full:
            codes[:full*15].reshape(-1,15,256)[:]=vals[:full,:,:256]
            scales[:full*15].reshape(-1,15,8)[:]=vals[:full,:,256:]
        if n%15:
            check(not np.any(vals[-1,n%15:]),'Bad end padding')
            codes[full*15:]=vals[-1,:n%15,:256]
            scales[full*15:]=vals[-1,:n%15,256:]
    else:
        vals=raw.reshape(-1,264)
        codes[:]=vals[:,:256]
        scales[:]=vals[:,256:]
    return memoryview(buffer)[:n*264]


def unpack_rows(parts,n,packing):
    if packing==16:
        return parts
    data=unpack_buffer(parts[0],n,packing)
    return bytes(data[:n*256]),bytes(data[n*256:])


class PageCodec:
    """Reuse buffers for all complete 32 MiB page groups."""
    def __init__(self,path):
        self.fn=ct.CDLL(str(path.resolve())).recover_pages
        self.fn.argtypes=[ct.c_void_p,ct.c_char_p,ct.c_void_p,ct.c_size_t]
        self.fn.restype=ct.c_int
        self.src=np.empty(ROWS*512,dtype=np.uint8)
        self.out=np.empty(length(ROWS,15),dtype=np.uint8)
        self.buf=np.empty(ROWS*264,dtype=np.uint8)

    def pack(self,layout,row,tail,start):
        pos=layout.table+row*512
        check(os.preadv(layout.fd,[self.src],pos)==len(self.src),'Short table read')
        os.posix_fadvise(layout.fd,pos,len(self.src),os.POSIX_FADV_DONTNEED)
        scales=read(tail.fileno(),ROWS*8,start*8)
        check(self.fn(self.src.ctypes.data,scales,self.out.ctypes.data,ROWS//15)==0,
              'Nonrepresentable BF16 table')
        return memoryview(self.out)


def pieces(packing,base,total,start,n):
    if packing==16:
        return [(base+start*256,n*256),(base+total*256+start*8,n*8)]
    check(packing!=15 or start%15==0,'Misaligned page')
    return [(base+length(start,packing),length(n,packing))]


def store(out, blocks, data):
    for (offset,size), raw in zip(blocks,data,strict=True):
        check(len(raw)==size,'Bad output extent')
        out.seek(offset)
        out.write(raw)
    out.flush()
    os.fdatasync(out.fileno())


def recover(layout, codec, tail, row, start, n):
    offset=layout.table+row*512
    raw=read(layout.fd,512*n,offset)
    scales=read(tail.fileno(),8*n,start*8)
    codes=codec.codes(raw,scales)
    a=np.frombuffer(scales,'u1')
    check(a.min()>=116 and a.max()<=123, 'Unexpected release scales')
    os.posix_fadvise(layout.fd,offset,n*512,os.POSIX_FADV_DONTNEED)
    return codes,scales


def sample(args):
    check(0<args.samples<=64,'Use 1–64 sample blocks per layer')
    counts=(args.samples*ROWS,)*2
    codec=Codec(args.codec)
    args.output.mkdir(exist_ok=True)
    reserve(args.output, sum(length(n,p) for n in counts for p in (0,15,16))+2*GIB)
    with args.model.open('rb') as fp:
        layout=Layout(fp)
        for packing in (15,0,16):
            path=args.output/f'sample-{packing}.rge'
            base=PAGE
            with path.open('xb+') as out:
                out.write(preamble(counts,packing))
                for layer,total in enumerate(counts):
                    number=47+layer
                    run=describe(args.headers,number)[2][1]
                    path=range_path(args.cache,number,run)
                    with path.open('rb') as tail:
                        for j in range(args.samples):
                            throttle(args.sensor)
                            start=j*ROWS
                            row=start+(COUNTS[0] if layer else 0)
                            codes,scales=recover(layout,codec,tail,row,start,ROWS)
                            blocks=pieces(packing,base,total,start,ROWS)
                            store(out,blocks,pack_rows(codes,scales,packing))
                            chk=tuple(read(out.fileno(),n,pos) for pos,n in blocks)
                            check(unpack_rows(chk,ROWS,packing)==(codes,scales),'Sample readback')
                    base+=length(total,packing)
                check(os.fstat(out.fileno()).st_size==base, 'Bad sample size')
                print('Passed sample readback',packing,base,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('headers','model','cache','codec','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--sensor',type=Path)
    parser.add_argument('--samples',type=int,default=8)
    sample(parser.parse_args())
