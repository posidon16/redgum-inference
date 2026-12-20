"""Exercise byte preservation, geometry and padding with small in-memory fixtures."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools/conversion'))
from audit import expand
from dense import matrices, START
from native_table import COUNTS, length, pack_rows, pieces, preamble, unpack_rows
from reassemble import ROWS


class Native(unittest.TestCase):
    def test_geometry(self):
        specs=list(matrices())
        self.assertEqual(len(set(m[0] for m in specs)),564)
        total=START
        for _,shard,parts,start,n,k in specs:
            self.assertTrue(n%(32*len(parts))==0 and k%32==0 and start%32==0)
            total+=2*n*k if shard in (2,43) else n*k*1025//1024
        self.assertLess(total,9<<30)
        for mode in (0,15,16):
            header=preamble(COUNTS,mode)
            self.assertEqual(len(header),4096)
            self.assertEqual(struct.unpack_from('<8s5Q',header),
                             (b'RGE1214\0',1,mode,*COUNTS,4096+sum(length(n,mode) for n in COUNTS)))
            self.assertLess(4096+sum(length(n,mode) for n in COUNTS),196<<30)

    def test_pack(self):
        for n in (1,14,15,16,30,31,512):
            raw=bytes(range(256))*n
            scales=bytes(range(116,124))*n
            for mode in (0,15,16):
                parts=pack_rows(raw,scales,mode)
                self.assertEqual(unpack_rows(parts,n,mode),(raw,scales))
                self.assertEqual(sum(map(len,parts)),length(n,mode))
                self.assertEqual([size for _,size in pieces(mode,4096,ROWS+n,ROWS,n)],
                                 list(map(len,parts)))
        with self.assertRaises(ValueError):
            pieces(15,4096,30,1,10)
        with self.assertRaises(ValueError):
            unpack_rows((bytes(4095)+b'X',),15,15)
        with self.assertRaises(ValueError):
            unpack_rows((bytes(300)+b'X'+bytes(3795),),1,15)

    def test_exact_mxfp8(self):
        # Positive and negative zero, minimum subnormal, one, max finite.
        codes=bytes([0,128,1,56,126,254])+bytes(1018)
        output=b''.join(expand(codes,b'\x7f',(32,32)))
        self.assertEqual(struct.unpack_from('<6H',output),(0,0x8000,0x3b00,0x3f80,0x43e0,0xc3e0))
        with self.assertRaises(ValueError):
            list(expand(bytes([127])*1024,b'\x7f',(32,32)))


if __name__=='__main__':
    unittest.main()
