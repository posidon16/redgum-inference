"""Simulate interrupted table reclamation and publication on tiny scratch files."""
from pathlib import Path
import sys
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/conversion'))
import migrate as m
import check_native as cn


class Retirement(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.sig=dict(source=[1,2,3],packing=15)
        self.db=m.Journal(self.root,self.sig,True)
        self.addCleanup(self.db.db.close)

    def test_journal(self):
        with self.db.open(self.root,'engram.rge') as f:
            m.persist(f.fileno(),0,b'first')
        self.db.commit('table',0,'hash')
        db=m.Journal(self.root,self.sig,False)
        self.addCleanup(db.db.close)
        self.assertEqual(db.lookup('table',0),'hash')
        with db.open(self.root,'engram.rge') as f:
            self.assertEqual(f.read(),b'first')
        with self.assertRaises(ValueError):
            m.Journal(self.root,dict(self.sig,packing=0),False)
        part=self.root/'engram.rge.partial'
        dest=self.root/'engram.rge'
        os.link(part,dest)
        m.noreplace(part,dest)
        self.assertFalse(part.exists())
        with db.open(self.root,'engram.rge') as f:
            self.assertEqual(f.read(),b'first')
        dest.rename(self.root/'moved')
        dest.write_bytes(b'first')
        with self.assertRaises(ValueError):
            db.open(self.root,'engram.rge')

    def test_interruption(self):
        # Real disk writes and journaling. Replace the hole punch with
        # a write to a tiny private scratch file after checking durability.
        n=30
        args=SimpleNamespace(headers=None,codec=None,cache=None,sensor=None,packing=15,
                             consume_retired=True,output=self.root)
        tail=self.root/'tail'
        tail.write_bytes(bytes(n*8))
        proof={i:dict(rows=15,chunks=[m.sha(bytes([v])*15*256+bytes(15*8))
              for v in (2*i-94,2*i-93)]) for i in (47,48)}
        src=self.root/'src'
        src.write_bytes(b''.join(bytes([i])*15*512 for i in range(4)))
        def fake(layout,codec,file,row,start,count):
            return os.pread(layout.fd,count*256,row*512),bytes(count*8)
        released=[]
        def discard(fd,offset,size):
            idx=offset//(15*512)
            db=m.sqlite3.connect(self.root/'migration.sqlite3')
            try:
                self.assertTrue(db.execute('select digest from chunk where idx=?',(idx,)).fetchone())
            finally:
                db.close()
            os.pwrite(fd,bytes([254])*size,offset)
            released.append(idx)
            if idx==1 and len(released)==2:
                raise InterruptedError
        with (patch.object(m,'COUNTS',(n,n)),patch.object(m,'ROWS',15),
              patch.object(m,'describe',return_value=(None,None,[None,None])),
              patch.object(m,'range_path',return_value=tail),patch.object(m,'reserve'),
              patch.object(m,'recover',fake),patch.object(m,'release',discard),
              src.open('r+b') as file,self.db.open(self.root,'engram.rge') as out):
            layout=SimpleNamespace(fd=file.fileno(),table=0)
            def convert():
                m.table(args,layout,None,self.db,out,proof)
            with self.assertRaises(InterruptedError):
                convert()
            self.assertEqual(released,[0,1])
            # A corrupted saved output must stop the resume before more release.
            os.pwrite(out.fileno(),b'X',4096)
            with self.assertRaises(ValueError):
                convert()
            self.assertEqual(released,[0,1])
            os.pwrite(out.fileno(),b'\0',4096)
            convert()
            self.assertEqual(set(released),set(range(4)))
            self.assertEqual(out.tell(),0)
            self.assertEqual(os.fstat(out.fileno()).st_size,5*4096)

    def test_independent_table_readback(self):
        table=self.root/'engram.rge'
        counts=(17,25)
        for packing in (0,15):
            expected=[]
            data=bytearray(m.preamble(counts,packing))
            for layer,n in enumerate(counts):
                for start in range(0,n,15):
                    rows=min(15,n-start)
                    codes=bytes([layer+start])*256*rows
                    scales=bytes([117])*8*rows
                    expected.append(m.sha(codes+scales))
                    data.extend(m.pack_rows(codes,scales,packing)[0])
            with patch.object(cn,'COUNTS',counts),patch.object(cn,'ROWS',15):
                table.write_bytes(data)
                cn.verify_table(table,packing,expected)
                for bad in (data[:-1],data+b'x',data[:4352]+b'x'+data[4353:]):
                    table.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        cn.verify_table(table,packing,expected)

    def test_refuse_overwrite(self):
        (self.root/'core.rgm').write_bytes(b'untouched')
        with self.assertRaises(ValueError):
            self.db.open(self.root,'core.rgm')
        self.assertEqual((self.root/'core.rgm').read_bytes(),b'untouched')


if __name__=='__main__':
    unittest.main()
