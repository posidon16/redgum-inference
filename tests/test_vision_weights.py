"""Verify the pinned extractor schema and local-only integrity checks without model downloads."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"tools"), str(ROOT/"server")]
import extract_vision as weights
import vision_input


class Layout(unittest.TestCase):
    def test_layout(self):
        schema, header, size = weights.layout()
        self.assertEqual(struct.unpack("<Q",header[:8])[0]+8,len(header))
        self.assertEqual(json.loads(header[8:]),schema)
        self.assertEqual((len(schema),len(header),size),(306,31432,970598400))
        self.assertEqual(weights.EXPECTED,vision_input.DIGEST)
        end = 0
        for name, tensor in schema.items():
            self.assertEqual(tensor["data_offsets"][0], end)
            self.assertEqual(tensor["dtype"],"F32" if name.endswith(".bias_vl") else "BF16")
            end = tensor["data_offsets"][1]
        self.assertEqual(end,size)
        for index in range(32):
            layer="vision.blocks."+str(index)+"."
            start=1206272+index*25702400
            for suffix,element in [("norm1.weight",0),("attn.wqkv.weight",1024),
                                   ("attn.wqkv.bias",3146752),("attn.wo.weight",3149824),
                                   ("attn.wo.bias",4198400),("norm2.weight",4199424),
                                   ("mlp.w1.weight",4200448),("mlp.w2.weight",9967616)]:
                self.assertEqual(schema[layer+suffix]["data_offsets"][0],start+element*2)
        for key,offset in [("vision.norm.weight",823683072),("aligner.w1.weight",823685120),
                           ("aligner.w2.weight",918067200),("image_start",970506240),
                           ("layers.0.ffn.gate.bias_vl",970536960)]:
            self.assertEqual(schema[key]["data_offsets"][0],offset)

    def test_reject_sparse_and_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)
            (source/"DO-NOT-CONVERT").touch()
            out=source/"output.safetensors"
            with self.assertRaises(ValueError):
                weights.extract(out,source)
            self.assertFalse(out.exists())
            out.write_bytes(b"saved")
            with self.assertRaises(FileExistsError):
                weights.extract(out,source)
            self.assertEqual(out.read_bytes(),b"saved")
            with self.assertRaises(ValueError):
                vision_input.verify(out)


if __name__=="__main__":
    unittest.main()
