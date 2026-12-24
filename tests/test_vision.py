"""Offline image, token accounting and tool ordering checks. No GPU required."""
import base64
from io import BytesIO
from pathlib import Path
import sys
import unittest

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"server"))
import adapter
import protocols
import vision_input as vi


def uri(color, fmt="PNG"):
    f = BytesIO()
    Image.new("RGB", (512, 384), color).save(f, fmt)
    return "data:image/"+fmt.lower()+";base64,"+base64.b64encode(f.getvalue()).decode()


def image(color):
    return dict(type="image_url", image_url=dict(url=uri(color)))


class Images(unittest.TestCase):
    def test_patch_shapes(self):
        for fmt in ("PNG", "JPEG", "WEBP"):
            x = vi.CACHE.get(uri("red", fmt))
            self.assertEqual(len(x.data), x.h*x.w*588*2)
            self.assertLessEqual(vi.cost(x.h, x.w), 1024)
        self.assertEqual(vi.grid(640, 480), (35, 46))
        self.assertEqual(vi.cost(35, 46), 206)
        for shape in [(1,16384), (16384,1), (1,1), (1920,1080), (4096,4096)]:
            self.assertLessEqual(vi.cost(*vi.grid(*shape)), 1024)

    def test_exif_rotates_pixels_and_budget(self):
        from PIL import ImageOps
        image = Image.new("RGB", (640, 480), "red")
        image.paste("blue", (0, 0, 200, 240))
        orientation = Image.Exif()
        orientation[274] = 6
        src = BytesIO()
        image.save(src, "JPEG", exif=orientation)
        with Image.open(BytesIO(src.getvalue())) as original:
            target = BytesIO()
            ImageOps.exif_transpose(original).save(target, "PNG")
        raw = src.getvalue()
        patches = vi.decode(raw, "JPEG")
        self.assertEqual((patches.h, patches.w), vi.grid(480, 640))
        self.assertEqual(patches.digest, vi.decode(target.getvalue(), "PNG").digest)
        url = "data:image/jpeg;base64,"+base64.b64encode(raw).decode()
        self.assertEqual(vi.prompt_length([vi.IMAGE], [url]), vi.cost(patches.h, patches.w))

    def test_cache_and_accounting(self):
        a, b = uri("red"), uri("blue")
        self.assertIs(vi.CACHE.get(a), vi.CACHE.get(a))
        ids, records = vi.expand([5, vi.IMAGE, 7, vi.IMAGE, 9], [a, b])
        self.assertEqual(vi.prompt_length([5,vi.IMAGE,7,vi.IMAGE,9],[a,b]),len(ids))
        p, q = records
        self.assertNotEqual(p[1].digest, q[1].digest)
        self.assertEqual(p[0], 1)
        self.assertEqual(q[0], 2+vi.cost(p[1].h, p[1].w))
        self.assertEqual(ids[q[0]-1], 7)
        self.assertEqual(len(ids), 3+sum(vi.cost(x.h,x.w) for _,x in records))
        cache = vi.PatchCache(1)
        cache.get(a)
        self.assertEqual(cache.used, 0)

    def test_rejection(self):
        for url in ["file:///tmp/no", "http://127.0.0.1/", "https://example.org/", "data:image/png;base64,!!!",
                    "data:image/jpeg;base64,YWJj", uri("red").replace("png","webp")]:
            with self.assertRaises(ValueError):
                vi.CACHE.get(url)
        for ids,urls in [([], [uri("red")]), ([vi.IMAGE], []), ([vi.IMAGE]*9,[uri("red")]*9)]:
            with self.assertRaises(ValueError):
                vi.expand(ids,urls)
        with self.assertRaises(ValueError):
            vi.grid(4097,4096)
        f = BytesIO()
        a = Image.new("RGB",(16,16),"red")
        a.save(f,"PNG",save_all=True,append_images=[Image.new("RGB",(16,16),"blue")])
        with self.assertRaises(ValueError):
            vi.CACHE.get("data:image/png;base64,"+base64.b64encode(f.getvalue()).decode())

    def test_tool_choice_and_budget(self):
        from unittest.mock import patch
        def request(**kwargs):
            return dict(model=adapter.serve.NAME, messages=[dict(role="user", content=[image("blue")])], **kwargs)
        with self.assertRaises(ValueError):
            adapter.prepare(request(tool_choice="required"))
        data,_=adapter.prepare(request())
        n=vi.prompt_length(data["prompt"],data["redgum_images"])
        with patch.object(adapter.serve,"MAX_CTX",n+17):
            self.assertEqual(adapter.prepare(request())[0]["max_tokens"],17)
            self.assertEqual(adapter.prepare(request(max_tokens=9))[0]["max_tokens"],9)

    def test_parallel_tool_order(self):
        calls = [protocols.call(k, "snap", {}) for k in ("a", "b")]
        msgs = [dict(role="user",content="Capture both."),
                dict(role="assistant",content="",tool_calls=calls),
                dict(role="tool",tool_call_id="b",content=[image("blue")]),
                dict(role="tool",tool_call_id="a",content=[image("red")])]
        d, _ = adapter.prepare(dict(model=adapter.serve.NAME,messages=msgs))
        self.assertEqual(d["redgum_images"], [uri("red"),uri("blue")])
        self.assertEqual(d["prompt"].count(vi.IMAGE),2)

    def test_images_same_prompt(self):
        model = adapter.serve.NAME
        img = uri("blue")
        text = {"type":"text","text":"What color?"}
        native = dict(type="image",source=dict(type="base64",media_type="image/png",data=img.split(",")[1]))
        cases = [(protocols.CHAT,dict(messages=[dict(role="user",content=[image("blue"),text])])),
                 (protocols.RESPONSES,dict(input=[dict(role="user",content=[
                     dict(type="input_image",image_url=img),dict(type="input_text",text=text["text"])])])),
                 (protocols.MESSAGES,dict(messages=[dict(role="user",content=[native,text])]))]
        outputs = [adapter.prepare(protocols.normalize(k,dict(body,model=model)))[0] for k,body in cases]
        self.assertEqual(outputs[0],outputs[1])
        self.assertEqual(outputs[0],outputs[2])


if __name__ == "__main__":
    unittest.main()
