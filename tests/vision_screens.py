"""Check three sizes of synthetic terminal screenshots against an isolated local adapter."""
import argparse
import base64
from io import BytesIO
import json
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def make(size, i):
    w, h = size
    bg = Image.new("RGB", size, "#152036")
    pen = ImageDraw.Draw(bg)
    font = ImageFont.truetype("DejaVuSansMono.ttf", max(19,w//43))
    pen.text((w//12,h//5), "Build report", font=font, fill="#fff")
    pen.text((w//12,h//3), "Job status: FAILED", font=font, fill="#FFCC54")
    pen.text((w//12,h//2), f"Error: E{323+i}", font=font, fill="#FFFFFF")
    for j in range(4):
        pen.rectangle((w//12,h*2//3+j*h//25,w//12+(j+1)*w//7,h*2//3+j*h//25+h//40), fill="#7eafff")
    buf = BytesIO()
    bg.save(buf, "PNG")
    return buf.getvalue()


def run(extra_hd=False):
    url = "http://127.0.0.1:18082/v1/chat/completions"
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    question = "What is the error code? Respond with just the code including the letter."
    failed = []
    sizes = [(1920,1080)] if extra_hd else [(640,480),(1280,720),(1920,1080)]
    for size in sizes:
        for i in (range(3,12) if extra_hd else range(3)):
            data = "data:image/png;base64,"+base64.b64encode(make(size,i)).decode()
            content = [dict(type="image_url",image_url=dict(url=data)),dict(type="text",text=question)]
            body = dict(messages=[dict(role="user",content=content)], model="deepseek-v4.1-flash-1214",
                        max_tokens=12, temperature=0, reasoning_effort="none")
            for repeat in (0,1):
                req = urllib.request.Request(url,json.dumps(body).encode(),{"Content-Type":"application/json"})
                start = time.monotonic()
                with http.open(req,timeout=90) as response:
                    res = json.load(response)
                answer = res["choices"][0]["message"]["content"]
                ok = answer.strip()==f"E{323+i}"
                print(size,i,repeat,answer,ok,round(time.monotonic()-start,3),res["usage"],flush=True)
                if not ok:
                    failed.append((size,i,repeat))
    if failed:
        raise SystemExit("Unexpected screenshot answers: "+str(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra-hd",action="store_true",help="Nine additional 1080p error codes")
    run(parser.parse_args().extra_hd)
