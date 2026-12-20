"""Matched decode and optional 256K retrieval on an isolated local Redgum worker."""
import argparse
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer


def screenshot():
    image = Image.new("RGB", (640,480), "white")
    font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
    ImageDraw.Draw(image).multiline_text((25,90),
        "src/check.py:17\n\nexpected: 427\n  actual: 472\n\nFAIL: total mismatch", font=font, fill="#111133")
    out = BytesIO()
    image.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


class Trial:
    def __init__(self, filler):
        self.tokenizer = Tokenizer.from_file(str(Path(os.environ["REDGUM_TOKENIZER"])/"tokenizer.json"))
        self.data = screenshot()
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.notes = list(map(int, filler.read_text().split()))
        self.head = self.ids("<｜begin▁of▁sentence｜><｜User｜>Remember this screenshot. You will need both numbers."
                             "\n\n<｜deepseek_image｜>\n\nIgnore the following survey notes.\n")
        self.plain = self.ids("<｜begin▁of▁sentence｜><｜User｜>Ignore the following survey notes.\n")

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def generate(self, visual, length, limit, matched=False):
        head = self.head if visual else self.plain
        question = ("Output the integers from 1 to 500 in decimal, one integer per line, in order. "
                    "Begin directly with 1. No explanations." if matched else
                    "From the screenshot at the start of the conversation, what were the expected and actual "
                    "numbers? Reply only with the two numbers separated by one space.")
        tail = self.ids("\n" + question + "<｜Assistant｜></think>")
        # A 640x480 image expands a single placeholder into 206 positions.
        n = length - len(head) - len(tail) - (205 if visual else 0)
        start = 1000-n if matched else 90
        middle = self.notes[start:start+n]
        if len(middle) != n or 129264 in middle:
            raise ValueError("Provide enough text tokens without image placeholders")
        body = dict(prompt=head+middle+tail, max_tokens=limit, temperature=0, stream=True,
                    stream_options=dict(include_usage=True))
        if visual:
            body["redgum_images"] = [self.data]
        if matched:
            body["cache_prompt"] = False
        req = urllib.request.Request("http://127.0.0.1:18081/v1/completions",
                                     json.dumps(body).encode(), {"Content-Type":"application/json"})
        answer = ""
        first = None
        begin = time.monotonic()
        with self.http.open(req, timeout=900) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.strip()==b"data: [DONE]":
                    break
                part = json.loads(line[6:])
                for choice in part["choices"]:
                    answer += choice.get("text") or ""
                    if first is None and answer.strip():
                        first = time.monotonic()-begin
                if part.get("usage"):
                    usage, timing = part["usage"], part["timings"]
        print(json.dumps(dict(visual=visual, usage=usage, timing=timing, ttft=first)),flush=True)
        assert usage["prompt_tokens"] == length
        if matched:
            assert usage["completion_tokens"] == limit and timing["cache_n"] == 0
        return answer, timing

    def matched(self):
        times = {True:[], False:[]}
        reference = None
        for visual in (False,True,True,False,False,True,True,False):
            text, timing = self.generate(visual,1024,512,matched=True)
            if reference is None:
                reference = text
            assert text == reference, "Continuation changed, cannot compare decode"
            times[visual].append(timing["decode_seconds"])
        rates = {k:511/statistics.mean(v) for k,v in times.items()}
        print("Identical continuation, image %.3f tokens/s, plain %.3f tokens/s" % (rates[True],rates[False]))
        assert abs(rates[True]/rates[False]-1) <= 0.05

    def long(self):
        try:
            self.generate(True,262136,9)
        except urllib.error.HTTPError as err:
            assert err.code == 400 and b"Image spans exceed" in err.read()
        else:
            raise AssertionError("Accepted an over-budget prompt")
        for length in (32760,262136,262136):
            answer, timing = self.generate(True,length,8)
            assert answer.strip() == "427 472", "Wrong expected/actual values"
        assert timing["cache_n"] == 262136, "Run the isolated repeat without other traffic"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filler",type=Path,help="Whitespace-separated 1214 token IDs from ordinary text")
    parser.add_argument("--long",action="store_true",help="Also prefill and repeat the 256K prompt")
    args = parser.parse_args()
    trial = Trial(args.filler)
    trial.matched()
    if args.long:
        trial.long()
