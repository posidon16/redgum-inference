"""Check attachment changes, repeats, ordering and image-to-code workflows on loopback."""
import base64
from io import BytesIO
import json

import os
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

url = "http://127.0.0.1:"+str(int(os.getenv("REDGUM_TEST_PORT","18082")))+"/v1/chat/completions"
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
model = "deepseek-v4.1-flash-1214"


def make(kind):
    font = ImageFont.truetype("DejaVuSansMono.ttf", 30)
    canvas = Image.new("RGB", (800, 540), "white")
    draw = ImageDraw.Draw(canvas)
    if kind in ("red","blue"):
        draw.rectangle((220,90,580,450), fill=kind)
    elif kind=="ui":
        draw.rounded_rectangle((220,215,580,325), 18, fill="#1644ca")
        draw.text((400,270),"Save draft",anchor="mm",font=font,fill="white")
    elif kind=="graph":
        for i,label in enumerate(["Gateway","Queue","Worker"]):
            x=30+270*i
            draw.rectangle((x,210,x+200,330),outline="black",width=4)
            draw.text((x+100,270),label,anchor="mm",font=font,fill="black")
            if i<2:
                draw.line((x+200,270,x+266,270),fill="black",width=4)
                draw.polygon([(x+248,258),(x+267,270),(x+248,282)], fill="black")
    elif kind=="trace":
        draw.multiline_text((40,100),"File: app.py, line 71\n    print(total / count)\nZeroDivisionError: division by zero",
                            font=font,fill="black",spacing=14)
    elif kind=="chart":
        for i,(name,height) in enumerate([("A",120),("B",315),("C",175)]):
            x=160+i*180
            draw.rectangle((x,425-height,x+100,425),fill="#1644ca")
            draw.text((x+50,455),name,anchor="mm",font=font,fill="black")
    elif kind=="code":
        draw.multiline_text((40,100),"def count_jobs(rows):\n    return len(rows)",font=font,fill="black")
    else:
        raise ValueError(kind)
    return canvas


def image(kind, fmt="PNG"):
    f=BytesIO()
    make(kind).save(f,fmt)
    uri="data:image/"+fmt.lower()+";base64,"+base64.b64encode(f.getvalue()).decode()
    return dict(type="image_url",image_url=dict(url=uri))


def check(label, history, validate):
    data=dict(messages=history,model=model,max_tokens=128,temperature=0, reasoning_effort="none")
    req=urllib.request.Request(url,json.dumps(data).encode(),{"Content-Type":"application/json"})
    start=time.monotonic()
    with http.open(req,timeout=120) as r:
        result=json.load(r)
    answer=result["choices"][0]["message"]["content"].strip()
    ok=validate(answer.lower().strip(" .\n"))
    print(json.dumps(dict(case=label,ok=ok,seconds=time.monotonic()-start,
                          answer=answer,usage=result["usage"])),flush=True)
    if not ok:
        failures.append(label)
    return answer


def ask(text, *images):
    return dict(role="user",content=[*images,dict(type="text",text=text)])


if __name__=="__main__":
    failures=[]
    question="What color is the square? Give just one lowercase word."
    for i,color in enumerate(["blue","blue","red","blue"]):
        check("switch"+str(i),[ask(question,image(color))],lambda s:s==color)
    for fmt in ["WEBP","JPEG"]:
        check(fmt,[ask(question,image("red",fmt))],lambda s:s=="red")
    for first,last in [("blue","red"),("red","blue")]:
        turn=ask("Name both colors in order. Reply with two color words only.",
                 image(first),image(last))
        ans=check("order-"+first,[turn],lambda s:s.replace(",","").split()==[first,last])
        check("follow-"+first,[turn,dict(role="assistant",content=ans),ask("Which came last? Reply with one word.")],
              lambda s:s==last)
    for first,last in [("red","blue"),("blue","red")]:
        content=[dict(type="text",text="Panel A:"),image(first),
                 dict(type="text",text="Panel B:"),image(last),
                 dict(type="text",text="Which color is in panel B? Answer with just the color.")]
        check("interleaved-"+first,[dict(role="user",content=content)],lambda s:s==last)
    check("ui",[ask("Implement the button in HTML. Only return one button element.",image("ui"))],
          lambda s:"<button" in s and "save draft" in s and "</button>" in s)
    check("graph",[ask("What component comes immediately after Gateway? Answer with its name only.",image("graph"))],
          lambda s:s=="queue")
    check("chart",[ask("Which bar is tallest? Answer with its letter only.",image("chart"))],lambda s:s=="b")
    check("trace",[ask("What exception was raised, and what variable was zero? Give the exception name and variable only.",
                       image("trace"))],lambda s:"zerodivisionerror" in s and "count" in s)
    check("code",[ask("Transcribe the code exactly.",image("code"))],
          lambda s:"def count_jobs(rows):" in s and "return len(rows)" in s)
    if failures:
        raise SystemExit("Review "+str(failures))
