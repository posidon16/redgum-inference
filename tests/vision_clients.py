"""Run against an isolated local Redgum adapter with vision enabled. Uses synthetic data only."""
import base64
import io
import json
import os
from PIL import Image, ImageDraw
from anthropic import Anthropic
from openai import OpenAI
import urllib.error
import urllib.request

url = "http://127.0.0.1:"+str(int(os.getenv("REDGUM_TEST_PORT", "18082")))
o = OpenAI(base_url=url+"/v1", api_key="local", max_retries=0, timeout=180)
a = Anthropic(base_url=url, api_key="local", max_retries=0, timeout=180)
model = "deepseek-v4.1-flash-1214"
opts = dict(model=model, temperature=0, reasoning_effort="none")
messages_opts = dict(model=model, extra_body={"temperature": 0}, thinking={"type":"disabled"})
f = io.BytesIO()
im = Image.new("RGB",(640,480),"white")
ImageDraw.Draw(im).rectangle((90,30,550,450), fill="blue")
im.save(f,"PNG")
encoded = base64.b64encode(f.getvalue()).decode()
uri = "data:image/png;base64,"+encoded
pic = dict(type="input_image", image_url=uri)
anth_pic = dict(type="image",source=dict(type="base64",media_type="image/png",data=encoded))
question = "What color is the large square? Reply with just the color."
txt = dict(type="text",text=question)
chat = [dict(role="user",content=[dict(type="image_url",image_url=dict(url=uri)),txt])]
resp = [dict(role="user",content=[pic,dict(type="input_text",text=question)])]
anth = [dict(role="user",content=[anth_pic,txt])]
schema = dict(type="object",properties=dict(color=dict(type="string")),required=["color"])
tool = dict(name="save_color",description="Save the color of the square.")
cmd = "Call save_color with the lowercase color of the square. Do not explain."
def verify(s):
    print(repr(s),flush=True)
    assert s.lower().strip().rstrip(".")=="blue"


def rejected_inputs():
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    invalid = ["file:///fixture.png", "https://example.invalid/s.png", "data:image/png;base64,!!!",
               "data:image/webp;base64,"+encoded]
    cases = [("/v1/chat/completions", dict(messages=[dict(role="user",content=[
        dict(type="image_url",image_url=dict(url=value))])])) for value in invalid]
    cases.extend([
        ("/v1/chat/completions", dict(messages=chat,tool_choice="required")),
        ("/v1/chat/completions", dict(messages=[dict(role="user",content="<｜deepseek_image｜>")])),
        ("/v1/responses", dict(input=[dict(role="user",content=[pic]*9)])),
        ("/v1/responses", dict(input=resp,previous_response_id="absent")),
        ("/v1/messages", dict(messages=[dict(role="user",content=[
            dict(type="image",source=dict(type="url",url=invalid[1]))])])),
    ])
    for path, body in cases:
        req = urllib.request.Request(url+path,json.dumps(dict(model=model,**body)).encode(),
                                     {"Content-Type":"application/json"})
        try:
            with http.open(req,timeout=30):
                raise AssertionError("Accepted invalid input at "+path)
        except urllib.error.HTTPError as exc:
            assert exc.code==400 and "error" in json.load(exc)
    print(len(cases),"invalid inputs rejected")


def images():
    c = o.chat.completions.create(**opts, messages=chat,max_tokens=30)
    verify(c.choices[0].message.content)
    stream = o.chat.completions.create(**opts,messages=chat,max_tokens=30,stream=True)
    verify("".join(e.choices[0].delta.content or "" for e in stream if e.choices))
    r = o.responses.create(model=model, temperature=0, reasoning={"effort":"none"},input=resp,max_output_tokens=30,store=False)
    verify(r.output_text)
    with o.responses.stream(model=model, temperature=0, reasoning={"effort":"none"},input=resp,max_output_tokens=30,store=False) as stream:
        verify("".join(e.delta for e in stream if e.type=="response.output_text.delta"))
        verify(stream.get_final_response().output_text)
    m = a.messages.create(**messages_opts,messages=anth,max_tokens=30)
    verify(m.content[0].text)
    with a.messages.stream(**messages_opts,messages=anth,max_tokens=30) as stream:
        verify("".join(stream.text_stream))
        verify(stream.get_final_message().content[0].text)
    count=a.messages.count_tokens(model=model,messages=anth,thinking={"type":"disabled"}).input_tokens
    print('inputs',count,c.usage.prompt_tokens,r.usage.input_tokens,m.usage.input_tokens)
    assert count==c.usage.prompt_tokens==r.usage.input_tokens==m.usage.input_tokens


def tools():
    first_chat=[dict(role="user",content=[chat[0]["content"][0],dict(type="text",text=cmd)])]
    chat_tools=[dict(type="function",function=dict(tool,parameters=schema))]
    with o.chat.completions.stream(**opts,messages=first_chat,tools=chat_tools,max_tokens=128) as stream:
        c=stream.get_final_completion()
    turn=c.choices[0].message
    tc,=turn.tool_calls
    assert c.choices[0].finish_reason=="tool_calls"
    assert tc.function.name==tool["name"] and json.loads(tc.function.arguments)=={"color":"blue"}
    # An inline screenshot in a tool result is a local extension to Chat Completions.
    result=dict(role="tool",tool_call_id=tc.id,content=[
        dict(type="text",text="Saved. Repeat just the color of the attached square."),chat[0]["content"][0]])
    reply=o.chat.completions.create(**opts,messages=first_chat+[turn.model_dump(exclude_none=True),result],
                                   max_tokens=48)
    verify(reply.choices[0].message.content)
    first=[dict(role="user",content=[pic,dict(type="input_text",text=cmd)])]
    functions=[dict(tool,type="function",parameters=schema)]
    with o.responses.stream(model=model, temperature=0, reasoning={"effort":"none"},input=first,tools=functions,max_output_tokens=128,store=False) as stream:
        stream.until_done()
        r=stream.get_final_response()
    tc,=[x for x in r.output if x.type=="function_call"]
    print(tc.name,tc.arguments)
    assert tc.name==tool["name"] and json.loads(tc.arguments)=={"color":"blue"}
    result=dict(type="function_call_output",call_id=tc.call_id,output=[
        dict(type="input_text",text="Saved. Repeat just the color of the attached square."),pic])
    reply=o.responses.create(model=model, temperature=0, reasoning={"effort":"none"},input=first+[tc.model_dump(exclude_none=True),result],
                             max_output_tokens=48,store=False)
    verify(reply.output_text)
    messages=[dict(role="user",content=[anth_pic,dict(type="text",text=cmd)])]
    with a.messages.stream(**messages_opts,messages=messages,tools=[dict(tool,input_schema=schema)],max_tokens=128) as stream:
        m=stream.get_final_message()
    tc,=[x for x in m.content if x.type=="tool_use"]
    print(tc.name,tc.input)
    assert m.stop_reason=="tool_use" and tc.name==tool["name"] and tc.input=={"color":"blue"}
    result=dict(type="tool_result",tool_use_id=tc.id,content=[
        dict(type="text",text="Saved. Repeat just the color of the attached square."),anth_pic])
    messages.extend([dict(role="assistant",content=m.content),dict(role="user",content=[result])])
    reply=a.messages.create(**messages_opts,messages=messages,max_tokens=48)
    verify(reply.content[0].text)


if __name__=="__main__":
    rejected_inputs()
    images()
    tools()
    print("Client checks passed")
