"""GPU integration test using the OpenAI and Anthropic SDKs on a local adapter.

Run with the v0.4 defaults. Report only counts and test outcomes.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
import urllib.request

from anthropic import Anthropic
from openai import OpenAI

MODEL = "deepseek-v4.1-flash-1214"
URL = "http://127.0.0.1:" + str(int(os.getenv("REDGUM_TEST_PORT", "18082")))
OPENAI = OpenAI(base_url=URL+"/v1", api_key="local", max_retries=0, timeout=240)
ANTHROPIC = Anthropic(base_url=URL, api_key="local", max_retries=0, timeout=240)
PROMPT = "What is 17 + 25? Return only the number."
MESSAGES = [dict(role="user", content=PROMPT)]


def post(path, **kwargs):
    req = urllib.request.Request(URL+"/v1/"+path, json.dumps(dict(model=MODEL, **kwargs)).encode(),
                                 {"Content-Type": "application/json"})
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with http.open(req, timeout=240) as response:
        return json.load(response)


def check_default():
    opts = dict(messages=MESSAGES, max_tokens=512, seed=2142)
    implicit = post("chat/completions", **opts)
    explicit = post("chat/completions", temperature=1, top_p=1, reasoning_effort="medium", **opts)
    assert implicit["choices"] == explicit["choices"]
    result = implicit["choices"][0]
    assert result["finish_reason"] == "stop" and result["message"]["content"].strip() == "42"
    assert result["message"]["reasoning_content"]
    assert implicit["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0
    short = post("chat/completions", messages=MESSAGES, max_tokens=2, seed=2142)["choices"][0]
    assert short["finish_reason"] == "length" and not short["message"]["content"].strip()
    assert short["message"]["reasoning_content"]
    print("Implicit and explicit defaults, reasoning usage and length stop passed")


def chat():
    args = dict(model=MODEL, messages=MESSAGES, max_tokens=512, temperature=0, reasoning_effort="medium")
    whole = OPENAI.chat.completions.create(**args).choices[0].message
    pieces = [x.choices[0].delta for x in OPENAI.chat.completions.create(**args, stream=True) if x.choices]
    assert whole.content.strip() == "42" and whole.reasoning_content
    assert "".join(x.content or "" for x in pieces) == whole.content
    assert "".join(getattr(x, "reasoning_content", "") or "" for x in pieces) == whole.reasoning_content
    print("Chat Completions streamed and complete responses matched")


def responses():
    args = dict(model=MODEL, input=PROMPT, max_output_tokens=512, temperature=0,
                reasoning=dict(effort="medium"), store=False)
    whole = OPENAI.responses.create(**args)
    assert [i.type for i in whole.output] == ["reasoning", "message"]
    assert whole.usage.output_tokens_details.reasoning_tokens > 0
    with OPENAI.responses.stream(**args) as stream:
        thoughts = "".join(x.delta for x in stream if x.type == "response.reasoning_text.delta")
        result = stream.get_final_response()
    assert thoughts and thoughts == whole.output[0].content[0].text
    assert result.output_text == whole.output_text and result.output_text.strip() == "42"
    print("Responses streamed and complete responses matched")


def messages():
    args = dict(model=MODEL, messages=MESSAGES, max_tokens=512, extra_body={"temperature": 0}, thinking=dict(type="adaptive"))
    whole = ANTHROPIC.messages.create(**args)
    assert [i.type for i in whole.content] == ["thinking", "text"]
    count = ANTHROPIC.messages.count_tokens(model=MODEL, messages=MESSAGES, thinking=dict(type="adaptive"))
    assert count.input_tokens == whole.usage.input_tokens
    with ANTHROPIC.messages.stream(**args) as stream:
        text = "".join(stream.text_stream)
        result = stream.get_final_message()
    assert text == whole.content[1].text and text.strip() == "42"
    assert result.content[0].thinking and result.content[0].thinking == whole.content[0].thinking
    print("Messages streamed and complete responses and input counts matched")


def tool():
    from vision_clients import chat, cmd, schema, tool as spec
    user = dict(role="user", content=[chat[0]["content"][0], dict(type="text", text=cmd)])
    tools = [dict(type="function", function=dict(spec, parameters=schema))]
    answer = post("chat/completions", messages=[user], tools=tools,
                  temperature=0, max_tokens=1024, reasoning_effort="medium")["choices"][0]
    reply = answer["message"]
    assert answer["finish_reason"] == "tool_calls" and reply["reasoning_content"]
    call, = reply["tool_calls"]
    assert call["function"]["name"] == spec["name"]
    assert json.loads(call["function"]["arguments"]) == {"color":"blue"}
    result = dict(role="tool", tool_call_id=call["id"], content="Saved. Repeat just the color.")
    follow = post("chat/completions", messages=[user, reply, result], tools=tools,
                  temperature=0, max_tokens=1024, reasoning_effort="medium")
    assert follow["choices"][0]["message"]["content"].strip().lower().strip(".") == "blue"
    print("Screenshot, reasoning, tool call and follow-up passed")


def mixed(i):
    on = i % 2 == 0
    prompt = f"Sum {i + 11} and 20. Answer with the number alone."
    obj = post("chat/completions", messages=[dict(role="user", content=prompt)],
               max_tokens=512, temperature=0, reasoning_effort="medium" if on else "none")
    msg = obj["choices"][0]["message"]
    assert bool(msg.get("reasoning_content")) == on and msg["content"].strip() == str(i+31)


if __name__ == "__main__":
    check_default()
    chat()
    responses()
    messages()
    tool()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(mixed, range(4)))
    print("Independent mixed modes passed")
