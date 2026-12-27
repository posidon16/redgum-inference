"""Stateless OpenAI Responses and Anthropic Messages mappings to the common chat path."""
import json
import secrets
import time

RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"
COUNT = MESSAGES + "/count_tokens"
CHAT = "/v1/chat/completions"


def text(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, list) or any(p["type"] not in ("text", "input_text", "output_text") for p in value):
        raise ValueError("Expected text content")
    return "\n".join(p["text"] for p in value)


def parts(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Expected content blocks")
    result = []
    for p in content:
        if p["type"] in ("text", "input_text", "output_text"):
            result.append(dict(type="text", text=p["text"]))
        elif p["type"] in ("image_url", "input_image") and not p.get("file_id"):
            result.append(dict(type="image_url", image_url=p["image_url"]))
        elif p["type"] == "image":
            result.append(p)
        else:
            raise ValueError("Unsupported content block")
    return result


def call(key, name, arguments):
    return dict(id=key, type="function", function=dict(name=name, arguments=arguments))


def qualified(namespace, name):
    return namespace + "__" + name if namespace else name


def response_turns(body):
    if body.get("previous_response_id") or body.get("conversation") or body.get("background"):
        raise ValueError("Send complete history for stateless inference")
    if body.get("instructions"):
        yield dict(role="system", content=text(body["instructions"]))
    items = body["input"]
    if isinstance(items, str):
        yield dict(role="user", content=items)
        return
    # One assistant turn may span a reasoning item, a text message and
    # several parallel calls. Reassemble it before rendering the template.
    pending = None
    for item in items:
        kind = item.get("type", "message")
        if kind == "reasoning":
            if pending:
                yield pending
            content = item.get("content") or []
            thought = "".join(p["text"] for p in content if p["type"] == "reasoning_text")
            pending = dict(role="assistant", content="", reasoning_content=thought) if thought else None
            continue
        if kind == "function_call":
            if pending is None:
                pending = dict(role="assistant", content="")
            pending.setdefault("tool_calls", []).append(
                call(item["call_id"], qualified(item.get("namespace"), item["name"]), item["arguments"]))
            continue
        if kind == "message" and item["role"] == "assistant":
            if pending and (pending["content"] or pending.get("tool_calls")):
                yield pending
                pending = None
            pending = pending or dict(role="assistant")
            pending["content"] = parts(item["content"])
            continue
        if pending:
            yield pending
            pending = None
        if kind == "function_call_output":
            yield dict(role="tool", tool_call_id=item["call_id"], content=parts(item["output"]))
        elif kind == "message":
            yield dict(role=item["role"], content=parts(item["content"]))
        else:
            raise ValueError("Unsupported input item")
    if pending:
        yield pending


def anthropic_turns(body):
    if body.get("system"):
        yield dict(role="system", content=text(body["system"]))
    for msg in body["messages"]:
        role, content = msg["role"], msg["content"]
        if role not in ("assistant", "user"):
            raise ValueError("Unexpected role")
        if isinstance(content, str):
            yield dict(role=role, content=content)
            continue
        blocks, calls, thoughts = [], [], []
        for p in content:
            if p["type"] == "tool_result" and role == "user":
                # Keep parallel results together before any follow-up text.
                # The model template has no is_error field on a tool turn.
                failed = p.get("is_error", False)
                if type(failed) is not bool:
                    raise ValueError("Invalid tool error flag")
                value = p.get("content")
                result = "" if value is None else parts(value)
                if failed:
                    if isinstance(result, str):
                        result = "Tool error\n" + result
                    else:
                        result.insert(0, dict(type="text", text="Tool error"))
                yield dict(role="tool", tool_call_id=p["tool_use_id"], content=result)
            elif p["type"] == "tool_use" and role == "assistant":
                calls.append(call(p["id"], p["name"], p["input"]))
            elif p["type"] in ("thinking", "redacted_thinking") and role == "assistant":
                if p["type"] == "thinking":
                    thoughts.append(p["thinking"])
            else:
                blocks.append(p)
        if blocks or calls or thoughts:
            turn = dict(role=role, content=parts(blocks))
            if thoughts:
                turn["reasoning_content"] = "".join(thoughts)
            if calls:
                turn["tool_calls"] = calls
            yield turn


def normalize(path, body):
    if path == CHAT:
        return body
    resp = path == RESPONSES
    out = {k: body[k] for k in ("model", "stream", "temperature", "top_p", "seed",
                                     "reasoning_effort", "chat_template_kwargs") if k in body}
    if resp:
        reasoning = body.get("reasoning")
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                raise ValueError("Invalid reasoning")
            if reasoning.get("effort") is not None:
                out["reasoning_effort"] = reasoning["effort"]
    else:
        config = body.get("output_config", {})
        if not isinstance(config, dict):
            raise ValueError("Invalid output config")
        if "effort" in config:
            out["reasoning_effort"] = config["effort"]
        if "thinking" in body:
            thinking = body["thinking"]
            if not isinstance(thinking, dict) or thinking.get("type") not in ("disabled", "enabled", "adaptive"):
                raise ValueError("Invalid thinking mode")
            if thinking["type"] == "disabled":
                out["reasoning_effort"] = "none"
            else:
                opts = out.get("chat_template_kwargs", {})
                if not isinstance(opts, dict):
                    raise ValueError("Invalid template options")
                out["chat_template_kwargs"] = dict(opts, enable_thinking=True)
    out["messages"] = list(response_turns(body) if resp else anthropic_turns(body))
    limit = body.get("max_output_tokens" if resp else "max_tokens")
    if limit is not None:
        out["max_tokens"] = limit
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        choice = choice.get("type")
    if choice not in (None, "auto", "none"):
        raise ValueError("Only auto and none tool choices supported")
    tools = []
    names = {}
    groups = []
    for t in body.get("tools") or []:
        if resp and t.get("type") == "namespace":
            groups.extend((t["name"], sub) for sub in t["tools"])
        else:
            groups.append((None, t))
    for scope, t in groups:
        if resp and t.get("type") != "function":
            raise ValueError("Unsupported tool type")
        name = qualified(scope, t["name"])
        if name in names:
            raise ValueError("Ambiguous function name")
        names[name] = (scope, t["name"])
        spec = dict(name=name, description=t.get("description") or "",
                    parameters=t.get("parameters" if resp else "input_schema") or {"type": "object"})
        tools.append(dict(type="function", function=spec))
    out.update(tools=tools, tool_choice=choice, _names=names)
    return out


def key(prefix):
    return prefix + "_" + secrets.token_hex(12)


class Output:
    """Emit complete objects or typed SSE events from one tool-aware generation."""
    def __init__(self, path, model, events, count, names):
        self.names = names
        self.events = events
        self.responses = path == RESPONSES
        self.parts = []
        self.thoughts = []
        self.reason_id = key('rs')
        self.sequence = 0
        self.items = []
        self.item_id = key("msg")
        if self.responses:
            self.body = dict(id=key("resp"), object="response", created_at=int(time.time()),
                             model=model, status="in_progress", output=self.items, error=None,
                             incomplete_details=None, usage=None, parallel_tool_calls=True, store=False)
            self.send("response.created", response=self.body)
            self.send("response.in_progress", response=self.body)
        else:
            self.body = dict(id=self.item_id, type="message", role="assistant", model=model,
                             content=self.items, stop_reason=None, stop_sequence=None,
                             usage=dict(input_tokens=count, output_tokens=0))
            self.send("message_start", message=self.body)

    def send(self, kind, **fields):
        if self.events is None:
            return
        data = dict(type=kind, **fields)
        if self.responses:
            data["sequence_number"] = self.sequence
            self.sequence += 1
        self.events.write(("event: "+kind+"\ndata: "+json.dumps(data, ensure_ascii=False)+"\n\n").encode())

    def message(self, status, content):
        return dict(id=self.item_id, type="message", status=status, role="assistant", content=content)

    def think(self, value):
        if self.parts or self.items:
            raise ValueError("Unexpected late reasoning")
        if not self.thoughts:
            if self.responses:
                item = dict(id=self.reason_id, type="reasoning", status="in_progress", summary=[], content=[])
                self.send("response.output_item.added", output_index=0, item=item)
            else:
                self.send("content_block_start", index=0,
                          content_block=dict(type="thinking", thinking="", signature=""))
        self.thoughts.append(value)
        if self.responses:
            self.send("response.reasoning_text.delta", output_index=0, item_id=self.reason_id,
                      content_index=0, delta=value)
        else:
            self.send("content_block_delta", index=0, delta=dict(type="thinking_delta", thinking=value))

    def close_reasoning(self, status):
        if not self.thoughts:
            return
        thought = "".join(self.thoughts)
        self.thoughts.clear()
        if self.responses:
            item = dict(id=self.reason_id, type="reasoning", status=status, summary=[],
                        content=[dict(type="reasoning_text", text=thought)])
            self.send("response.reasoning_text.done", output_index=0, item_id=self.reason_id,
                      content_index=0, text=thought)
            self.send("response.output_item.done", output_index=0, item=item)
        else:
            # Redgum is a local provider and cannot sign Anthropic blocks.
            item = dict(type="thinking", thinking=thought, signature="")
            self.send("content_block_stop", index=0)
        self.items.append(item)

    def write(self, value):
        if not self.parts:
            self.close_reasoning('completed')
            if self.responses:
                self.send("response.output_item.added", output_index=len(self.items), item=self.message("in_progress", []))
                self.send("response.content_part.added", item_id=self.item_id, output_index=len(self.items), content_index=0,
                          part=dict(type="output_text", text="", annotations=[]))
            else:
                self.send("content_block_start", index=len(self.items), content_block=dict(type="text", text=""))
        self.parts.append(value)
        if self.responses:
            self.send("response.output_text.delta", item_id=self.item_id, output_index=len(self.items),
                      content_index=0, delta=value, logprobs=[])
        else:
            self.send("content_block_delta", index=len(self.items), delta=dict(type="text_delta", text=value))

    def close_text(self, status):
        if not self.parts:
            return
        value = "".join(self.parts)
        if self.responses:
            part = dict(type="output_text", text=value, annotations=[], logprobs=[])
            item = self.message(status, [part])
            fields = dict(item_id=self.item_id, output_index=len(self.items), content_index=0)
            self.send("response.output_text.done", **fields, text=value, logprobs=[])
            self.send("response.content_part.done", **fields, part=part)
            self.send("response.output_item.done", output_index=len(self.items), item=item)
        else:
            item = dict(type="text", text=value)
            self.send("content_block_stop", index=len(self.items))
        self.items.append(item)

    def tool(self, tc):
        f = tc["function"]
        i = len(self.items)
        if self.responses:
            scope, name = self.names[f["name"]]
            item = dict(id=key("fc"), type="function_call", call_id=tc["id"],
                        name=name, arguments=f["arguments"], status="completed")
            if scope:
                item["namespace"] = scope
            self.send("response.output_item.added", output_index=i,
                      item=dict(item, arguments="", status="in_progress"))
            self.send("response.function_call_arguments.delta", output_index=i,
                      item_id=item["id"], delta=f["arguments"])
            self.send("response.function_call_arguments.done", output_index=i,
                      item_id=item["id"], arguments=f["arguments"], name=name)
            self.send("response.output_item.done", output_index=i, item=item)
        else:
            item = dict(type="tool_use", id=tc["id"], name=f["name"], input=json.loads(f["arguments"]))
            self.send("content_block_start", index=i, content_block=dict(item, input={}))
            self.send("content_block_delta", index=i,
                      delta=dict(type="input_json_delta", partial_json=f["arguments"]))
            self.send("content_block_stop", index=i)
        self.items.append(item)

    def finish(self, reason, usage, calls):
        state = "incomplete" if reason == "length" else "completed"
        self.close_reasoning(state)
        self.close_text(state)
        for tc in calls:
            self.tool(tc)
        total = usage["prompt_tokens"]
        cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
        consumed = dict(input_tokens=total, output_tokens=usage["completion_tokens"])
        if self.responses:
            consumed.update(input_tokens_details=dict(cached_tokens=cached),
                            output_tokens_details=usage.get("completion_tokens_details", dict(reasoning_tokens=0)),
                            total_tokens=usage["total_tokens"])
            self.body.update(status=state, usage=consumed)
            if reason == "length":
                self.body["incomplete_details"] = dict(reason="max_output_tokens")
            self.send("response."+state, response=self.body)
        else:
            stop = {"length":"max_tokens", "stop":"end_turn", "tool_calls":"tool_use"}[reason]
            self.body.update(stop_reason=stop, usage=consumed)
            self.send("message_delta", delta=dict(stop_reason=stop, stop_sequence=None),
                      usage=dict(output_tokens=usage["completion_tokens"]))
            self.send("message_stop")
        return self.body
