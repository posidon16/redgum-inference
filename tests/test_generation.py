"""Generation options, model-specific rendering, streamed blocks and replay."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import adapter
import generation
import protocols as api


class Options(unittest.TestCase):
    def request(self, **kw):
        return dict(model=adapter.serve.NAME, messages=[dict(role="user", content="Compute 7+12.")], **kw)

    def test_defaults_and_overrides(self):
        with patch.object(generation, "DEFAULT_EFFORT", "medium"), patch.object(generation, "DEFAULT_TEMPERATURE", 1.0):
            body = self.request()
            data, _ = adapter.prepare(body)
            args, thinking = adapter.FMT.parse(body, True)
            self.assertTrue(thinking and data["redgum_reasoning"])
            self.assertEqual(args[0], data["prompt"])
            self.assertEqual((data["temperature"], args[2], args[3]), (1.0, 1.0, 1.0))
            self.assertEqual(adapter.prepare(self.request(temperature=0))[0]["temperature"], 0)
            self.assertEqual(data["prompt"], adapter.prepare(self.request(reasoning_effort="medium"))[0]["prompt"])
        with patch.object(generation, "DEFAULT_EFFORT", "none"), patch.object(generation, "DEFAULT_TEMPERATURE", .2):
            data, _ = adapter.prepare(self.request())
            self.assertFalse(data["redgum_reasoning"])
            self.assertEqual(data["temperature"], .2)
            self.assertTrue(adapter.prepare(self.request(reasoning_effort="high"))[0]["redgum_reasoning"])

    def test_output_budget(self):
        fmt = adapter.FMT
        for effort in ("medium", "none"):
            body = self.request(reasoning_effort=effort)
            self.assertEqual(fmt.parse(body, True)[0][1], 8192)
            self.assertEqual(adapter.prepare(body)[0]["max_tokens"], 8192)
            with patch.object(adapter.serve, "MAX_CTX", len(fmt.parse(body, True)[0][0])+10):
                self.assertEqual(fmt.parse(body, True)[0][1], 10)
                self.assertEqual(adapter.prepare(body)[0]["max_tokens"], 10)
                with self.assertRaises(ValueError):
                    fmt.parse(dict(body, max_tokens=11), True)
                self.assertEqual(fmt.parse(dict(body, max_completion_tokens=5), True)[0][1], 5)
        self.assertEqual(fmt.parse(dict(prompt=[10]), False)[0][1], 128)

    def test_effort_and_aliases(self):
        for value, budget in (("minimal", 50), ("low", 50), ("medium", 75), ("high", 75),
                              ("xhigh", 75), ("max", 100), (1, 1), (100, 100)):
            data, _ = adapter.prepare(self.request(reasoning_effort=value))
            text = adapter.FMT.tok.decode(data["prompt"], skip_special_tokens=False)
            self.assertIn(f"Reasoning Effort: {budget} ", text)
            self.assertTrue(text.endswith("<think>"))
        ref = adapter.prepare(self.request(reasoning_effort="none"))[0]["prompt"]
        for opts in (dict(thinking=False), dict(enable_thinking=False), dict(thinking_mode="chat")):
            data, _ = adapter.prepare(self.request(chat_template_kwargs=opts, reasoning_effort="max"))
            self.assertFalse(data["redgum_reasoning"])
            self.assertEqual(data["prompt"], ref)

    def test_reject_invalid(self):
        for bad in (True, 0, 101, "typo", 2.5, []):
            with self.assertRaises(ValueError):
                adapter.prepare(self.request(reasoning_effort=bad))
        for bad in (False, 2.1, -1, "1", float("nan")):
            with self.assertRaises(ValueError):
                adapter.prepare(self.request(temperature=bad))
        with self.assertRaises(ValueError):
            adapter.prepare(self.request(chat_template_kwargs={"enable_thinking": "false"}))

    def test_clients(self):
        for path, kwargs in [(api.RESPONSES, dict(input="hi", reasoning=dict(effort="none"))),
                             (api.MESSAGES, dict(thinking=dict(type="disabled"))),
                             (api.COUNT, dict(thinking=dict(type="disabled")))]:
            body = api.normalize(path, self.request(seed=89, temperature=.7, **kwargs))
            data, _ = adapter.prepare(body)
            self.assertFalse(data["redgum_reasoning"])
            self.assertEqual((data["temperature"], data["seed"]), (.7, 89))
        body = api.normalize(api.MESSAGES, self.request(thinking=dict(type="adaptive"), output_config=dict(effort="max")))
        self.assertEqual(body["reasoning_effort"], "max")


class Blocks(unittest.TestCase):
    def emit(self, path, include_reply=True):
        events = []
        class Sink:
            def write(self, data):
                events.append(json.loads(data.decode().splitlines()[1].removeprefix("data: ")))
        wire = api.Output(path, "model", Sink(), 8, {"f": (None, "f")})
        wire.think("a")
        wire.think("b")
        if include_reply:
            wire.write("answer")
        usage = dict(prompt_tokens=8, completion_tokens=7, total_tokens=15,
                     completion_tokens_details=dict(reasoning_tokens=2))
        result = wire.finish("tool_calls" if include_reply else "length", usage,
                             [api.call("test", "f", "{}")] if include_reply else [])
        return result, events

    def test_response(self):
        result, events = self.emit(api.RESPONSES)
        self.assertEqual(result["usage"]["output_tokens_details"]["reasoning_tokens"], 2)
        self.assertEqual([e["output_index"] for e in events if e["type"] == "response.output_item.done"], [0,1,2])
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual([i["type"] for i in result["output"]], ["reasoning","message","function_call"])
        turns = list(api.response_turns(dict(input=result["output"])))
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["reasoning_content"], "ab")
        self.assertEqual(turns[0]["tool_calls"][0]["function"]["name"], "f")

    def test_messages(self):
        result, events = self.emit(api.MESSAGES)
        self.assertEqual([e["index"] for e in events if e["type"] == "content_block_stop"], [0,1,2])
        self.assertEqual([i["type"] for i in result["content"]], ["thinking", "text", "tool_use"])
        turn, = api.anthropic_turns(dict(messages=[result]))
        self.assertEqual(turn["reasoning_content"], "ab")
        self.assertEqual(turn["content"], [dict(type="text", text="answer")])

    def test_truncated_reasoning(self):
        result, events = self.emit(api.RESPONSES, False)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual([x["type"] for x in result["output"]], ["reasoning"])
        self.assertEqual(events[-1]["type"], "response.incomplete")
        result, _ = self.emit(api.MESSAGES, False)
        self.assertEqual(result["stop_reason"], "max_tokens")
        self.assertEqual([x["type"] for x in result["content"]], ["thinking"])


class TokenBoundary(unittest.TestCase):
    def replay(self, text, reason="stop"):
        from io import BytesIO
        from types import SimpleNamespace
        from unittest.mock import Mock

        ids = adapter.FMT.tok.encode(text, add_special_tokens=False).ids

        def generate(request, emit, **kwargs):
            for token in ids:
                emit(token)
            return len(ids), reason, dict(cache_n=0)

        data = json.dumps(dict(prompt=[1], stream=True, stream_options=dict(include_usage=True),
                               redgum_reasoning=True)).encode()
        worker = SimpleNamespace(generate=generate, vision=False)
        handler = SimpleNamespace(server=SimpleNamespace(worker=worker, fmt=adapter.FMT),
                                  path="/v1/completions", rfile=BytesIO(data), wfile=BytesIO(),
                                  headers={"Content-Length": str(len(data))}, respond=Mock(),
                                  send_response=Mock(), send_header=Mock(), end_headers=Mock())
        adapter.serve.Handler.do_POST(handler)
        handler.respond.assert_not_called()
        sink = SimpleNamespace(path=api.CHAT, measure=False, reply=Mock())
        handler.wfile.seek(0)
        adapter.Chat.forward(sink, {}, {"f"}, handler.wfile, None)
        return sink.reply.call_args.args[1]

    def test_delimiter_and_tools(self):
        fake_call = adapter.START + '<｜DSML｜ invoke name="f"></｜DSML｜ invoke>' + adapter.END
        result = self.replay("A😀"+fake_call+"</think>answer")
        choice, = result["choices"]
        self.assertEqual(choice["message"], dict(role="assistant", reasoning_content="A😀"+fake_call, content="answer"))
        self.assertGreater(result["usage"]["completion_tokens_details"]["reasoning_tokens"], 0)
        choice, = self.replay("A</think>"+fake_call)["choices"]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "f")

    def test_no_end_delimiter(self):
        choice, = self.replay("A😀", "length")["choices"]
        self.assertEqual(choice["message"]["reasoning_content"], "A😀")
        self.assertEqual(choice["message"]["content"], "")
        self.assertEqual(choice["finish_reason"], "length")
