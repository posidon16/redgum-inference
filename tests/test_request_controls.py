"""Exercise the client translators and the private worker without a model."""
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"server"))
import adapter
import protocols as api
import serve
import vision_input as vi


def request(**options):
    return dict(model=serve.NAME, messages=[dict(role="user", content="Hello")], **options)


class RequestControls(unittest.TestCase):
    def test_listener_waits_for_ready_worker(self):
        events = []
        class Server:
            def __init__(self, *args, bind_and_activate=True):
                self.server_port = 18081
                if bind_and_activate:
                    self.server_bind()
                    self.server_activate()

            def server_bind(self):
                events.append("bind")

            def server_activate(self):
                events.append("listen")

            def serve_forever(self):
                events.append("serve")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                events.append("closed")

        def worker(*args):
            events.append("load")
            return SimpleNamespace(close=lambda: events.append("stop"))

        args = SimpleNamespace(port=18081, folder=None, model=None, workers=28, slots=2384, check=False)
        with patch.object(serve, "ThreadingHTTPServer", Server), patch.object(serve, "Formatter"), \
                patch.object(serve, "Worker", worker), patch("builtins.print"):
            serve.serve(args)
        self.assertEqual(events, ["bind", "load", "listen", "serve", "stop", "closed"])

    def test_optional_nulls(self):
        for path in (api.CHAT, api.RESPONSES, api.MESSAGES):
            kw = dict(temperature=None, top_p=None, seed=None)
            if path == api.CHAT:
                kw.update(n=None, stream_options=None, max_tokens=None, max_completion_tokens=None)
            elif path == api.RESPONSES:
                kw.update(input="Hello", max_output_tokens=None)
            else:
                kw.update(max_tokens=None)
            with self.subTest(path=path):
                data, _ = adapter.prepare(api.normalize(path, request(**kw)))
                args, _ = adapter.FMT.parse(data, False)
                self.assertEqual(args[1:4], (8192, adapter.generation.DEFAULT_TEMPERATURE, 1.0))
                self.assertIsInstance(args[4], int)
        raw = dict(prompt=[13], seed=0, temperature=0, n=None, top_p=None,
                   max_completion_tokens=None, max_tokens=12, stream_options=None)
        self.assertEqual(adapter.FMT.parse(raw, False)[0][1:], (12, 0, 1.0, 0))
        self.assertEqual(adapter.FMT.parse(dict(raw, max_tokens=None), False)[0][1], 128)
        self.assertEqual(adapter.FMT.parse(request(max_tokens=None, max_completion_tokens=64), True)[0][1], 64)

    def test_malformed_controls(self):
        for opts in (dict(n=True), dict(n=1.0), dict(n=2), dict(seed=False), dict(top_p=0),
                     dict(max_tokens=0), dict(stream_options=[]), dict(stream_options=dict(include_usage="yes")),
                     dict(max_tokens=8, max_completion_tokens=9)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                data, _ = adapter.prepare(request(**opts))
                adapter.FMT.parse(data, False)

    def test_unbound_marker(self):
        for count in (0, 255, 350):
            for vision in (True, False):
                raw = json.dumps(dict(prompt=[19]*count+[vi.IMAGE])).encode()
                worker = SimpleNamespace(vision=vision, generate=Mock(side_effect=AssertionError("unbound image")))
                handler = SimpleNamespace(server=SimpleNamespace(fmt=adapter.FMT, worker=worker),
                    path="/v1/completions", headers={"Content-Length": str(len(raw))},
                    rfile=BytesIO(raw), respond=Mock())
                with self.subTest(count=count, vision=vision):
                    serve.Handler.do_POST(handler)
                    self.assertEqual(handler.respond.call_args.args[1], 400)
                    worker.generate.assert_not_called()

    def test_worker_start_error_closes_reader(self):
        reader = BytesIO()
        with patch.dict(serve.os.environ, REDGUM_VISION=""), \
             patch.object(serve.os, "pipe", return_value=(18, 19)), \
             patch.object(serve.os, "close") as close, \
             patch.object(serve.os, "fdopen", return_value=reader), \
             patch.object(serve.subprocess, "Popen", side_effect=OSError("startup")):
            with self.assertRaises(OSError):
                serve.Worker("unused", 1, 1)
            self.assertTrue(reader.closed)
            close.assert_called_once_with(19)


class Tools(unittest.TestCase):
    def test_parallel_results_and_error(self):
        def result(key, **options):
            return dict(type="tool_result", tool_use_id=key, **options)
        def turns(*blocks):
            return list(api.anthropic_turns(dict(messages=[dict(role="user", content=list(blocks))])))
        a = result("one", content="not found", is_error=True)
        b = result("two", content=None)
        t = dict(type="text", text="try again")
        rows = turns(a, t, b)
        self.assertEqual([r["role"] for r in rows], ["tool", "tool", "user"])
        self.assertIn("error", rows[0]["content"].lower())
        self.assertIn("not found", rows[0]["content"])
        self.assertEqual(rows[1]["content"], "")
        self.assertEqual(rows[2]["content"], [t])
        self.assertEqual(turns(dict(a, is_error=False))[0]["content"], "not found")
        self.assertEqual(turns(dict(a, content=[t]))[0]["content"][-1], t)
        with self.assertRaises(ValueError):
            turns(dict(a, is_error="false"))

    def test_invalid_json_values_stay_text(self):
        for value in ("NaN", "1e999", "-Infinity", '{"x":[Infinity]}', r'"\ud800"'):
            param = '<｜DSML｜ parameter name="n" string="false">'+value+'</｜DSML｜ parameter>'
            call = adapter.START+'<｜DSML｜ invoke name="f">'+param+'</｜DSML｜ invoke>'+adapter.END
            with self.subTest(value=value):
                self.assertEqual(adapter.parse_block(call, {"f"}), [])

    def test_valid_json_values_keep_their_types(self):
        arg = {"symbol": "NaN", "letters": "ñ🐈", "values": [1e300, False, None]}
        param = '<｜DSML｜ parameter name="x" string="false">'+json.dumps(arg)+'</｜DSML｜ parameter>'
        call = adapter.START+'<｜DSML｜ invoke name="f">'+param+'</｜DSML｜ invoke>'+adapter.END
        with patch.object(adapter.json, "loads", side_effect=RecursionError):
            self.assertEqual(adapter.parse_block(call, {"f"}), [])
        parsed, = adapter.parse_block(call, {"f"})
        self.assertEqual(json.loads(parsed["function"]["arguments"]), {"x": arg})

    def test_calls_split_at_every_character(self):
        class Events(BytesIO):
            def write(self, data, final=False):
                return super().write(data)
        call = adapter.START+'<｜DSML｜ invoke name="f"></｜DSML｜ invoke>'+adapter.END
        sink = SimpleNamespace(path=api.CHAT, measure=False)
        for suffix, stop, valid in (("", "stop", True), ("", "length", False),
                                    (" extra", "stop", False), (call, "stop", False)):
            events = Events()
            text = "before "+call+suffix
            rows = [dict(choices=[dict(text=c, finish_reason=None)]) for c in text]
            rows.append(dict(choices=[dict(text="", finish_reason=stop)], usage={"completion_tokens": len(text)}))
            lines = [b"data: "+json.dumps(v).encode() for v in rows]+[b"data: [DONE]"]
            adapter.Chat.forward(sink, {}, {"f"}, lines, events)
            chunks = [json.loads(s[6:])["choices"][0] for s in events.getvalue().splitlines()
                      if s.startswith(b"data: {")]
            content = "".join(c["delta"].get("content", "") for c in chunks)
            calls = [v for c in chunks for v in c["delta"].get("tool_calls", [])]
            self.assertEqual(content, "before " if valid else text)
            self.assertEqual(len(calls), int(valid))
            self.assertEqual(chunks[-1]["finish_reason"], "tool_calls" if valid else stop)

    def test_worker_error_is_terminal(self):
        error = {"error": {"message": "worker error"}}
        lines = [b'data: {"choices":[{"text":"part","finish_reason":null}]}',
                 b"data: "+json.dumps(error).encode(), b"data: [DONE]"]
        for path in (api.CHAT, api.RESPONSES, api.MESSAGES):
            with self.subTest(path=path):
                sink = SimpleNamespace(path=path, input_count=12, measure=False, reply=Mock())
                events = BytesIO()
                adapter.Chat.forward(sink, {"_names": {}}, set(), lines, events)
                data = events.getvalue()
                self.assertNotIn(b"[DONE]", data)
                self.assertNotIn(b"response.completed", data)
                self.assertNotIn(b"message_stop", data)
                self.assertEqual(data.count(b"worker error"), 1)
                if path != api.CHAT:
                    self.assertIn(b"event: error", data)
                adapter.Chat.forward(sink, {"_names": {}}, set(), lines, None)
                sink.reply.assert_called_once_with(503, error)

    def test_invalid_calls_stay_text(self):
        xml = '<｜DSML｜ invoke name="f"><｜DSML｜ parameter name="n" string="true">7</｜DSML｜ parameter></｜DSML｜ invoke>'
        call = adapter.START + xml + adapter.END
        self.assertEqual(len(adapter.parse_block(call, {"f"})), 1)
        for bad in (call+" trailing", call+call, call[:-1], call.replace(">7<", ">7</｜DSML｜ parameter><")):
            self.assertFalse(adapter.parse_block(bad, {"f"}))


if __name__ == "__main__":
    unittest.main()
