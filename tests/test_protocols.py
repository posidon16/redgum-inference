"""Offline client protocol tests including fragmented text and structured tool calls."""
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"server"))
import protocols as api


class Sink:
    def __init__(self):
        self.events=[]

    def write(self,raw):
        head,line=raw.decode().rstrip().splitlines()
        body=json.loads(line.removeprefix("data: "))
        if head!="event: "+body["type"]:
            raise ValueError("Event and data mismatch")
        self.events.append(body)


class Clients(unittest.TestCase):
    def run_output(self,path,reason="tool_calls"):
        sink=Sink()
        names={"screen__get":("screen","get")}
        result=api.Output(path,"test",sink,210,names)
        result.write("hello ")
        result.write("world")
        calls=[api.call("call_T","screen__get",'{"id":1}')] if reason=="tool_calls" else []
        usage=dict(prompt_tokens=210,completion_tokens=10,total_tokens=220,prompt_tokens_details=dict(cached_tokens=112))
        return sink.events,result.finish(reason,usage,calls)

    def test_responses(self):
        events,r=self.run_output(api.RESPONSES)
        self.assertEqual([e["sequence_number"] for e in events],list(range(len(events))))
        self.assertEqual(events[-1]["type"],"response.completed")
        self.assertEqual(r,events[-1]["response"])
        self.assertEqual(r["output"][0]["content"][0]["text"],"hello world")
        self.assertEqual(r["output"][1]["namespace"],"screen")
        self.assertEqual(r["output"][1]["name"],"get")
        self.assertEqual(r["usage"]["input_tokens_details"]["cached_tokens"],112)
        self.assertEqual(events[0]["response"]["output"],[])
        self.assertEqual([e["output_index"] for e in events if e["type"]=="response.output_item.done"],[0,1])

    def test_messages(self):
        events,r=self.run_output(api.MESSAGES)
        self.assertEqual(events[0]["type"],"message_start")
        self.assertEqual(events[-1]["type"],"message_stop")
        self.assertEqual(r["stop_reason"],"tool_use")
        self.assertEqual(r["content"][1]["input"],{"id":1})
        self.assertEqual([e["index"] for e in events if e["type"]=="content_block_stop"],[0,1])
        self.assertEqual(r["usage"],dict(input_tokens=210,output_tokens=10))

    def test_limits(self):
        events,r=self.run_output(api.RESPONSES,"length")
        self.assertEqual(events[-1]["type"],"response.incomplete")
        self.assertEqual(r["incomplete_details"]["reason"],"max_output_tokens")
        _,r=self.run_output(api.MESSAGES,"length")
        self.assertEqual(r["stop_reason"],"max_tokens")

    def test_namespace_and_history(self):
        tool=dict(type="namespace",name="screen",tools=[dict(type="function",name="get",parameters={})])
        call=dict(type="function_call",namespace="screen",name="get",arguments="{}",call_id="k")
        reply=dict(type="function_call_output",call_id="k",output="attached")
        body=dict(model="test",input=[call,reply],tools=[tool])
        out=api.normalize(api.RESPONSES,body)
        self.assertEqual(out["messages"][0]["tool_calls"][0]["function"]["name"],"screen__get")
        self.assertEqual(out["messages"][1]["tool_call_id"],"k")
        for more in [dict(previous_response_id="r"),dict(tools=[dict(type="web_search")]),
                     dict(tools=[tool,dict(type="function",name="screen__get")])]:
            with self.assertRaises(ValueError):
                api.normalize(api.RESPONSES,dict(body,**more))


if __name__=="__main__":
    unittest.main()
