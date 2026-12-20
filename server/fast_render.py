"""Bounded caches for the pinned OpenCode template and literal user boundary."""
import hashlib,json,threading
from collections import OrderedDict

class Renderer:
    marker='<｜User｜>'
    def __init__(self,fmt,folder):
        self.fmt=fmt
        self.lock=threading.Lock()
        self.tools=OrderedDict()
        self.prefixes=OrderedDict()
        self.template=fmt.template
        text=(folder/'chat_template.jinja').read_bytes()
        self.split=hashlib.sha256((folder/'tokenizer.json').read_bytes()).hexdigest()=='c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b'
        if hashlib.sha256(text).hexdigest()=='fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910':
            # Keep the original macro body. Its only variable input is the ordered schema list.
            src=text.decode().replace('render_tools(m.tools)','cached_schemas(m.tools,render_tools)')
            env=fmt.template.environment.overlay()
            env.globals=dict(env.globals,cached_schemas=self.schemas)
            self.template=env.from_string(src)
    def reuse(self,store,key,make):
        if len(key)>262144:return make()
        with self.lock:
            if key in store:
                store.move_to_end(key)
                return store[key]
        value=make()
        if len(value)<=524288:
            with self.lock:
                store[key]=value
                if len(store)>4:store.popitem(last=False)
        return value
    def schemas(self,tools,render):
        key=json.dumps(tools,ensure_ascii=False,separators=(',',':'))
        return self.reuse(self.tools,key,lambda:render(tools))
    def ids(self,prompt):
        def encode(s):return self.fmt.tok.encode(s,add_special_tokens=False).ids
        # In this tokenizer the marker is an isolated added token. There
        # is no text normalization or automatic leading space on each part.
        pos=prompt.find(self.marker) if self.split else -1
        if not 1024<=pos<=262144:return encode(prompt)
        cut=pos+len(self.marker)
        key=prompt[:cut]
        head=self.reuse(self.prefixes,key,lambda:encode(key))
        return head+encode(prompt[cut:])

