import json,time,urllib.request,urllib.error
def smoke(port,model):
    def read(path,data=None,status=200):
        target=f'http://127.0.0.1:{port}'+path
        req=urllib.request.Request(target,None if data is None else json.dumps(dict(model=model,**data)).encode(),{'Content-Type':'application/json'})
        try:resp=urllib.request.urlopen(req,timeout=240)
        except urllib.error.HTTPError as e:
            assert e.code==status,(e.code,e.read())
            return json.loads(e.read())
        with resp:
            assert resp.status==status
            if data and data.get('stream'):
                lines=[s.decode().strip()[6:] for s in resp if s.startswith(b'data: ')]
                assert lines[-1]=='[DONE]'
                return [json.loads(x) for x in lines[:-1]]
            return json.loads(resp.read())
    assert read('/health')['status']=='ok'
    assert read('/v1/models')['data'][0]['id']==model
    text='/v1/completions'
    chat='/v1/chat/completions'
    assert 'error' in read(text,dict(prompt='X',max_tokens=262144),400)
    assert 'error' in read(chat,dict(messages=[]),400)
    assert 'error' in read(text,dict(prompt=[129280]),400)
    params=dict(prompt='The capital of France is',max_tokens=4,temperature=0)
    p=read(text,params)
    assert p['choices'][0]['text']==' Paris. The E',p
    assert p['usage']==dict(prompt_tokens=5,completion_tokens=4,total_tokens=9)
    print('completion',p['choices'][0],flush=True)
    for prompt,expected in [('Reply with just OK','OK'),('What is 12 + 17? Give only the number.','29'),
                            ('What is the capital of Japan? Give just the city.','Tokyo')]:
        params=dict(messages=[dict(role='user',content=prompt)],max_tokens=32,temperature=0,chat_template_kwargs={'enable_thinking':False})
        p=read(chat,params)
        result=p['choices'][0]['message']['content']
        print('chat',prompt,repr(result),p['usage'],flush=True)
        assert result.strip()==expected and p['choices'][0]['message']['role']=='assistant'
        chunks=read(chat,dict(params,stream=True,stream_options={'include_usage':True}))
        assert chunks[-1]['usage']==p['usage']
        assert chunks[-2]['choices'][0]['finish_reason']==p['choices'][0]['finish_reason']
        assert ''.join(c['choices'][0]['delta'].get('content','') for c in chunks[:-1])==result
    s=dict(prompt='Describe a mountain.',temperature=0.6,top_p=0.85,seed=4,max_tokens=16)
    assert read(text,s)['choices']==read(text,s)['choices']
    needle="Remember that the secret word is apricot."
    filler=" Here is another line about trees and forests."
    prompt=needle+filler*135+" What is the secret word? Reply with only that word."
    data=dict(messages=[dict(role="user",content=prompt)],max_tokens=16,temperature=0,chat_template_kwargs={'enable_thinking':False})
    answer=read(chat,data)
    print("long chat",answer["usage"],repr(answer["choices"][0]["message"]["content"]),flush=True)
    assert answer["usage"]["prompt_tokens"]>1024
    assert answer["choices"][0]["message"]["content"].strip()=="apricot"
    print("HTTP PASS",flush=True)

