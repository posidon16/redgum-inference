"""Small local coding checks. Compare text and syntax without executing generated code."""
import ast
import json
from pathlib import Path
import re
import urllib.request

http=urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ask(question,max_tokens=256):
    body=dict(model='deepseek-v4.1-flash-1214',messages=[dict(role='user',content=question)],
              temperature=0,max_tokens=max_tokens,chat_template_kwargs={'enable_thinking':False})
    request=urllib.request.Request('http://127.0.0.1:18081/v1/chat/completions',
                 json.dumps(body).encode(),{'Content-Type':'application/json'})
    with http.open(request,timeout=300) as reply:
        response=json.load(reply)
    item=response['choices'][0]
    return item['message']['content'].strip(),item['finish_reason']


def code(answer):
    return re.sub(r'^```(?:python|py)?\s*|\s*```$', '', answer).strip()


def syntax(answer):
    return ast.dump(ast.parse(code(answer)),include_attributes=False)


def main():
    # Include the complete file. The historical 9,024-token speed fixture
    # omits the line containing the answer when trimming the middle.
    src=(Path(__file__).resolve().parents[1]/'src/prompt.hpp').read_text()
    if 'ds::prompt_last(' not in src:
        raise ValueError('Update code retrieval fixture')
    questions=[
        ('retrieval','Review this C++ file.\n'+src+
         '\nWhich ds namespace function reads the last prompt position just before c.output()? '
         'Answer only with the unqualified function name.', 'prompt_last',code),
        ('indexing','For a zero-based 32 by 32 block scale matrix stored in row-major order, '
         'compute the flat index of the scale for coefficient (row 97, column 70) '
         'in a matrix with 5120 columns. Reply only with the decimal integer.', '482',code),
        ('off_by_one','Correct this Python function so the last item is included. Keep the loop and '
         'all names and only remove the off-by-one error. Return the full function and no explanation.\n'
         'def emit(rows):\n    for i in range(len(rows) - 1):\n        yield rows[i]',
         'def emit(rows):\n    for i in range(len(rows)):\n        yield rows[i]',syntax),
        ('slice','What is the exact output from this Python snippet? Answer with only the output.\n'
         'items = [2, 8, 4, 9, 3, 7]\nprint(sum(items[-2::-2]))', '9',code),
        ('patch','In this function change only the default expression to avoid a shared mutable default. '
         'Keep the existing None guard. Reply with the whole Python function only.\n'
         'def save(x, items=[]):\n    if items is None:\n        items = []\n    items.append(x)\n    return items',
         'def save(x, items=None):\n    if items is None:\n        items = []\n    items.append(x)\n    return items',syntax),
    ]
    failed=[]
    for name,question,target,compare in questions:
        answer,finish=ask(question)
        try:
            ok=finish=='stop' and compare(answer)==compare(target)
        except SyntaxError:
            ok=False
        if not ok:
            failed.append(name)
        print(name,'PASS' if ok else 'REVIEW',finish,repr(answer),flush=True)
    if failed:
        raise SystemExit('Review '+', '.join(failed))


if __name__=='__main__':
    main()
