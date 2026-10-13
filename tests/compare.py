#!/usr/bin/env python3
"""Differential test against Hugging Face tokenizers, plus input boundaries."""
import json
import random
import subprocess
import sys
from pathlib import Path
from tokenizers import Tokenizer

root = Path(__file__).resolve().parents[1]
reference = Tokenizer.from_file(str(root / 'models/tokenizer.json'))
rng = random.Random(270)
cases = ['', 'Hello, world!', '你好，世界！', ' hello  world\n', '\t\r\n', '\x00',
         'a\x00b', '<bos><eos><unk><pad>', '<start_of_turn>user\n你好<end_of_turn>\n',
         'a▁b', 'é e\u0301 𝕳 👨‍👩‍👧‍👦', 'a'*256, '你'*85+'a', ' '*256,
         '\n'*256, '🙂'*64, '<image_soft_token>', '中文 English 123.45!']
added = json.loads((root / 'models/tokenizer.json').read_text())['added_tokens']
# All added tokens, embedded between ordinary text to verify segment boundaries.
cases += ['x'+t['content']+' y' for t in added if len(('x'+t['content']+' y').encode())<=256]
alphabet = list('abcXYZ 0123.,<>\n\t你好世界é▁') + ['🙂','𝕳','\x00','\u0301']
for _ in range(600):
    text = ''.join(rng.choices(alphabet,k=rng.randrange(0,85)))
    if len(text.encode())<=256:
        cases.append(text)
requests = [(s.encode(),bos) for s in cases for bos in (True,False)]
invalid = [b'a'*257, '你'.encode()*86, b'\xff', b'\xc0\x80', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\xe4\xbd']
requests += [(s,True) for s in invalid]
wire = ''.join(('1' if bos else '0')+s.hex()+'\n' for s,bos in requests)
exe = Path(sys.argv[1]) if len(sys.argv)>1 else root/'build/tokenizer-test-driver'
result = subprocess.run([str(exe), str(root/'models')],input=wire,text=True,capture_output=True,check=True)
lines = result.stdout.splitlines()
assert len(lines)==len(requests)
for i,((data,bos),line) in enumerate(zip(requests,lines)):
    if i>=len(requests)-len(invalid):
        assert line=='ERROR',(data,line)
    else:
        expected = reference.encode(data.decode(),add_special_tokens=bos).ids
        assert line.startswith('OK'),(data,line)
        actual = list(map(int,line.split()[1:]))
        assert actual==expected,(data,bos,actual,expected)
print(f'PASS: {len(requests)-len(invalid)} Hugging Face comparisons; {len(invalid)} invalid inputs rejected')
# Verify the production executable emits valid JSON and preserves stdin bytes.
cli = exe.parent/('gemma-tokenize-reference' if exe.name=='tokenizer-reference-driver' else 'gemma-tokenize')
for data in [b'',b'Hello, world!','你好，世界！'.encode(),b'a'*256,b'a\x00b\n']:
    out=subprocess.run([str(cli)],input=data,capture_output=True,check=True)
    obj=json.loads(out.stdout)
    assert obj['ids']==reference.encode(data.decode()).ids
    assert obj['input_bytes']==len(data)
    assert len(obj['tokens'])==obj['token_count']==len(obj['ids'])
    assert all(v>0 for v in obj['memory_kib'].values())
for data in invalid:
    out=subprocess.run([str(cli)],input=data,capture_output=True)
    assert out.returncode!=0 and not out.stdout
print('PASS: CLI JSON, stdin/NUL/newline handling, memory fields and failure exit codes')
