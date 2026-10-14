#!/usr/bin/env python3
"""Reject malformed compact layouts and verify standalone Qwen deployments."""
import argparse
import json
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--build-dir',type=Path,default=ROOT/'build')
args=parser.parse_args()
cli=args.build_dir/'compact-tokenize'


def invoke(directory,*flags):
    return subprocess.run([str(cli),'--model-dir',str(directory),*flags],capture_output=True)


for name in ['qwen3-0.6b','qwen3.5-0.8b']:
    source=ROOT/'models'/name
    raw=(source/'tokenizer.compact').read_bytes()
    h=struct.unpack_from('<64I',raw)
    corrupt=[]
    for length in [0,7,128,255,256,len(raw)-1]:
        corrupt.append(('truncated-'+str(length),raw[:length]))
    corrupt.append(('trailing-byte',raw+b'x'))
    def changed(label,offset,value,fix_crc=False):
        data=bytearray(raw)
        struct.pack_into('<I',data,offset,value)
        if fix_crc:struct.pack_into('<I',data,16,zlib.crc32(data[256:]))
        corrupt.append((label,data))
    for index,value in [(0,0),(2,2),(3,len(raw)-4),(4,0),(5,0),(6,1),(7,1),(8,1),(9,1),
                        (10,0xffffffff),(11,1),(12,0xffffffff),(13,0xffffffff),(14,0xffffffff),
                        (15,0xffffffff),(16,0xffffffff),(17,1),(24,255),(25,0xffffffff),(35,1)]:
        changed('header-'+str(index),index*4,value)
    changed('offset-order',h[24]+4,0,True)
    changed('merge-id',h[26],h[6],True)
    changed('merge-output',h[26]+8,0,True)
    changed('hash-rank',h[27],h[8]+1,True)
    changed('byte-id',h[28],h[6],True)
    changed('added-id',h[29],0,True)
    changed('special-flag',h[29]+4,2,True)
    changed('unicode-range',h[30],0x110000,True)
    changed('decomposition-offset',h[31]+4,h[14]+1,True)
    changed('decomposition-scalar',h[32],0xd800,True)
    changed('ccc',h[33]+4,256,True)
    changed('composition-scalar',h[34],0x110000,True)
    with tempfile.TemporaryDirectory(prefix='qwen-assets-') as tmp:
        directory=Path(tmp)
        assert invoke(directory,'--text','hello').returncode!=0
        path=directory/'tokenizer.compact'
        path.write_bytes(raw)
        out=invoke(directory,'--text','你好 e\u0301')
        assert out.returncode==0,out.stderr
        assert json.loads(out.stdout)['model']==name
        # This directory contains only the compact file, with no JSON/Python data.
        for label,data in corrupt:
            path.write_bytes(data)
            result=invoke(directory,'--text','hello')
            assert result.returncode==1 and not result.stdout,(name,label,result.returncode,result.stderr)
            assert b'AddressSanitizer' not in result.stderr and b'runtime error:' not in result.stderr,(label,result.stderr)
        path.write_bytes(raw)
        for flags in [('--decode','-1'),('--decode',str(h[7])),('--text','a'*257),('--decode','1,,2'),('--keep-special-tokens',)]:
            assert invoke(directory,*flags).returncode==1
    print(f'PASS {name}: standalone compact-only directory; {len(corrupt)+1} missing/corrupt models; CLI errors',flush=True)
links=subprocess.check_output(['ldd',str(cli)],text=True)
for dependency in ['sentencepiece','protobuf','icu','pcre','onig','python']:
    assert dependency not in links.lower(),links
print('PASS: no SentencePiece/Protobuf/ICU/PCRE/Oniguruma/Python runtime linkage')
