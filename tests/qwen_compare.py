#!/usr/bin/env python3
"""Differential Qwen tests: full vocabulary, Unicode, BPE, decode and CLI boundaries."""
import argparse
import json
import random
import subprocess
import struct
import sys
import threading
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from qwen_compact import MODELS, byte_alphabet


def exchange(executable, directory, generate, expected):
    proc = subprocess.Popen([str(executable), str(directory)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    errors = []
    def write():
        try:
            for case in generate():
                proc.stdin.write(case[0]+'\n')
            proc.stdin.close()
        except (BrokenPipeError, ValueError) as error:
            errors.append(error)
    thread = threading.Thread(target=write, daemon=True)
    thread.start()
    count = 0
    try:
        for case in generate():
            actual = proc.stdout.readline().rstrip('\n')
            want = expected(case)
            assert actual == want, (directory.name, case, actual, want)
            count += 1
        thread.join(timeout=30)
        assert not thread.is_alive() and not errors, errors
        assert proc.stdout.read() == ''
        assert proc.wait() == 0, proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        thread.join(timeout=5)
    return count


def run(name, args):
    directory = ROOT / 'models' / name
    ref = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    data = json.loads((directory / 'tokenizer.json').read_text())
    alphabet = byte_alphabet()
    inverse = {c: b for b, c in alphabet.items()}
    base = data['model']['vocab']
    vocab = {**base, **{t['content']: t['id'] for t in data['added_tokens']}}
    by_id = {i: t for t, i in vocab.items()}
    byte_ids = [base[alphabet[b]] for b in range(256)]
    specials = [t['id'] for t in data['added_tokens'] if t['special']]
    added = [t['content'] for t in data['added_tokens']]
    basic = ['', 'Hello, world!', '你好，世界！', '\0a\0\n', 'a'*256, ' '*256, '\r\n'*128,
             '你'*85+'a', '🙂'*64, "I'm I'LL 'ſ 'S 'RE", 'a▁b', 'e\u0301', 'a\u0315\u0300',
             '\u1100\u1161\u11a8', '각', '\u0344', '\u212b', '\u0f73', ' \n \r\n  hi',
             ' hi  \t  .x', 'a\u0300\u0301b', '\u0301\u0302', 'x\u200dy', '١٢٣४५६中文',
             '\u0085\u00a0\u2028\u2029\u3000', '👍🏽👩\u200d🚀', 'a\u0301<think>\u0300b']
    basic += ['x'+t+'é\u0301' for t in added]
    def encodes():
        for text in basic:
            for bos in (True, False):
                yield str(int(bos))+text.encode().hex(), text, bos
        # Exercise both sides of each Unicode regex property boundary in context.
        # Single-character inputs alone do not establish pre-tokenization parity.
        compact = (directory/'tokenizer.compact').read_bytes()
        header = struct.unpack_from('<64I',compact)
        boundary = set()
        for lo, hi, _ in struct.iter_unpack('<III',compact[header[30]:header[30]+header[12]*12]):
            boundary.update((lo-1,lo,hi,hi+1))
        contexts = [('a','b'),('1','2'),(' ','x'),('!','?'),('\u0301','a'),('\n','\r'),('  ',' x')]
        for cp in sorted(boundary):
            if cp<0 or cp>0x10ffff or 0xd800<=cp<=0xdfff:
                continue
            for before, after in contexts:
                text=before+chr(cp)+after
                yield '1'+text.encode().hex(),text,True
        # All assigned/unassigned Unicode scalar values include characters newer
        # than NFC's Unicode version and the regex backend's category version.
        rng = random.Random(35270)
        cps = range(0x110000) if not args.quick else [rng.randrange(0x110000) for _ in range(4000)]
        for cp in cps:
            if 0xd800 <= cp <= 0xdfff:
                continue
            text = chr(cp)
            yield '1'+text.encode().hex(), text, True
        if not args.quick:
            for token in base:
                try:
                    text = bytes(inverse[c] for c in token).decode()
                except UnicodeDecodeError:
                    continue
                if len(text.encode()) <= 256:
                    yield '1'+text.encode().hex(), text, True
        # Canonical decompositions, reordered marks and composition exclusions.
        for line in (ROOT / 'models/unicode/UnicodeData-9.0.0.txt').read_text().splitlines():
            f = line.split(';')
            if f[5] and not f[5].startswith('<'):
                text = ''.join(chr(int(cp,16)) for cp in f[5].split())
                yield '1'+text.encode().hex(), text, True
                text = 'a'+text+'\u0315\u0300'
                yield '1'+text.encode().hex(), text, True
        alphabet_text = list("aAZz 0123.'!?\t\r\n你好世界é▁") + ['\0','\u0300','\u0301','\u0315','\u0345',
            '\u200d','\u00a0','\u0085','\u2028','\u1100','\u1161','🙂','𝕳','𞤀','𑼀','\U0001e4d0']
        for _ in range(1500 if args.quick else 20000):
            if rng.randrange(3) == 0:
                chars = [chr(rng.randrange(0x110000)) for _ in range(rng.randrange(1,60))]
                text = ''.join(c for c in chars if not 0xd800 <= ord(c) <= 0xdfff)
            else:
                text = ''.join(rng.choices(alphabet_text,k=rng.randrange(0,70)))
            if rng.randrange(4) == 0:
                text = rng.choice(added)+text
            if len(text.encode()) <= 256:
                bos = bool(rng.randrange(2))
                yield str(int(bos))+text.encode().hex(), text, bos
        for raw in [b'a'*257,b'\xff',b'\xc0\x80',b'\xed\xa0\x80',b'\xf4\x90\x80\x80',b'\xe4\xbd']:
            yield '1'+raw.hex(), None, True
    def expect_encode(case):
        _, text, bos = case
        if text is None:
            return 'ERROR'
        ids = ref.encode(text,add_special_tokens=bos).ids
        return 'OK'+''.join(' '+str(i) for i in ids)
    enc_count = exchange(args.build_dir/'tokenizer-test-driver',directory,encodes,expect_encode)
    print(f'PASS {name}: {enc_count} encode requests (including invalid inputs)',flush=True)

    def pieces():
        ids = range(len(vocab)) if not args.quick else list(range(256))+list(range(len(base),len(vocab)))
        for i in ids:
            yield 'P'+str(i), i
    piece_count = exchange(args.build_dir/'tokenizer-test-driver',directory,pieces,
                           lambda case: 'PIECE '+by_id[case[1]].encode().hex())
    def seqs():
        yield []
        yield specials
        yield list(range(len(base),len(vocab)))
        for raw in [b'a\xffb',b'\xe4\xbd',b'\xe4\xbd\xa0',b'\xed\xa0\x80',b'\xf0\x80\x80\x80',b'a\0b\n']:
            yield [byte_ids[b] for b in raw]
        for special in specials:
            yield [byte_ids[0xe4],special,byte_ids[0xbd],byte_ids[0xa0]]
        yield [base['a']]*4096
        ids = range(len(vocab)) if not args.quick else byte_ids+specials
        for i in ids:
            yield [i]
        if not args.quick:
            for a in byte_ids:
                for b in byte_ids:
                    yield [a,b]
        rng = random.Random(35600)
        for _ in range(1000 if args.quick else 10000):
            yield [rng.choice(byte_ids) if rng.randrange(2) else rng.randrange(len(vocab))
                   for _ in range(rng.randrange(80))]
        for text in basic:
            yield ref.encode(text).ids
    def decodes():
        for ids in seqs():
            for skip in (False,True):
                yield str(int(skip))+''.join(' '+str(i) for i in ids), ids, skip
        for ids in [[-1],[len(vocab)],[2147483647],[-2147483648],[0,-1]]:
            for skip in (False,True):
                yield str(int(skip))+''.join(' '+str(i) for i in ids), ids, skip
    def expect_decode(case):
        _, ids, skip = case
        if any(i<0 or i>=len(vocab) for i in ids):
            return 'ERROR'
        return 'TEXT '+ref.decode(ids,skip_special_tokens=skip).encode().hex()
    dec_count = exchange(args.build_dir/'tokenizer-decode-driver',directory,decodes,expect_decode)
    print(f'PASS {name}: {piece_count} piece mappings; {dec_count} decode requests',flush=True)
    cli = args.build_dir/'compact-tokenize'
    for text in ['', '你好 e\u0301', '<|im_start|>user\nHi<|im_end|>\n', 'a\0b\n']:
        out=json.loads(subprocess.check_output([str(cli),'--model-dir',str(directory)],input=text.encode()))
        assert out['model']==name and out['add_bos'] is False
        assert out['ids']==ref.encode(text).ids
        decoded=json.loads(subprocess.check_output([str(cli),'--model-dir',str(directory),'--decode',','.join(map(str,out['ids']))]))
        assert decoded['text']==ref.decode(out['ids'])
    print(f'PASS {name}: CLI model detection, BOS policy, NUL and decode',flush=True)
    return {'model':name,'encode_requests':enc_count,'piece_mappings':piece_count,'decode_requests':dec_count}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=[*MODELS,'all'],default='all')
    parser.add_argument('--build-dir',type=Path,default=ROOT/'build')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=[run(name,args) for name in (MODELS if args.model=='all' else [args.model])]
    if args.output:
        args.output.write_text(json.dumps({'quick':args.quick,'results':result},indent=2)+'\n')
