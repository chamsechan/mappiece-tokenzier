#!/usr/bin/env python3
"""Full vocabulary and deterministic fuzz against both original and HF engines."""
import argparse
import json
import random
import subprocess
import threading
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
parser.add_argument('--random-cases', type=int, default=100000)
args = parser.parse_args()
model = json.loads((ROOT / 'models/tokenizer.json').read_text())
reference = Tokenizer.from_file(str(ROOT / 'models/tokenizer.json'))
vocab = sorted(model['model']['vocab'], key=model['model']['vocab'].get)
vocab.append('<image_soft_token>')
added = [t['content'] for t in model['added_tokens']]


def requests():
    for token_id, token in enumerate(vocab):
        yield f'P{token_id}\n', 'PIECE ' + token.encode().hex()
    for token_id in (-1, 262145, 2147483647):
        yield f'P{token_id}\n', 'ERROR'
    # Both literal vocabulary spellings and their ordinary-space surfaces.
    for token in vocab:
        for text in dict.fromkeys((token, token.replace('▁', ' '))):
            for bos in (False, True):
                yield str(int(bos)) + text.encode().hex() + '\n', (text, bos)
    # Longest matches, adjacent specials, whitespace normalization and boundary lengths.
    for token in added:
        for text in (token + '<bos>' + token, ' ' + token + '\x00' + token + ' '):
            if len(text.encode()) <= 256:
                yield '1' + text.encode().hex() + '\n', (text, True)
    for n in range(257):
        for text in (' ' * n, '▁' * (n // 3), 'a' + ' ' * max(0, n-1), '\x00' * n):
            yield '0' + text.encode().hex() + '\n', (text, False)
    rng = random.Random(270)
    alphabet = list('abcXYZ 0123.,<>\n\t\r你好世界é▁') + ['🙂', '𝕳', '\x00', '\u0301', '\u00a0', '\u200d']
    for case in range(args.random_cases):
        # Mixture of vocab fragments, full-range Unicode, special tokens and spaces.
        fragments = []
        budget = rng.randrange(257)
        while budget:
            choice = rng.randrange(8)
            if choice == 0:
                cp = rng.randrange(0x110000)
                if 0xd800 <= cp <= 0xdfff:
                    continue
                frag = chr(cp)
            elif choice == 1:
                frag = rng.choice(vocab).replace('▁', ' ')
            elif choice == 2:
                frag = rng.choice(added)
            elif choice == 3:
                frag = ' ' * rng.randrange(1, 33)
            else:
                frag = rng.choice(alphabet)
            size = len(frag.encode())
            if size > budget:
                break
            fragments.append(frag)
            budget -= size
        text = ''.join(fragments)
        for bos in (False, True):
            yield str(int(bos)) + text.encode().hex() + '\n', (text, bos)


executables = [args.build_dir / 'tokenizer-test-driver', args.build_dir / 'tokenizer-reference-driver']
processes = [subprocess.Popen([str(exe), str(ROOT / 'models')], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True) for exe in executables]
errors = []


def write_requests():
    try:
        for wire, _ in requests():
            for proc in processes:
                proc.stdin.write(wire)
        for proc in processes:
            proc.stdin.close()
    except (BrokenPipeError, ValueError) as error:
        errors.append(error)


writer = threading.Thread(target=write_requests, daemon=True)
writer.start()
counts = {'pieces': 0, 'encodings': 0, 'invalid_ids': 0, 'random_texts': args.random_cases}
try:
    for wire, expected in requests():
        lines = [proc.stdout.readline().rstrip('\n') for proc in processes]
        if isinstance(expected, tuple):
            text, bos = expected
            ids = reference.encode(text, add_special_tokens=bos).ids
            expected = 'OK' + ''.join(f' {token_id}' for token_id in ids)
            counts['encodings'] += 1
        elif expected == 'ERROR':
            counts['invalid_ids'] += 1
        else:
            counts['pieces'] += 1
        assert all(line == expected for line in lines), (wire, lines, expected)
    writer.join(timeout=30)
    assert not writer.is_alive() and not errors, errors
    for proc in processes:
        assert proc.stdout.read() == ''
        assert proc.wait() == 0
finally:
    for proc in processes:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
print('PASS: full vocabulary and three-way differential tests', json.dumps(counts))
