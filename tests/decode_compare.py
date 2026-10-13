#!/usr/bin/env python3
"""Compare complete-sequence decoding with the pinned HF decoder, plus CLI/API errors."""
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
parser.add_argument('--driver', type=Path, help='Override decoder test executable (e.g. independent reference)')
parser.add_argument('--cli', type=Path, help='Override production/demo CLI executable')
parser.add_argument('--quick', action='store_true', help='Targeted sanitizer run instead of exhaustive vocabulary/byte pairs')
args = parser.parse_args()
reference = Tokenizer.from_file(str(ROOT / 'models/tokenizer.json'))
source = json.loads((ROOT / 'models/tokenizer.json').read_text())
vocab = source['model']['vocab']
byte_ids = [vocab[f'<0x{i:02X}>'] for i in range(256)]
specials = [t['id'] for t in source['added_tokens'] if t['special']]
added = [t['id'] for t in source['added_tokens']]


def byte_tokens(text):
    return [byte_ids[b] for b in text]


def cases():
    basic = [[], [2, 9259, 236764, 1902, 236888], [2, 144626, 236900, 12811, 237354],
             specials, [262144], [vocab['▁']], [vocab['▁▁']], [vocab['<unused0>']],
             byte_tokens(b'\0\t\r\n'), byte_tokens('你🙂'.encode()),
             byte_tokens('▁'.encode()), byte_tokens(b'a\xffb'),
             byte_tokens(b'\xe4\xbd'), byte_tokens(b'\xe4\xbd\xa0\xff'),
             byte_tokens(b'\xc0\x80'), byte_tokens(b'\xed\xa0\x80'),
             byte_tokens(b'\xf4\x90\x80\x80'), byte_tokens(b'\xe0\x9f\xbf'),
             byte_tokens(b'\xf0\x8f\xbf\xbf'), byte_tokens(b'\xf5\x80\x80\x80'),
             byte_tokens(b'\xe0\xa0\x80\xf0\x90\x80\x80\xf4\x8f\xbf\xbf'),
             byte_tokens(b'\xe4') + [2] + byte_tokens(b'\xbd\xa0'),
             byte_tokens(b'\xe4') + [9259] + byte_tokens(b'\xbd\xa0'),
             [vocab['a']] * 4096, byte_tokens(b'A' * 4096),
             byte_tokens(b'A' * 4095 + b'\xff')]
    # Skipping any special must join adjacent byte tokens; keeping it splits them.
    basic += [byte_tokens(b'\xe4') + [s] + byte_tokens(b'\xbd\xa0') for s in specials]
    # Output UTF-8 may span byte tokens, but never an ordinary token boundary.
    basic += [byte_tokens(b'\xe4\xbd') + [vocab['a']] + byte_tokens(b'\xa0')]
    for ids in basic:
        yield ids
    if not args.quick:
        for token_id in range(262145):
            yield [token_id]
        for first in byte_ids:
            for second in byte_ids:
                yield [first, second]
    else:
        for token_id in byte_ids + added:
            yield [token_id]
    rng = random.Random(271)
    for _ in range(1000 if args.quick else 10000):
        ids = []
        for _ in range(rng.randrange(100)):
            kind = rng.randrange(4)
            ids.append(rng.choice(byte_ids) if kind == 0 else
                       rng.choice(specials) if kind == 1 else
                       rng.choice(added) if kind == 2 else rng.randrange(262145))
        yield ids
    alphabet = list('abcXYZ 0123.,<>\n\r\t你好世界é▁') + ['🙂', '𝕳', '\x00', '\u0301', '\u200d']
    for _ in range(300 if args.quick else 3000):
        text = ''.join(rng.choices(alphabet, k=rng.randrange(80)))
        yield reference.encode(text).ids


def requests():
    for ids in cases():
        for skip in (True, False):
            yield ids, skip
    # The C++ API deliberately rejects invalid IDs, consistent with piece().
    for ids in ([-1], [262145], [2147483647], [-2147483648], [2, -1, 1], [9259, 262145]):
        for skip in (True, False):
            yield ids, skip


proc = subprocess.Popen([str(args.driver or args.build_dir / 'tokenizer-decode-driver'), str(ROOT / 'models')],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
errors = []


def write_requests():
    try:
        for ids, skip in requests():
            proc.stdin.write(str(int(skip)) + ''.join(' ' + str(i) for i in ids) + '\n')
        proc.stdin.close()
    except (BrokenPipeError, ValueError) as error:
        errors.append(error)


writer = threading.Thread(target=write_requests, daemon=True)
writer.start()
count = rejected = 0
try:
    for ids, skip in requests():
        line = proc.stdout.readline().rstrip('\n')
        if any(i < 0 or i >= 262145 for i in ids):
            assert line == 'ERROR', (ids, skip, line)
            rejected += 1
        else:
            expected = 'TEXT ' + reference.decode(ids, skip_special_tokens=skip).encode().hex()
            assert line == expected, (ids, skip, line, expected)
            count += 1
    writer.join(timeout=30)
    assert not writer.is_alive() and not errors, errors
    assert proc.stdout.read() == ''
    assert proc.wait() == 0
finally:
    if proc.poll() is None:
        proc.kill()
    proc.wait()
print(f'PASS: {count} HF decode comparisons; {rejected} invalid-ID requests rejected', flush=True)

cli = str(args.cli or args.build_dir / 'gemma-tokenize')
for ids in [[], [2, 9259, 236764, 1902, 236888], byte_tokens('你🙂'.encode()),
            byte_tokens(b'a\0b\n'), byte_tokens(b'\xe4\xbd'), [vocab['a']] * 1024, specials]:
    for skip in (True, False):
        # Exercise commas, whitespace, empty inputs and JSON escaping.
        for separator in [',', ' ']:
            command = [cli, '--model-dir', str(ROOT / 'models'), '--decode', separator.join(map(str, ids)), '--repeat', '2']
            if not skip:
                command.append('--keep-special-tokens')
            result = subprocess.run(command, capture_output=True, check=True)
            decoded = json.loads(result.stdout)
            expected = reference.decode(ids, skip_special_tokens=skip)
            assert decoded['text'] == expected
            assert decoded['output_bytes'] == len(expected.encode())
            assert decoded['token_count'] == len(ids)
            assert decoded['skip_special_tokens'] == skip
            assert decoded['timing']['repeat'] == 2
            assert all(v > 0 for v in decoded['memory_kib'].values())
for invalid in ['-1', '262145', '999999999999999999999', '1,,2', ',1', '1,', '1x', '1.5', '[1,2]', 'a']:
    result = subprocess.run([cli, '--decode', invalid], capture_output=True)
    assert result.returncode == 1 and not result.stdout and b'error:' in result.stderr, (invalid, result)
for conflict in [['--decode', '2', '--text', 'hello'], ['--decode', '2', '--no-bos'],
                 ['--keep-special-tokens'], ['--decode', '2', '--decode', '3'], ['--decode']]:
    result = subprocess.run([cli, *conflict], capture_output=True)
    assert result.returncode == 1 and not result.stdout, (conflict, result)
print('PASS: decode CLI JSON, NUL/newlines, long sequences, special-token flags and argument errors')
