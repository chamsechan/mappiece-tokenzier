#!/usr/bin/env python3
"""Check independent model assets, native decode semantics and comparison demo."""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
compact = ROOT / 'build/gemma-tokenize'
reference = ROOT / 'build/gemma-tokenize-reference'


def invoke(exe, directory, *flags):
    return subprocess.run([str(exe), '--model-dir', str(directory), *flags], capture_output=True)


with tempfile.TemporaryDirectory(prefix='gemma-independent-') as directory:
    parent = Path(directory)
    compact_assets, reference_assets = parent / 'compact', parent / 'reference'
    compact_assets.mkdir()
    reference_assets.mkdir()
    (compact_assets / 'tokenizer.compact').symlink_to(ROOT / 'models/tokenizer.compact')
    for name in ['tokenizer.model', 'added_tokens.hex']:
        (reference_assets / name).symlink_to(ROOT / 'models' / name)
    for flags in [('--text', '你好 Gemma!'), ('--decode', '2,144626,147224,236888'),
                  ('--decode', '2,4,262144', '--keep-special-tokens')]:
        a = invoke(compact, compact_assets, *flags)
        b = invoke(reference, reference_assets, *flags)
        assert a.returncode == b.returncode == 0, (a.stderr, b.stderr)
        x, y = json.loads(a.stdout), json.loads(b.stdout)
        key = 'ids' if flags[0] == '--text' else 'text'
        assert x[key] == y[key]
    assert invoke(compact, reference_assets, '--text', 'hi').returncode == 1
    assert invoke(reference, compact_assets, '--text', 'hi').returncode == 1
    native = invoke(reference, reference_assets, '--decode', '335,493,336', '--native-decode')
    hf = invoke(reference, reference_assets, '--decode', '335,493,336')
    assert json.loads(native.stdout)['text'] == 'a�b'
    assert json.loads(native.stdout)['decoder'] == 'sentencepiece_native'
    assert json.loads(native.stdout)['skip_special_tokens'] is None
    assert json.loads(hf.stdout)['text'] == '���'
    assert invoke(reference, reference_assets, '--decode', '262144', '--native-decode').returncode == 1
    for flags in [('--native-decode',), ('--decode', '2', '--native-decode', '--keep-special-tokens')]:
        assert invoke(reference, reference_assets, *flags).returncode == 1
    for flags in [('--text', '你好 Gemma!'), ('--text', '<bos><mask>', '--no-bos', '--keep-special-tokens'),
                  ('--decode', '335,493,336', '--include-native'),
                  ('--decode', '262144', '--include-native'), ('--decode', '')]:
        output = parent / 'comparison.json'
        result = subprocess.run(['python3', str(ROOT / 'demo/compare.py'), '--repeat', '1',
                                 '--output', str(output), *flags], capture_output=True)
        assert result.returncode == 0, result.stderr
        report = json.loads(output.read_text())
        assert report['decode_equal'] and report['encode_equal'] is not False
        if flags[1] == '262144':
            assert 'error' in report['native_decode']
        if flags[1] == '335,493,336':
            assert report['native_decode_equal'] is False
    invalid = subprocess.run(['python3', str(ROOT / 'demo/compare.py'), '--decode', '-1'], capture_output=True)
    assert invalid.returncode != 0

links = subprocess.check_output(['ldd', str(compact)], text=True)
assert 'sentencepiece' not in links and 'protobuf' not in links
assert 'sentencepiece' in subprocess.check_output(['ldd', str(reference)], text=True)
print('PASS: independent model assets and library linkage; reference native/HF decode modes; comparison demo and errors')
