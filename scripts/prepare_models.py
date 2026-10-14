#!/usr/bin/env python3
"""Download pinned assets and compile the compact C++ runtime model."""
import hashlib
import argparse
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'models'
REPO = 'onnx-community/gemma-3-270m-it-ONNX'
REVISION = '2dbbfdb1b59bd034eb959428c6a7da9dd7ea27f0'
EXPECTED = {
    'tokenizer.model': '1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c',
    'tokenizer.json': '55da1312bdf1d7d8fe8d9d1b3eed04086261149e6034e0ac3f8c633b67f5aac8',
}

def prepare_gemma():
    DEST.mkdir(exist_ok=True)
    for name, sha in EXPECTED.items():
        path = DEST / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
            temp = path.with_suffix('.download')
            urllib.request.urlretrieve(url, temp)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != sha:
                temp.unlink()
                raise RuntimeError(f'Checksum mismatch: {name}')
            temp.replace(path)
        print(f'{name}: SHA-256 verified')
    data = json.loads((DEST / 'tokenizer.json').read_text())
    assert data['model']['type'] == 'BPE'
    assert len(data['added_tokens']) == 6415
    rows = []
    for token in data['added_tokens']:
        # This matcher implements literal, unstripped added tokens only.
        if any(token[k] for k in ['single_word', 'lstrip', 'rstrip', 'normalized']):
            raise RuntimeError('Unsupported added-token matching rule')
        rows.append(f"{token['id']} {token['content'].encode('utf-8').hex()}\n")
    (DEST / 'added_tokens.hex').write_text(''.join(rows))
    from compact_model import compile_model
    compact = compile_model(DEST)
    (DEST / 'provenance.json').write_text(json.dumps({
        'repository': REPO, 'revision': REVISION, 'sha256': EXPECTED,
        'compact': compact,
        'official_repository': 'google/gemma-3-270m-it',
        'official_revision_checked': 'ac82b4e820549b854eebf28ce6dedaf9fdfa17b3',
        'shared_tokenizer_model_git_blob': '14f810a829755bae3fafd6f97096dbd2eac556bd',
        'note': 'tokenizer.model has the same LFS pointer Git object in both repositories. tokenizer.json is the ONNX conversion; it is not byte-identical to the gated official JSON.'
    }, indent=2)+'\n')
    print('Prepared models/added_tokens.hex (6415 entries).')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['gemma3-270m', 'qwen3-0.6b', 'qwen3.5-0.8b', 'all'], default='gemma3-270m')
    args = parser.parse_args()
    if args.model in ('gemma3-270m', 'all'):
        prepare_gemma()
    if args.model != 'gemma3-270m':
        from qwen_compact import MODELS, prepare
        prepare(list(MODELS) if args.model == 'all' else [args.model], DEST)


if __name__ == '__main__':
    main()
