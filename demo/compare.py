#!/usr/bin/env python3
"""Compare independent compact/reference processes with identical encode/decode inputs.

Gemma uses the original SentencePiece C++ demo. Qwen uses official HF Python/Rust.
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'models')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--text', help='UTF-8 text, up to 256 bytes; default: 你好 Gemma!')
    inputs.add_argument('--decode', metavar='IDS', help='Compare decoding only, using comma/whitespace-separated IDs')
    parser.add_argument('--no-bos', action='store_true')
    parser.add_argument('--keep-special-tokens', action='store_true')
    parser.add_argument('--include-native', action='store_true', help='Also show direct SentencePiece Decode (semantics can differ)')
    parser.add_argument('--repeat', type=int, default=10000)
    parser.add_argument('--output', type=Path, help='Optionally save full measurements as JSON')
    args = parser.parse_args()
    if not 1 <= args.repeat <= 1000000:
        parser.error('--repeat must be 1..1000000')
    if args.decode is not None and args.no_bos:
        parser.error('--no-bos applies to text encoding only')
    with (args.model_dir / 'tokenizer.compact').open('rb') as model:
        qwen = model.read(8) == b'QWTOK\r\n\0'
    if qwen and args.include_native:
        parser.error('--include-native is only available for Gemma SentencePiece')
    python = ROOT / '.venv/bin/python'
    commands = {'compact': [str((args.build_dir / 'gemma-tokenize').resolve())],
                'reference': ([str(python if python.exists() else Path(sys.executable)), str(ROOT / 'demo/hf_reference.py')]
                              if qwen else [str((args.build_dir / 'gemma-tokenize-reference').resolve())])}
    for command in commands.values():
        exe = Path(command[0])
        if not exe.is_file():
            parser.error(f'Missing {exe}; build with -DBUILD_REFERENCE_TOKENIZER=ON')
    report = {'platform': platform.platform(), 'repeat': args.repeat,
              'reference_kind': 'huggingface_tokenizers_python' if qwen else 'sentencepiece_cpp',
              'model_dir': str(args.model_dir.resolve()), 'encode': {}, 'decode': {}}

    def run(engine, flags, stdin=None, allow_failure=False):
        command = [*commands[engine], '--model-dir', str(args.model_dir.resolve()),
                   '--repeat', str(args.repeat), *flags]
        result = subprocess.run(command, input=stdin, capture_output=True)
        if result.returncode:
            error = result.stderr.decode(errors='replace').strip()
            if allow_failure:
                return {'error': error, 'returncode': result.returncode}
            raise RuntimeError(f'{engine}: {error}')
        return json.loads(result.stdout)

    if args.decode is None:
        text = args.text if args.text is not None else '你好 Gemma!'
        report['input'] = text
        for engine in commands:
            report['encode'][engine] = run(engine, ['--no-bos'] if args.no_bos else [], text.encode())
        report['encode_equal'] = report['encode']['compact']['ids'] == report['encode']['reference']['ids']
        # Identical IDs are sent to BOTH decoders, even if the encoders disagree.
        ids = report['encode']['compact']['ids']
        wire_ids = ','.join(map(str, ids))
    else:
        wire_ids = args.decode
        report['encode_equal'] = None
    report['decode_input'] = wire_ids
    flags = ['--decode', wire_ids]
    if args.keep_special_tokens:
        flags.append('--keep-special-tokens')
    for engine in commands:
        report['decode'][engine] = run(engine, flags)
    report['decode_equal'] = report['decode']['compact']['text'] == report['decode']['reference']['text']
    if args.include_native:
        report['native_decode'] = run('reference', ['--decode', wire_ids, '--native-decode'], allow_failure=True)
        native = report['native_decode']
        report['native_decode_equal'] = (native['text'] == report['decode']['compact']['text']) if 'text' in native else None

    if qwen:
        print('Independent processes: compact C++ vs official HF Python/Rust. HF RSS includes its Python/runtime baseline.')
        print('HF timings include Python binding/ID conversion overhead; they are not pure Rust kernel timings.')
    else:
        print('Independent C++ processes; RSS includes each loaded model. Python memory is excluded.')
    print(f"{'Operation / implementation':<34} {'Load ms':>10} {'Mean us':>12} {'Loaded MiB':>12} {'Peak MiB':>10}")

    def row(label, operation, data):
        if 'error' in data:
            print(f'{label}: {data["error"]}')
            return
        timing, memory = data['timing'], data['memory_kib']
        print(f"{label:<34} {timing['load_ms']:>10.3f} {timing['mean_'+operation+'_us']:>12.3f} "
              f"{memory['after_load']/1024:>12.2f} {memory['peak_rss']/1024:>10.2f}")

    for operation in ('encode', 'decode'):
        for engine, data in report[operation].items():
            row(f'{operation} / {engine}', operation, data)
    if args.include_native:
        row('decode / SentencePiece native', 'decode', report['native_decode'])
    if qwen:
        for engine in commands:
            measurement = report['encode'].get(engine, report['decode'][engine])
            memory = measurement['memory_kib']
            print(f"{engine} load RSS increase: {(memory['after_load']-memory['before_load'])/1024:.2f} MiB")
    if report['encode_equal'] is not None:
        print('Encode IDs equal:', report['encode_equal'])
        print('IDs:', report['encode']['compact']['ids'])
    print('Decode text equal (HF-compatible):', report['decode_equal'])
    print('Decoded text:', json.dumps(report['decode']['compact']['text'], ensure_ascii=False))
    if args.include_native and 'text' in report['native_decode']:
        print('Native SentencePiece text:', json.dumps(report['native_decode']['text'], ensure_ascii=False))
        print('Native text equal (different semantics allowed):', report['native_decode_equal'])
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return 0 if report['encode_equal'] is not False and report['decode_equal'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        raise SystemExit(str(error))
