#!/usr/bin/env python3
"""Measure standalone C++ processes; Python memory is excluded from results."""
import argparse
import json
import platform
import statistics
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--build-dir', type=Path, default=root / 'build')
parser.add_argument('--reference', type=Path, help='Original gemma-tokenize-reference executable')
parser.add_argument('--rounds', type=int, default=5)
parser.add_argument('--output', type=Path, default=root / 'results/benchmark.json')
args = parser.parse_args()
if args.rounds < 1:
    parser.error('--rounds must be positive')
phrase = 'The quick brown fox jumps over the lazy dog. '
samples = {
    'english_256_bytes': (phrase*6)[:256],
    'chinese_256_bytes': '你'*85+'a',
    'mixed_256_bytes': ('你好 Gemma! '*20).encode()[:252].decode()+'test',
}
engines = {'compact': args.build_dir / 'gemma-tokenize'}
if args.reference:
    engines['reference'] = args.reference
report = {
    'platform': platform.platform(), 'architecture': platform.machine(),
    'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
    'build': 'Release', 'units': 'KiB (1024 bytes)', 'rounds': args.rounds,
    'runs': [], 'summary': [],
}
if args.reference:
    report['reference_sentencepiece_version'] = subprocess.check_output(
        ['pkg-config', '--modversion', 'sentencepiece'], text=True).strip()
for round_id in range(args.rounds):
    for name, text in samples.items():
        assert len(text.encode()) == 256
        order = list(engines.items())
        if round_id % 2:
            order.reverse()
        for engine, exe in order:
            run = subprocess.run([str(exe.resolve()), '--model-dir', str(root/'models'), '--repeat', '10000'],
                                 input=text.encode(), capture_output=True, check=True)
            data = json.loads(run.stdout)
            report['runs'].append({'sample': name, 'engine': engine, 'round': round_id+1, **data})
for name in samples:
    summary = {'sample': name}
    for engine in engines:
        runs = [r for r in report['runs'] if r['sample'] == name and r['engine'] == engine]
        summary[engine] = {
            'median_encode_us': statistics.median(r['timing']['mean_encode_us'] for r in runs),
            'median_load_ms': statistics.median(r['timing']['load_ms'] for r in runs),
            'max_after_load_kib': max(r['memory_kib']['after_load'] for r in runs),
            'max_peak_rss_kib': max(r['memory_kib']['peak_rss'] for r in runs),
        }
    if args.reference:
        summary['encode_time_ratio'] = summary['compact']['median_encode_us'] / summary['reference']['median_encode_us']
    report['summary'].append(summary)
    print(json.dumps(summary))
sweep = args.build_dir / 'tokenizer-runtime-test'
if sweep.exists():
    report['vocabulary_sweep'] = json.loads(subprocess.check_output([str(sweep.resolve()), str(root/'models')]))
    print('vocabulary_sweep', json.dumps(report['vocabulary_sweep']))
report['acceptance'] = {
    'memory_limit_kib': 15*1024, 'max_encode_time_ratio': 1.2,
    'memory_pass': all(r['memory_kib']['peak_rss'] <= 15*1024 for r in report['runs'] if r['engine'] == 'compact')
                   and ('vocabulary_sweep' not in report or report['vocabulary_sweep']['peak_rss_kib'] <= 15*1024),
    'speed_pass': all(s['encode_time_ratio'] <= 1.2 for s in report['summary']) if args.reference else None,
}
args.output.parent.mkdir(exist_ok=True, parents=True)
args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
assert report['acceptance']['memory_pass'], 'Memory budget exceeded (see report)'
if args.reference:
    for name in samples:
        ids = [r['ids'] for r in report['runs'] if r['sample'] == name]
        assert all(i == ids[0] for i in ids), f'ID mismatch: {name}'
    assert report['acceptance']['speed_pass'], 'Latency budget exceeded (see report)'
