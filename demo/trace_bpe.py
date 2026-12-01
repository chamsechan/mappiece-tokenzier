#!/usr/bin/env python3
"""Replay Qwen3-0.6B BPE on one ASCII word and check the IDs with the C++ CLI."""
import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/qwen3-0.6b'


@dataclass(frozen=True)
class Step:
    pieces: tuple[str, ...]
    ids: tuple[int, ...]
    ranks: tuple[Optional[int], ...]  # One rank per boundary, None if no rule matches.
    chosen: Optional[int]


def trace_word(word, cli):
    # ASCII letters form one pre-token and each byte has the same visible spelling.
    if not word.isascii() or not word.isalpha() or len(word) > 256:
        raise ValueError('Use one word of 1–256 ASCII letters, e.g. bandana.')
    if not (MODEL / 'tokenizer.json').is_file() or not (MODEL / 'tokenizer.compact').is_file():
        raise ValueError('Prepare the example with scripts/prepare_models.py --model qwen3-0.6b.')
    if not cli.is_file():
        raise ValueError(f'Build compact-tokenize or pass its path with --cli (looked for {cli}).')
    expected = subprocess.run([str(cli.resolve()), '--model-dir', str(MODEL), '--text', word],
                              capture_output=True, text=True)
    if expected.returncode:
        raise ValueError(expected.stderr.strip())
    expected_ids = json.loads(expected.stdout)['ids']
    model = json.loads((MODEL / 'tokenizer.json').read_text())['model']
    ranks = {}
    for rank, rule in enumerate(model['merges']):
        left, right = rule.split(' ') if isinstance(rule, str) else rule
        ranks[left, right] = rank

    steps = []
    pieces = list(word)
    while True:
        boundaries = tuple(ranks.get(pair) for pair in zip(pieces, pieces[1:]))
        choices = [(rank, i) for i, rank in enumerate(boundaries) if rank is not None]
        chosen = min(choices)[1] if choices else None
        ids = tuple(model['vocab'][piece] for piece in pieces)
        steps.append(Step(tuple(pieces), ids, boundaries, chosen))
        if chosen is None:
            break
        pieces[chosen:chosen + 2] = [pieces[chosen] + pieces[chosen + 1]]
    if list(ids) != expected_ids:
        raise ValueError(f'Trace IDs {list(ids)} differ from compact-tokenize IDs {expected_ids}.')
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('word', nargs='?', default='bandana')
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/compact-tokenize')
    args = parser.parse_args()
    try:
        steps = trace_word(args.word, args.cli)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')
    for step in steps:
        i = step.chosen
        action = 'stop' if i is None else f'{step.pieces[i]} + {step.pieces[i+1]}  (rank {step.ranks[i]})'
        print(f'{" | ".join(step.pieces)}  ->  {action}')
    print(f'IDs verified with compact-tokenize: {list(steps[-1].ids)}')


if __name__ == '__main__':
    main()
