#!/usr/bin/env python3
"""Draw the README animation from the same verified trace as the terminal demo."""
import argparse
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'demo'))
from trace_bpe import trace_word

WORD = 'bandana'
OUTPUT = ROOT / 'docs/images/bandana-bpe.gif'
INK, MUTED, GREEN = '#172f38', '#48616a', '#006556'
PAPER, WHITE, MINT, LINE = '#f6f8f5', '#ffffff', '#d5eee5', '#bfcec9'


@lru_cache()
def font(size, family):
    if family == 'mono':
        return ImageFont.truetype('DejaVuSansMono.ttf', size)
    # Noto's SC face is index 2 in the packaged CJK collection.
    name = 'NotoSansCJK-Bold.ttc' if family == 'bold' else 'NotoSansCJK-Regular.ttc'
    return ImageFont.truetype(name, size, index=2)


def render(step, number, rules, count):
    canvas = Image.new('RGB', (980, 566), PAPER)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, value, size, color=INK, family='regular', anchor='lm'):
        draw.text((x, y), str(value), font=font(size, family), fill=color, anchor=anchor)

    label(42, 32, 'MapPiece', 22, GREEN, 'bold')
    label(938, 32, 'Qwen3-0.6B  /  ByteLevel BPE', 17, MUTED, 'mono', 'rm')
    label(42, 82, 'bandana 的五次合并', 36, INK, 'bold')
    label(938, 84, '输出' if step.chosen is None else f'第 {number} / {count} 次合并',
          24, GREEN, 'bold', 'rm')
    draw.line((42, 115, 938, 115), fill=LINE)
    label(42, 140, '工作区 · 当前片段与 token ID', 19, MUTED)

    x = 42
    for i, (piece, token_id) in enumerate(zip(step.pieces, step.ids)):
        right = x + 128 * len(piece)
        selected = step.chosen is not None and i in (step.chosen, step.chosen + 1)
        draw.rounded_rectangle((x + 3, 164, right - 3, 239), radius=10,
                               fill=MINT if selected else WHITE,
                               outline=GREEN if selected else LINE, width=3 if selected else 1)
        label((x + right) / 2, 188, piece, 27, INK, 'mono', 'mm')
        label((x + right) / 2, 220, token_id, 17, MUTED, 'mono', 'mm')
        if i < len(step.ranks):
            color = GREEN if i == step.chosen else MUTED
            draw.line((right, 242, right, 250), fill=color, width=2)
            rank = step.ranks[i]
            label(right, 265, rank if rank is not None else '×', 19, color, 'mono', 'mm')
        x = right
    label(42, 298, '边界下方是合并规则的 rank，数值越小越优先。× 表示没有规则。', 18, MUTED)

    draw.rounded_rectangle((42, 328, 499, 540), radius=12, fill=WHITE, outline=LINE)
    label(60, 354, '只读映射 · 合并表节选', 21, INK, 'bold')
    for x, heading in [(66, 'rank'), (164, '输入片段'), (351, '结果 ID')]:
        label(x, 390, heading, 16, MUTED)
    for row, (rank, expression, token_id) in enumerate(rules):
        y = 420 + 31 * row
        active = step.chosen is not None and rank == step.ranks[step.chosen]
        if active:
            draw.rounded_rectangle((55, y - 14, 484, y + 15), radius=6, fill=MINT)
        for x, value in [(66, rank), (164, expression), (351, token_id)]:
            label(x, y, value, 18, GREEN if active else INK, 'mono')

    i = step.chosen
    if i is None:
        label(533, 363, '停止合并', 22, GREEN, 'bold')
        label(533, 421, str(list(step.ids)), 31, INK, 'mono')
        label(533, 481, '剩余边界没有规则。', 21)
        label(533, 514, '按从左到右的顺序输出原词表 ID。', 19, MUTED)
    else:
        a, b = step.pieces[i:i + 2]
        rank = step.ranks[i]
        label(533, 363, f'选中 rank {rank}', 22, GREEN, 'bold')
        label(533, 421, f'{a} + {b} → {a}{b}', 29, INK, 'mono')
        note = '最低 rank 并列，取最左侧。' if step.ranks.count(rank) > 1 else '这是当前边界中的最低 rank。'
        label(533, 481, note, 21)
        label(533, 514, '合并后，重新查询新片段两侧的边界。', 19, MUTED)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/compact-tokenize')
    args = parser.parse_args()
    steps = trace_word(WORD, args.cli)
    # Show the same table on every frame. Only the selected row changes.
    rows = set()
    for step, following in zip(steps, steps[1:]):
        i = step.chosen
        rows.add((step.ranks[i], ' + '.join(step.pieces[i:i + 2]), following.ids[i]))
    rules = sorted(rows)
    frames = [render(step, n, rules, len(steps) - 1) for n, step in enumerate(steps, 1)]
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], loop=0,
                   duration=[3600] + [2700] * (len(frames) - 2) + [4200], optimize=True)
    print(f'{OUTPUT.relative_to(ROOT)}: {len(frames)} frames')


if __name__ == '__main__':
    main()
