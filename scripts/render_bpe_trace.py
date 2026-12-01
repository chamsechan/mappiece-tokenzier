#!/usr/bin/env python3
"""Render the Qwen3 BPE trace and the file mapping used by the C++ encoder."""
import argparse
import struct
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'demo'))
from trace_bpe import MODEL, trace_word

WORD = 'bandana'
OUTPUT = ROOT / 'docs/images/bandana-bpe.gif'
INK, MUTED, GREEN = '#172e36', '#49616a', '#006352'
WHITE, PAPER, MINT, LINE = '#ffffff', '#f7f9f8', '#d9eee6', '#c2d1cd'
DISK, OCHRE, EDGE = '#f6f1e8', '#82511d', '#d9c6a9'


@lru_cache()
def font(size, family):
    if family == 'mono':
        return ImageFont.truetype('DejaVuSansMono.ttf', size)
    name = 'NotoSansCJK-Bold.ttc' if family == 'bold' else 'NotoSansCJK-Regular.ttc'
    return ImageFont.truetype(name, size, index=2)


def read_rules(path, steps):
    """Read the displayed (left ID, right ID, result ID) records from the compact file."""
    with path.open('rb') as model:
        header = struct.unpack('<64I', model.read(256))
        rule_offset = header[26]  # QWTOK v1, section 2
        records = {}
        for step, following in zip(steps, steps[1:]):
            i = step.chosen
            rank = step.ranks[i]
            model.seek(rule_offset + rank * 12)
            record = struct.unpack('<3I', model.read(12))
            if record != (step.ids[i], step.ids[i + 1], following.ids[i]):
                raise ValueError(f'Compact merge record {rank} differs from the source JSON.')
            records[rank] = record
    return records


def render(stage, step, number, count, records, model_size):
    image = Image.new('RGB', (1000, 564), PAPER)
    draw = ImageDraw.Draw(image)

    def label(x, y, value, size, color=INK, family='regular', anchor='lm'):
        draw.text((x, y), str(value), font=font(size, family), fill=color, anchor=anchor)

    label(30, 35, 'BPE 编码与内存映射', 32, INK, 'bold')
    label(970, 37, f'Qwen3-0.6B  /  {WORD}', 20, MUTED, 'mono', 'rm')

    # The two regions in the process have different lifetimes and permissions.
    draw.rounded_rectangle((28, 72, 972, 347), radius=12, fill=WHITE, outline=LINE)
    label(50, 104, '进程内存', 24, INK, 'bold')
    phase = {'prepare': '模型未加载', 'map': '模型加载', 'encode': f'合并 {number} / {count}', 'output': '编码完成'}
    label(949, 104, phase[stage], 21, OCHRE if stage == 'prepare' else GREEN, 'bold', 'rm')
    draw.line((50, 128, 949, 128), fill=LINE)
    label(52, 151, '请求工作区', 18, MUTED, 'bold')

    if step is None:
        label(52, 204, '当前片段与候选合并队列', 27, MUTED)
        label(52, 250, '编码时按输入长度分配', 18, MUTED)
    else:
        chosen = step.chosen
        if chosen is None:
            caption = '输出 ID  ' + str(list(step.ids))
        elif step.ranks.count(step.ranks[chosen]) > 1:
            caption = '最小 rank 并列，优先合并左侧片段'
        else:
            caption = '优先合并 rank 最小的相邻片段'
        label(949, 151, caption, 18, GREEN, anchor='rm')
        label(55, 262, '候选 rank', 16, MUTED)
        left = 52
        for i, (piece, token_id) in enumerate(zip(step.pieces, step.ids)):
            right = left + 128 * len(piece)
            selected = chosen is not None and i in (chosen, chosen + 1)
            draw.rounded_rectangle((left + 3, 173, right - 3, 237), radius=7,
                                   fill=MINT if selected else PAPER,
                                   outline=GREEN if selected else LINE, width=2 if selected else 1)
            label((left + right) / 2, 193, piece, 26, INK, 'mono', 'mm')
            label((left + right) / 2, 221, token_id, 17, MUTED, 'mono', 'mm')
            if i < len(step.ranks):
                color = GREEN if i == chosen else MUTED
                draw.line((right, 240, right, 248), fill=color, width=2)
                rank = step.ranks[i]
                label(right, 262, rank if rank is not None else '×', 18, color, 'mono', 'mm')
            left = right

    draw.rounded_rectangle((43, 288, 957, 335), radius=6, fill='#edf4f1')
    label(55, 311, '只读映射区', 18, GREEN, 'bold')
    if stage == 'prepare':
        label(190, 311, '加载模型时建立', 19, MUTED)
    elif stage == 'map':
        label(190, 311, '校验文件布局与 CRC-32', 20)
    elif stage == 'output':
        label(190, 311, f'片段对 {step.ids} 无合并规则', 20)
    else:
        i = step.chosen
        rank = step.ranks[i]
        record = records[rank]
        label(190, 311, f'rank {rank}    ({record[0]}, {record[1]}) → {record[2]}', 20, INK, 'mono')
        a, b = step.pieces[i:i + 2]
        label(937, 311, f'{a} + {b} → {a}{b}', 21, GREEN, 'mono', 'rm')

    # The file is written during preparation. Its contents stay fixed throughout encoding.
    draw.rounded_rectangle((28, 410, 972, 541), radius=12, fill=DISK, outline=EDGE)
    label(50, 436, '磁盘文件', 24, INK, 'bold')
    if stage == 'prepare':
        label(53, 479, 'tokenizer.json', 19, INK, 'mono')
        label(53, 509, 'Unicode 数据', 18, MUTED)
        label(278, 471, '离线编译', 17, OCHRE, anchor='mm')
        draw.line((216, 495, 338, 495), fill=OCHRE, width=2)
        draw.polygon(((338, 495), (329, 490), (329, 500)), fill=OCHRE)
    else:
        label(53, 479, 'QWTOK v1', 20, INK, 'mono')
        label(53, 509, '运行时以只读方式打开', 18, MUTED)
    draw.rounded_rectangle((355, 424, 956, 528), radius=7, fill=WHITE, outline=EDGE, width=2)
    label(373, 451, 'tokenizer.compact', 23, INK, 'mono')
    label(936, 451, f'{model_size / 2**20:.2f} MiB', 18, OCHRE, 'mono', 'rm')
    draw.line((373, 472, 936, 472), fill=EDGE)
    label(373, 498, '词表字节与偏移   ·   合并规则与哈希索引   ·   Unicode 表', 19)

    if stage == 'prepare':
        label(500, 378, '词表与索引写入紧凑文件', 20, OCHRE, anchor='mm')
    else:
        # A fixed connector represents the mapping, not an I/O operation per merge.
        x = 544
        draw.line((x, 335, x, 424), fill=GREEN, width=2)
        for y in (335, 424):
            draw.ellipse((x-3, y-3, x+3, y+3), fill=GREEN)
        label(x - 16, 378, 'mmap(PROT_READ)', 19, GREEN, 'mono', 'rm')
        label(x + 16, 378, '文件页映射至进程地址空间', 18, MUTED)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/compact-tokenize')
    args = parser.parse_args()
    steps = trace_word(WORD, args.cli)
    path = MODEL / 'tokenizer.compact'
    records = read_rules(path, steps)
    stages = [('prepare', None, 0), ('map', None, 0)]
    stages.extend(('encode', step, n) for n, step in enumerate(steps[:-1], 1))
    stages.append(('output', steps[-1], 0))
    model_size = path.stat().st_size
    frames = [render(stage, step, n, len(steps) - 1, records, model_size)
              for stage, step, n in stages]
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], loop=0,
                   duration=[2800, 2200] + [2400] * (len(steps) - 1) + [3600], optimize=True)
    print(f'{OUTPUT.relative_to(ROOT)}: {len(frames)} frames')


if __name__ == '__main__':
    main()
