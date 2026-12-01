#!/usr/bin/env python3
"""Render the Qwen3 BPE trace and the file mapping used by the C++ encoder."""
import argparse
import struct
import sys
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw, ImageFont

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


def label(draw, x, y, value, size, color=INK, family='regular', anchor='lm'):
    draw.text((x, y), str(value), font=font(size, family), fill=color, anchor=anchor)


def draw_mapping(image, fraction):
    draw = ImageDraw.Draw(image)
    x, bottom = 544, 424
    top = round(bottom - fraction * (bottom - 335))
    draw.line((x, top, x, bottom), fill=GREEN, width=2)
    for y in (top, bottom):
        draw.ellipse((x-3, y-3, x+3, y+3), fill=GREEN)


def scene(stage, step, number, count, records, model_size):
    image = Image.new('RGB', (1000, 564), PAPER)
    draw = ImageDraw.Draw(image)

    label(draw, 30, 35, 'BPE 编码与内存映射', 32, INK, 'bold')
    label(draw, 970, 37, f'Qwen3-0.6B  /  {WORD}', 20, MUTED, 'mono', 'rm')

    # The two regions in the process have different lifetimes and permissions.
    draw.rounded_rectangle((28, 72, 972, 347), radius=12, fill=WHITE, outline=LINE)
    label(draw, 50, 104, '进程内存', 24, INK, 'bold')
    phase = {'prepare': '模型未加载', 'map': '模型加载', 'encode': f'合并 {number} / {count}', 'output': '编码完成'}
    label(draw, 949, 104, phase[stage], 21, OCHRE if stage == 'prepare' else GREEN, 'bold', 'rm')
    draw.line((50, 128, 949, 128), fill=LINE)
    label(draw, 52, 151, '请求工作区', 18, MUTED, 'bold')

    if step is None:
        label(draw, 52, 204, '当前片段与候选合并队列', 27, MUTED)
        label(draw, 52, 250, '编码时按输入长度分配', 18, MUTED)
    else:
        chosen = step.chosen
        if chosen is None:
            caption = '输出 ID  ' + str(list(step.ids))
        elif step.ranks.count(step.ranks[chosen]) > 1:
            caption = '最小 rank 并列，优先合并左侧片段'
        else:
            caption = '优先合并 rank 最小的相邻片段'
        label(draw, 949, 151, caption, 18, GREEN, anchor='rm')
        label(draw, 55, 262, '候选 rank', 16, MUTED)

    draw.rounded_rectangle((43, 288, 957, 335), radius=6, fill='#edf4f1')
    label(draw, 55, 311, '只读映射区', 18, GREEN, 'bold')
    if stage == 'prepare':
        label(draw, 190, 311, '加载模型时建立', 19, MUTED)
    elif stage == 'map':
        label(draw, 190, 311, '校验文件布局与 CRC-32', 20)
    elif stage == 'output':
        label(draw, 190, 311, f'片段对 {step.ids} 无合并规则', 20)
    else:
        i = step.chosen
        rank = step.ranks[i]
        record = records[rank]
        label(draw, 190, 311, f'rank {rank}    ({record[0]}, {record[1]}) → {record[2]}', 20, INK, 'mono')
        a, b = step.pieces[i:i + 2]
        label(draw, 937, 311, f'{a} + {b} → {a}{b}', 21, GREEN, 'mono', 'rm')

    # The file is written during preparation. Its contents stay fixed throughout encoding.
    draw.rounded_rectangle((28, 410, 972, 541), radius=12, fill=DISK, outline=EDGE)
    label(draw, 50, 436, '磁盘文件', 24, INK, 'bold')
    if stage == 'prepare':
        label(draw, 53, 479, 'tokenizer.json', 19, INK, 'mono')
        label(draw, 53, 509, 'Unicode 数据', 18, MUTED)
        label(draw, 278, 471, '离线编译', 17, OCHRE, anchor='mm')
        draw.line((216, 495, 338, 495), fill=OCHRE, width=2)
        draw.polygon(((338, 495), (329, 490), (329, 500)), fill=OCHRE)
    else:
        label(draw, 53, 479, 'QWTOK v1', 20, INK, 'mono')
        label(draw, 53, 509, '运行时以只读方式打开', 18, MUTED)
    draw.rounded_rectangle((355, 424, 956, 528), radius=7, fill=WHITE, outline=EDGE, width=2)
    label(draw, 373, 451, 'tokenizer.compact', 23, INK, 'mono')
    label(draw, 936, 451, f'{model_size / 2**20:.2f} MiB', 18, OCHRE, 'mono', 'rm')
    draw.line((373, 472, 936, 472), fill=EDGE)
    label(draw, 373, 498, '词表字节与偏移   ·   合并规则与哈希索引   ·   Unicode 表', 19)

    if stage == 'prepare':
        label(draw, 500, 378, '词表与索引写入紧凑文件', 20, OCHRE, anchor='mm')
    else:
        # A fixed connector represents the mapping, not an I/O operation per merge.
        if stage != 'map':
            draw_mapping(image, 1)
        label(draw, 528, 378, 'mmap(PROT_READ)', 19, GREEN, 'mono', 'rm')
        label(draw, 560, 378, '文件页映射至进程地址空间', 18, MUTED)
    return image


def tiles(image, step, active=()):
    """Paint tokens at fixed input-byte coordinates. Active labels are animated separately."""
    draw = ImageDraw.Draw(image)
    left = 52
    for i, (piece, token_id) in enumerate(zip(step.pieces, step.ids)):
        right = left + 128 * len(piece)
        selected = i in active
        draw.rounded_rectangle((left + 3, 173, right - 3, 237), radius=7,
                               fill=MINT if selected else PAPER,
                               outline=GREEN if selected else LINE, width=2 if selected else 1)
        if not selected:
            label(draw, (left + right) / 2, 193, piece, 26, INK, 'mono', 'mm')
            label(draw, (left + right) / 2, 221, token_id, 17, MUTED, 'mono', 'mm')
        left = right


def boundaries(step, chosen=None):
    x = 52
    result = {}
    for i, rank in enumerate(step.ranks):
        x += 128 * len(step.pieces[i])
        result[x] = (rank if rank is not None else '×', GREEN if i == chosen else MUTED)
    return result


def draw_ranks(image, ranks):
    draw = ImageDraw.Draw(image)
    for x, (value, color) in ranks.items():
        draw.line((x, 240, x, 248), fill=color, width=2)
        label(draw, x, 262, value, 18, color, 'mono', 'mm')


def smooth(t):
    return t * t * (3 - 2 * t)


def ink_opacity(color, background, opacity):
    return tuple(round(b + (c - b) * opacity)
                 for c, b in zip(ImageColor.getrgb(color), ImageColor.getrgb(background)))


def merge_frames(base, step, following):
    """Keep the rule in view as the two labels converge and their IDs become one."""
    i = step.chosen
    left, right = step.pieces[i:i + 2]
    before, after = base.copy(), base.copy()
    tiles(before, step, (i, i + 1))
    tiles(after, following, (i,))
    old_ranks = boundaries(step, i)
    new_ranks = boundaries(following)
    shared_ranks = {x: v for x, v in old_ranks.items() if new_ranks.get(x) == v}
    # Replaced rank labels fade through a clear boundary, never over one another.
    draw_ranks(before, shared_ranks)
    draw_ranks(after, shared_ranks)
    old_edges, new_edges = before.copy(), after.copy()
    draw_ranks(old_edges, old_ranks)
    draw_ranks(new_edges, new_ranks)
    rank_box = (48, 239, 952, 278)
    old_strip, blank_strip, new_strip = [im.crop(rank_box) for im in (old_edges, before, new_edges)]
    caption_box = (390, 130, 954, 171)
    old_caption = before.crop(caption_box)
    blank_caption = Image.new('RGB', old_caption.size, WHITE)
    new_caption = blank_caption.copy()
    label(ImageDraw.Draw(new_caption), 949 - caption_box[0], 151 - caption_box[1],
          f'合并结果  {left + right}  ·  ID {following.ids[i]}', 18, GREEN, anchor='rm')

    start = 52 + 128 * sum(map(len, step.pieces[:i]))
    seam = start + 128 * len(left)
    end = seam + 128 * len(right)
    center = (start + end) / 2
    # Place the final glyphs on the same baseline as the single merged string.
    face = font(26, 'mono')
    starts = ((start + seam) / 2, (seam + end) / 2)
    ends = (center - face.getlength(right) / 2, center + face.getlength(left) / 2)
    for frame in range(15):
        p = smooth(frame / 14)
        image = Image.blend(before, after, p)
        if p < 0.5:
            strip = Image.blend(old_strip, blank_strip, 2 * p)
            caption = Image.blend(old_caption, blank_caption, 2 * p)
        else:
            strip = Image.blend(blank_strip, new_strip, 2 * p - 1)
            caption = Image.blend(blank_caption, new_caption, 2 * p - 1)
        image.paste(strip, rank_box)
        image.paste(caption, caption_box)
        draw = ImageDraw.Draw(image)
        if frame == 14:
            label(draw, center, 193, left + right, 26, INK, 'mono', 'mm')
        else:
            for piece, origin, target in zip((left, right), starts, ends):
                label(draw, origin + (target - origin) * p, 193, piece, 26, INK, 'mono', 'mm')
        if p < 0.4:
            color = ink_opacity(MUTED, MINT, 1 - p / 0.4)
            for origin, token_id in zip(starts, step.ids[i:i + 2]):
                label(draw, origin, 221, token_id, 17, color, 'mono', 'mm')
        elif p > 0.55:
            color = ink_opacity(MUTED, MINT, (p - 0.55) / 0.45)
            label(draw, center, 221, following.ids[i], 17, color, 'mono', 'mm')
        yield image


def dissolve(start, end, intervals):
    for n in range(1, intervals):
        yield Image.blend(start, end, smooth(n / intervals)), 50


def timeline(prepare, loading, merges, output):
    yield prepare, 1600
    for n in range(1, 13):
        p = smooth(n / 12)
        mapped = Image.blend(prepare, loading, p)
        draw_mapping(mapped, p)
        yield mapped, 50 if n < 12 else 950
    previous = mapped
    for number, (base, step, following) in enumerate(merges, 1):
        motion = merge_frames(base, step, following)
        selected = next(motion)
        yield from dissolve(previous, selected, 7)
        yield selected, 1300 if number == 1 else 950
        for frame in motion:
            yield frame, 50
        yield frame, 650
        previous = frame
    yield from dissolve(previous, output, 7)
    yield output, 2300
    yield from dissolve(output, prepare, 10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, default=ROOT / 'build/compact-tokenize')
    args = parser.parse_args()
    steps = trace_word(WORD, args.cli)
    path = MODEL / 'tokenizer.compact'
    records = read_rules(path, steps)
    settings = (len(steps) - 1, records, path.stat().st_size)
    prepare = scene('prepare', None, 0, *settings)
    loading = scene('map', None, 0, *settings)
    output = scene('output', steps[-1], 0, *settings)
    tiles(output, steps[-1])
    draw_ranks(output, boundaries(steps[-1]))
    merges = [(scene('encode', step, n, *settings), step, following)
              for n, (step, following) in enumerate(zip(steps, steps[1:]), 1)]
    # One palette keeps static type and panels identical across GIF delta frames.
    samples = Image.new('RGB', (500, 3 * 282))
    for i, sample in enumerate((prepare, output, next(merge_frames(*merges[0])))):
        samples.paste(sample.resize((500, 282), Image.Resampling.BOX), (0, i * 282))
    palette = samples.quantize(colors=255)  # Leave one entry for transparent delta pixels.
    frames, durations = [], []
    for frame, duration in timeline(prepare, loading, merges, output):
        frames.append(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        durations.append(duration)
    frames[0].save(OUTPUT, save_all=True, append_images=frames[1:], loop=0,
                   duration=durations, disposal=1, palette=palette.getpalette(), optimize=True)
    print(f'{OUTPUT.relative_to(ROOT)}: {len(frames)} source frames, {sum(durations) / 1000:.2f} s')


if __name__ == '__main__':
    main()
