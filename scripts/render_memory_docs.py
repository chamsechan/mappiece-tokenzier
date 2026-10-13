#!/usr/bin/env python3
"""Render README figures from measured RSS and the actual compact model layout.

Optional documentation tool: requires matplotlib and a Noto Sans CJK font.
It is not required for model preparation, tests, builds, or production use.
"""
import json
import struct
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/images'
PREVIEW = ROOT / 'build/docs-preview'
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if Path(FONT).exists():
    font_manager.fontManager.addfont(FONT)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=FONT).get_name()
else:
    plt.rcParams['font.family'] = ['Noto Sans CJK SC', 'sans-serif']
plt.rcParams.update({'svg.fonttype': 'path', 'svg.hashsalt': 'gemma-memory-docs',
                     'font.size': 12, 'axes.unicode_minus': False, 'figure.facecolor': '#f8fafc'})
INK, MUTED, BLUE, GREEN = '#172b4d', '#536579', '#4774bd', '#188773'
report = json.loads((ROOT / 'results/benchmark.json').read_text())
old = max(x['reference']['max_peak_rss_kib'] for x in report['summary'])/1024
new = max(x['compact']['max_peak_rss_kib'] for x in report['summary'])/1024
raw = (ROOT / 'models/tokenizer.compact').read_bytes()
h = struct.unpack_from('<32I', raw)
parts = [('词表文本', h[17], '#4774bd'), ('ID → 文本偏移', (h[6]+1)*4, '#7898cf'),
         ('BPE 分数', h[6]*4, '#df9c41'), ('token 类型', h[6], '#e6bd80'),
         ('文本 → ID 哈希槽', h[7]*4, '#188773'), ('匹配树节点和边', h[8]*16+h[9]*8, '#63b8a8')]
overhead = len(raw)-sum(size for _, size, _ in parts)
assert overhead == 131

fig = plt.figure(figsize=(12, 8.4))
fig.text(.07, .935, '内存收益：同机实测与文件结构', fontsize=23, color=INK, weight='bold')
fig.text(.07, .891, '图 A｜进程峰值 RSS：三个 256 字节样本、各五轮中的最大值', fontsize=13, color=MUTED)
ax = fig.add_axes([.20, .61, .71, .22], facecolor='#f8fafc')
ax.barh([1, 0], [old, new], color=[BLUE, GREEN], height=.48)
ax.set_yticks([1, 0], ['原版路径', '优化版'])
ax.set_xlim(0, 63)
ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
ax.set_xlabel('MiB（整个进程，包含加载阶段）', color=MUTED)
ax.xaxis.grid(True, color='#dce3ed', linewidth=.7)
ax.set_axisbelow(True)
for spine in ax.spines.values(): spine.set_visible(False)
ax.tick_params(axis='both', length=0, colors=MUTED)
for y, v in [(1, old), (0, new)]:
    ax.text(v+.9, y, f'{v:.2f}', va='center', fontsize=16, weight='bold', color=INK)
fig.text(.61, .655, f'下降 {(1-new/old)*100:.1f}%', fontsize=22, color=GREEN, weight='bold')
fig.text(.07, .49, f'图 B｜紧凑文件：{len(raw):,} 字节 = {len(raw)/2**20:.3f} MiB', fontsize=16, color=INK, weight='bold')
ax2 = fig.add_axes([.07, .35, .86, .085], facecolor='#f8fafc')
left = 0
for name, size, color in parts:
    ax2.barh([0], [size/2**20], left=left, color=color, height=.7)
    left += size/2**20
ax2.set_xlim(0, len(raw)/2**20)
ax2.set_ylim(-.55, .55)
ax2.axis('off')
for i, (name, size, color) in enumerate(parts):
    x, y = .075 + (i % 3)*.30, .305-(i//3)*.055
    fig.text(x, y, '■', color=color, fontsize=16)
    fig.text(x+.025, y, f'{name}  {size/2**20:.3f} MiB', color=INK, fontsize=11)
fig.text(.07, .178, '另含文件头与对齐填充 131 字节。图 B 表示文件布局，不是堆分配统计。', fontsize=11, color=MUTED)
fig.text(.07, .135, '加载时的 CRC 校验访问全部映射页；RSS 收益不依赖延迟访问词表。', fontsize=11, color=MUTED)
fig.text(.07, .088, '数据：results/benchmark.json 与 models/tokenizer.compact。Linux aarch64，Release 构建。', fontsize=10, color=MUTED)
fig.savefig(OUT/'memory-comparison.svg', metadata={'Date': None})
fig.savefig(PREVIEW/'memory-comparison.png', dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(14, 8.6))
fig.subplots_adjust(left=.02, right=.98, bottom=.03, top=.97)
ax.set_xlim(0, 14); ax.set_ylim(0, 8.6); ax.axis('off')
ax.text(.35, 8.1, '相同词表和 ID，不同的运行时表示', fontsize=23, weight='bold', color=INK)
ax.text(.35, 7.64, '原版路径在运行时展开模型；优化版在离线阶段生成可直接读取的结构。', fontsize=13, color=MUTED)


def box(x, y, w, height, title, body, color):
    ax.add_patch(FancyBboxPatch((x,y), w,height, boxstyle='round,pad=0.12,rounding_size=0.12',
                               linewidth=1.4, edgecolor=color, facecolor='white'))
    ax.text(x+.18,y+height-.35,title,fontsize=14,weight='bold',color=color,va='top')
    ax.text(x+.18,y+height-.9,body,fontsize=11.4,color=INK,va='top',linespacing=1.7)


def arrow(x, y, xx, yy, color=MUTED):
    ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=17,linewidth=1.6,color=color))

ax.text(.35,7.05,'原版运行时',color=BLUE,fontsize=15,weight='bold')
box(.45,4.9,3.1,1.85,'原始文件','tokenizer.model\nadded_tokens.hex',BLUE)
box(4.25,4.9,4.75,1.85,'加载后创建内存结构','Protobuf 对象与字符串元数据\n词表哈希索引、前缀匹配结构\n封装层 std::map 匹配树',BLUE)
box(9.7,4.9,3.75,1.85,'库与封装层执行分词','SentencePiece BPE\n原版词表查询与解码',BLUE)
arrow(3.67,5.8,4.12,5.8); arrow(9.12,5.8,9.57,5.8)
ax.text(.35,4.32,'优化版：先离线准备，再启动程序',color=GREEN,fontsize=15,weight='bold')
box(.45,1.95,3.1,2.05,'离线生成紧凑文件','连续字符串池与偏移数组\n原始分数、类型、哈希槽\n连续匹配树节点与边',GREEN)
box(4.25,1.95,4.75,2.05,'运行时读取现有结构','只读 mmap 映射\n完整校验；不重建词表索引\n少量对象状态与有界编码缓冲',GREEN)
box(9.7,1.95,3.75,2.05,'专用编码与解码','BPE 查询连续数据\n解码直接读取词表文本\n输出缓冲随结果长度增长',GREEN)
arrow(3.67,2.98,4.12,2.98); arrow(9.12,2.98,9.57,2.98)
ax.text(.55,1.13,'主要收益',fontsize=15,color=INK,weight='bold')
ax.text(2.05,1.13,'减少逐项对象、通用容器元数据和小块分配；避免运行时建立索引。',fontsize=12,color=INK)
ax.text(.55,.57,'结构说明不表示原版各项的精确内存占比。原版哈希键可以引用词表文本，并非完整复制全部文本。',fontsize=10.5,color=MUTED)
fig.savefig(OUT/'memory-flow.svg', metadata={'Date': None})
fig.savefig(PREVIEW/'memory-flow.png', dpi=130)
plt.close(fig)
for svg in OUT.glob('memory-*.svg'):
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
print(f'Generated two SVG figures in {OUT}; PNG previews in {PREVIEW}')
