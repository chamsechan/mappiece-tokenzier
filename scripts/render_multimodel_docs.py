#!/usr/bin/env python3
"""Render three-model memory measurements. Optional documentation dependency only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'svg.fonttype':'path','svg.hashsalt':'compact-three-models','axes.unicode_minus':False})
qwen=json.loads((ROOT/'results/qwen-benchmark.json').read_text())
gemma=json.loads((ROOT/'results/gemma-multi-backend-runtime.json').read_text())
names=['Gemma 3 270M','Qwen3-0.6B','Qwen3.5-0.8B']
peaks=[gemma['peak_rss_kib']/1024]+[qwen['vocabulary_sweep'][n]['peak_rss_kib']/1024 for n in ['qwen3-0.6b','qwen3.5-0.8b']]
sizes=[(ROOT/'models'/d/'tokenizer.compact').stat().st_size/2**20 for d in ['', 'qwen3-0.6b','qwen3.5-0.8b']]
fig,ax=plt.subplots(figsize=(10.5,5.8),facecolor='#f8fafc')
fig.subplots_adjust(left=.20,right=.92,top=.77,bottom=.28)
ax.set_facecolor('#f8fafc')
fig.text(.06,.90,'三个模型：优化后文件与进程内存',fontsize=21,color='#172b4d',weight='bold')
fig.text(.06,.83,'相同 C++ 程序；每个进程只加载一个模型',fontsize=12,color='#536579')
for i,(size,peak) in enumerate(zip(sizes,peaks)):
    ax.barh(2-i+.17,size,height=.28,color='#91b8df',label='紧凑文件大小' if i==0 else None)
    ax.barh(2-i-.17,peak,height=.28,color='#188773',label='进程峰值 RSS' if i==0 else None)
    ax.text(size+.12,2-i+.17,f'{size:.2f}',va='center',fontsize=12,color='#172b4d')
    ax.text(peak+.12,2-i-.17,f'{peak:.2f}',va='center',fontsize=12,color='#172b4d',weight='bold')
ax.set_yticks([2,1,0],names)
ax.set_xlim(0,12)
ax.set_xlabel('MiB',color='#536579')
ax.grid(axis='x',color='#dde4ed');ax.set_axisbelow(True)
for spine in ax.spines.values():spine.set_visible(False)
ax.tick_params(axis='both',length=0)
fig.legend(loc='lower center',bbox_to_anchor=(.5,.145),ncol=2,frameon=False)
fig.text(.06,.105,'峰值包括加载校验，以及三轮完整词表的编码、解码和实例销毁。',fontsize=11,color='#536579')
fig.text(.06,.055,'Linux aarch64，Release 构建。输出长度增加时，解码内存仍会增长。',fontsize=10,color='#536579')
out=ROOT/'docs/images/three-model-memory.svg'
fig.savefig(out,metadata={'Date':None})
out.write_text('\n'.join(line.rstrip() for line in out.read_text().splitlines())+'\n')
preview=ROOT/'build/docs-preview/three-model-memory.png';preview.parent.mkdir(parents=True,exist_ok=True)
fig.savefig(preview,dpi=140)
print(out)
