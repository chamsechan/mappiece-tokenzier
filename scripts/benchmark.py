#!/usr/bin/env python3
"""Measure the standalone C++ process. Python is only the launcher."""
import json
import platform
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[1]
phrase='The quick brown fox jumps over the lazy dog. '
samples={
    'english_256_bytes': (phrase*6)[:256],
    'chinese_256_bytes': '你'*85+'a',
    'mixed_256_bytes': ('你好 Gemma! '*20).encode()[:252].decode()+'test',
}
report={'platform': platform.platform(), 'architecture': platform.machine(),
        'compiler': subprocess.check_output(['c++','--version'],text=True).splitlines()[0],
        'sentencepiece_version': subprocess.check_output(['pkg-config','--modversion','sentencepiece'],text=True).strip(),
        'build': 'Release', 'units': 'KiB (1024 bytes)', 'runs': []}
for name,text in samples.items():
    assert len(text.encode())==256,(name,len(text.encode()))
    run=subprocess.run([str(root/'build/gemma-tokenize'),'--model-dir',str(root/'models'),'--repeat','10000'],input=text.encode(),capture_output=True,check=True)
    data=json.loads(run.stdout)
    report['runs'].append({'sample':name,'input':text,**data})
    print(name, json.dumps(data['memory_kib']),json.dumps(data['timing']))
(root/'results').mkdir(exist_ok=True)
(root/'results/benchmark.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
