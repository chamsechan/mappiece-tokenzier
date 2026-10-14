#!/usr/bin/env python3
"""Measure compact C++ and independent HF Python/Rust in fresh processes."""
import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--repeat',type=int,default=10000)
    args=parser.parse_args()
    if args.rounds<1 or not 1<=args.repeat<=1000000:
        parser.error('rounds must be positive; repeat must be 1..1000000')
    python=ROOT/'.venv/bin/python'
    if not python.exists(): python=Path(sys.executable)
    samples={'english':('The quick brown fox jumps over the lazy dog. '*6).encode()[:256].decode(),
             'chinese':'你好世界，欢迎使用分词器。'*6+'你好世界，欢迎使用'[:7],
             'mixed':'Hello 你好 e\u0301! '*12}
    # Exact UTF-8 byte lengths make the existing 256-byte API limit explicit.
    for key,text in samples.items():
        while len(text.encode())>256:text=text[:-1]
        samples[key]=text+' '*(256-len(text.encode()))
    report={'platform':platform.platform(),'rounds':args.rounds,'repeat':args.repeat,
            'reference':'HF tokenizers 0.23.3 via Python, including Python/runtime RSS and binding overhead',
            'memory_method':'/proc/self/statm and VmHWM; before_load for HF is after tokenizers import',
            'runs':[],'summary':[]}
    for name in ['qwen3-0.6b','qwen3.5-0.8b']:
        directory=ROOT/'models'/name
        for sample,text in samples.items():
            runs=[]
            for round_index in range(args.rounds):
                run={'model':name,'sample':sample,'round':round_index+1,'input_bytes':len(text.encode())}
                for engine in (['compact','reference'] if round_index%2==0 else ['reference','compact']):
                    command=([str(ROOT/'build/compact-tokenize')] if engine=='compact' else
                             [str(python),str(ROOT/'demo/hf_reference.py')])
                    result=subprocess.check_output([*command,'--model-dir',str(directory),'--repeat',str(args.repeat)],input=text.encode())
                    run[engine]=json.loads(result)
                assert run['compact']['ids']==run['reference']['ids']
                runs.append(run);report['runs'].append(run)
            summary={'model':name,'sample':sample}
            for engine in ['compact','reference']:
                summary[engine]={'median_encode_us':statistics.median(r[engine]['timing']['mean_encode_us'] for r in runs),
                                 'median_load_ms':statistics.median(r[engine]['timing']['load_ms'] for r in runs),
                                 'max_peak_rss_kib':max(r[engine]['memory_kib']['peak_rss'] for r in runs),
                                 'median_loaded_rss_kib':statistics.median(r[engine]['memory_kib']['after_load'] for r in runs),
                                 'median_load_rss_increase_kib':statistics.median(r[engine]['memory_kib']['after_load']-r[engine]['memory_kib']['before_load'] for r in runs)}
            report['summary'].append(summary)
            print(json.dumps(summary),flush=True)
    report['vocabulary_sweep']={}
    for name in ['qwen3-0.6b','qwen3.5-0.8b']:
        report['vocabulary_sweep'][name]=json.loads(subprocess.check_output([str(ROOT/'build/tokenizer-runtime-test'),str(ROOT/'models'/name)]))
    report['acceptance']={'compact_peak_at_most_15_mib':all(s['compact']['max_peak_rss_kib']<=15360 for s in report['summary']) and all(s['peak_rss_kib']<=15360 for s in report['vocabulary_sweep'].values()),
                          'all_sample_ids_equal':True}
    (ROOT/'results/qwen-benchmark.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    assert all(report['acceptance'].values()),report['acceptance']


if __name__=='__main__':main()
