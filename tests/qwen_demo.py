#!/usr/bin/env python3
"""Check Qwen's independent JSON-only reference and multi-model comparison entry."""
import json
import subprocess
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
for name in ['qwen3-0.6b','qwen3.5-0.8b']:
    directory=ROOT/'models'/name
    with tempfile.TemporaryDirectory(prefix='qwen-reference-') as tmp:
        isolated=Path(tmp)
        (isolated/'tokenizer.json').symlink_to(directory/'tokenizer.json')
        reference=json.loads(subprocess.check_output([str(ROOT/'.venv/bin/python'),str(ROOT/'demo/hf_reference.py'),
                             '--model-dir',str(isolated),'--text','你好 e\u0301']))
        compact=json.loads(subprocess.check_output([str(ROOT/'build/compact-tokenize'),'--model-dir',str(directory),
                                                   '--text','你好 e\u0301']))
        assert reference['ids']==compact['ids']
        for flags in [('--text',''),('--text','<|im_start|><think>é\u0301','--keep-special-tokens'),
                      ('--decode','64,187,65'),('--decode','')]:
            output=isolated/'report.json'
            result=subprocess.run(['python3',str(ROOT/'demo/compare.py'),'--model-dir',str(directory),
                                   '--repeat','1','--output',str(output),*flags],capture_output=True)
            assert result.returncode==0,result.stderr
            report=json.loads(output.read_text())
            assert report['reference_kind']=='huggingface_tokenizers_python'
            assert report['encode_equal'] is not False and report['decode_equal']
            assert 'before_import' in report['decode']['reference']['memory_kib']
        bad=subprocess.run(['python3',str(ROOT/'demo/compare.py'),'--model-dir',str(directory),
                            '--include-native'],capture_output=True)
        assert bad.returncode!=0 and b'only available for Gemma' in bad.stderr
    print(f'PASS {name}: JSON-only HF reference, comparison modes and reference labeling',flush=True)
