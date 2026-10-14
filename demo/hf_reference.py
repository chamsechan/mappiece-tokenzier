#!/usr/bin/env python3
"""Independent official HF tokenizer baseline; no compact model or C++ backend."""
import argparse
import json
import os
import sys
import time


def rss():
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1])*os.sysconf('SC_PAGESIZE')//1024


def peak():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    raise RuntimeError('Cannot read VmHWM')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',required=True)
    inputs=parser.add_mutually_exclusive_group()
    inputs.add_argument('--text')
    inputs.add_argument('--decode')
    parser.add_argument('--no-bos',action='store_true')
    parser.add_argument('--keep-special-tokens',action='store_true')
    parser.add_argument('--repeat',type=int,default=1)
    args=parser.parse_args()
    if not 1<=args.repeat<=1000000:
        parser.error('--repeat must be 1..1000000')
    if args.keep_special_tokens and args.decode is None:
        parser.error('--keep-special-tokens requires --decode')
    if args.decode is not None and args.no_bos:
        parser.error('--no-bos applies to encoding')
    before_import=rss()
    from tokenizers import Tokenizer
    before_load=rss()
    started=time.perf_counter()
    tokenizer=Tokenizer.from_file(args.model_dir+'/tokenizer.json')
    load_ms=(time.perf_counter()-started)*1000
    loaded=rss()
    operation='encode' if args.decode is None else 'decode'
    if args.decode is None:
        raw=args.text.encode() if args.text is not None else sys.stdin.buffer.read(257)
        if len(raw)>256:
            raise ValueError('input exceeds 256 bytes')
        text=raw.decode('utf-8')
        call=lambda: tokenizer.encode(text,add_special_tokens=not args.no_bos).ids
    else:
        wire=args.decode.replace(',',' ')
        ids=[int(x) for x in wire.split()]
        if any(tokenizer.id_to_token(i) is None for i in ids):
            raise ValueError('invalid token ID')
        call=lambda: tokenizer.decode(ids,skip_special_tokens=not args.keep_special_tokens)
    started=time.perf_counter()
    value=call()
    first_us=(time.perf_counter()-started)*1e6
    first=rss()
    started=time.perf_counter()
    for _ in range(args.repeat):
        value=call()
    mean_us=(time.perf_counter()-started)*1e6/args.repeat
    after,high=rss(),peak()
    report={'implementation':'huggingface_tokenizers_python',
            'memory_kib':{'before_import':before_import,'before_load':before_load,'after_load':loaded,
                          'after_first_'+operation:first,'after_repeated_'+operation:after,'peak_rss':high},
            'timing':{'load_ms':load_ms,'first_'+operation+'_us':first_us,'repeat':args.repeat,'mean_'+operation+'_us':mean_us}}
    if operation=='encode':
        report.update(input_bytes=len(raw),ids=value,tokens=[tokenizer.id_to_token(i) for i in value],token_count=len(value))
    else:
        report.update(text=value,output_bytes=len(value.encode()),token_count=len(ids),skip_special_tokens=not args.keep_special_tokens)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError) as error:
        print('error: '+str(error),file=sys.stderr)
        raise SystemExit(1)
