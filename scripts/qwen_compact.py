#!/usr/bin/env python3
"""Compile the two pinned Qwen tokenizers into pointer-free, mmap-ready tables."""
import hashlib
import json
import struct
import urllib.request
import zlib
from pathlib import Path

MODELS = {
    'qwen3-0.6b': {'repo': 'Qwen/Qwen3-0.6B', 'revision': 'c1899de289a04d12100db370d81485cdf75e47ca', 'profile': 3,
        'sha256': {'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
                   'tokenizer_config.json': 'd5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101'}},
    'qwen3.5-0.8b': {'repo': 'Qwen/Qwen3.5-0.8B', 'revision': '2fc06364715b967f1860aea9cf38778875588b17', 'profile': 35,
        'sha256': {'tokenizer.json': '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42',
                   'tokenizer_config.json': '49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c'}},
}
UNICODE_URL = 'https://www.unicode.org/Public/9.0.0/ucd/UnicodeData.txt'
UNICODE_SHA = '68dfc414d28257b9b5d6ddbb8b466c768c00ebdf6cbf7784364a9b6cad55ee8f'
UNICODE_TABLES_SHA = '303cec58edbc70d606950757d19688c393e917c384e6d0cd369ec7f00cb921c4'
MASK = (1 << 64) - 1


def verified_download(url, path, sha):
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.download')
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            temporary.write_bytes(response.read())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Checksum mismatch: {path.name}')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def byte_alphabet():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def pair_hash(left, right):
    x = (left << 32) | right
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & MASK
    return x ^ (x >> 31)


def unicode_tables(cache):
    # The pinned HF normalizer uses unicode-normalization-alignments (Unicode 9).
    # Regex character properties are extracted from the actual pinned HF backend,
    # rather than the host Python/ICU Unicode version.
    import tokenizers
    from tokenizers import Regex, normalizers, pre_tokenizers
    if tokenizers.__version__ != '0.23.3':
        raise ValueError('Model preparation requires tokenizers==0.23.3')
    path = cache / 'UnicodeData-9.0.0.txt'
    verified_download(UNICODE_URL, path, UNICODE_SHA)
    canonical, ccc = {}, []
    nfd, nfc = normalizers.NFD(), normalizers.NFC()
    compositions = []
    for line in path.read_text().splitlines():
        f = line.split(';')
        cp = int(f[0], 16)
        if int(f[3]):
            ccc.append((cp, int(f[3])))
        if f[5] and not f[5].startswith('<'):
            pair = [int(x, 16) for x in f[5].split()]
            canonical[cp] = pair
            if len(pair) == 2 and nfc.normalize_str(''.join(map(chr, pair))) == chr(cp):
                compositions.append((*pair, cp))
    def flatten(cp):
        return [v for c in canonical.get(cp, [cp]) for v in (flatten(c) if c != cp else [c])]
    decomp, pool = [], []
    for cp in sorted(canonical):
        seq = flatten(cp)
        if ''.join(map(chr, seq)) != nfd.normalize_str(chr(cp)):
            raise ValueError('HF normalization tables differ from Unicode 9')
        decomp.append((cp, len(pool), len(seq)))
        pool.extend(seq)
    # Index == scalar value, except the surrogate gap is absent from this string.
    universe = ''.join(chr(cp) for cp in range(0x110000) if not 0xd800 <= cp <= 0xdfff)
    flags = bytearray(0x110000)
    for bit, pattern in [(1, r'\p{L}+'), (2, r'\p{M}+'), (4, r'\p{N}+'), (8, r'\s+')]:
        splitter = pre_tokenizers.Split(Regex(pattern), behavior='removed')
        start = 0
        # Returned spans are the complement of the requested property.
        for _, (lo, hi) in splitter.pre_tokenize_str(universe) + [('', (len(universe), len(universe)))]:
            for index in range(start, lo):
                cp = index if index < 0xd800 else index + 0x800
                flags[cp] |= bit
            start = hi
    ranges = []
    lo = 0
    for cp in range(1, len(flags) + 1):
        if cp == len(flags) or flags[cp] != flags[lo]:
            if flags[lo]:
                ranges.append((lo, cp - 1, flags[lo]))
            lo = cp
    return ranges, decomp, pool, ccc, sorted(compositions)


def pack_rows(rows):
    flat = [x for row in rows for x in row]
    return struct.pack(f'<{len(flat)}I', *flat)


def compile_model(directory, name, unicode_data):
    spec = MODELS[name]
    for filename, sha in spec['sha256'].items():
        if hashlib.sha256((directory / filename).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Unsupported source model: {filename}')
    data = json.loads((directory / 'tokenizer.json').read_text())
    vocab, added = data['model']['vocab'], data['added_tokens']
    alphabet = byte_alphabet()
    inverse = {c: b for b, c in alphabet.items()}
    base, total = len(vocab), len(vocab) + len(added)
    if set(vocab.values()) != set(range(base)):
        raise ValueError('Non-contiguous base IDs')
    pieces = [None] * total
    for text, token_id in vocab.items():
        pieces[token_id] = bytes(inverse[c] for c in text)
    for i, t in enumerate(added):
        if t['id'] != base + i or any(t[k] for k in ('single_word', 'lstrip', 'rstrip', 'normalized')):
            raise ValueError('Unsupported added-token configuration')
        pieces[t['id']] = t['content'].encode()
    offsets, blob = [0], bytearray()
    for piece in pieces:
        blob.extend(piece)
        offsets.append(len(blob))
    merges = []
    seen = set()
    for rule in data['model']['merges']:
        a, b = rule.split(' ') if isinstance(rule, str) else rule
        pair = (vocab[a], vocab[b])
        if pair in seen:
            raise ValueError('Duplicate merge pair')
        seen.add(pair)
        merges.append((*pair, vocab[a+b]))
    slot_count = 1
    while slot_count < len(merges) * 2:
        slot_count *= 2
    slots = [0] * slot_count
    for rank, (a, b, _) in enumerate(merges):
        pos = pair_hash(a, b) & (slot_count - 1)
        while slots[pos]:
            pos = (pos + 1) & (slot_count - 1)
        slots[pos] = rank + 1
    ranges, decomp, pool, ccc, compose = unicode_data
    sections = [pack_rows([offsets]), bytes(blob), pack_rows(merges), pack_rows([slots]),
                pack_rows([[vocab[alphabet[b]] for b in range(256)]]),
                pack_rows([(t['id'], int(t['special'])) for t in added]),
                pack_rows(ranges), pack_rows(decomp), pack_rows([pool]), pack_rows(ccc), pack_rows(compose)]
    if hashlib.sha256(b''.join(sections[6:])).hexdigest() != UNICODE_TABLES_SHA:
        raise ValueError('Unsupported HF Unicode backend: generated tables differ from the pinned reference')
    h = [0] * 64
    h[2:17] = [1, 0, 0, spec['profile'], base, total, len(merges), slot_count,
              len(blob), len(added), len(ranges), len(decomp), len(pool), len(ccc), len(compose)]
    output = bytearray(256)
    for i, section in enumerate(sections):
        output.extend(b'\0' * (-len(output) % 4))
        h[24+i] = len(output)
        output.extend(section)
    h[3], h[4] = len(output), zlib.crc32(output[256:])
    output[:256] = struct.pack('<64I', *h)
    output[:8] = b'QWTOK\r\n\0'
    dest = directory / 'tokenizer.compact'
    temporary = dest.with_suffix('.compact.tmp')
    temporary.write_bytes(output)
    temporary.replace(dest)
    result = {'file': dest.name, 'format': 'QWTOK', 'version': 1, 'bytes': len(output),
              'sha256': hashlib.sha256(output).hexdigest(),
              'sections_bytes': dict(zip(['offsets', 'raw_token_bytes', 'merges', 'merge_slots', 'byte_ids',
                                         'added_tokens', 'unicode_properties', 'decompositions', 'decomposition_pool',
                                         'combining_classes', 'compositions'], map(len, sections))),
              'unicode_tables_sha256': hashlib.sha256(b''.join(sections[6:])).hexdigest()}
    provenance = {**spec, 'compact': result, 'normalization_unicode': '9.0.0',
                  'unicode_data_sha256': UNICODE_SHA, 'reference_tokenizers': '0.23.3',
                  'note': 'Regex properties extracted from the pinned HF backend. No runtime Unicode/regex library.'}
    (directory / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'{name}: {len(output)} bytes ({len(output)/2**20:.3f} MiB)')


def prepare(names, root):
    tables = unicode_tables(root / 'unicode')
    for name in names:
        spec = MODELS[name]
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        for filename, sha in spec['sha256'].items():
            verified_download(f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}",
                              directory / filename, sha)
        compile_model(directory, name, tables)
