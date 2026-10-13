#!/usr/bin/env python3
"""Loader errors, including structurally invalid files with valid CRCs."""
import argparse
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--build-dir', type=Path, default=ROOT / 'build')
args = parser.parse_args()
original = (ROOT / 'models/tokenizer.compact').read_bytes()
header = struct.unpack_from('<32I', original)


def patch(offset, value, checksum=False):
    data = bytearray(original)
    struct.pack_into('<I', data, offset, value)
    if checksum:
        struct.pack_into('<I', data, 16, zlib.crc32(data[128:]))
    return data


cases = {
    'missing': None,
    'empty': b'',
    'short_header': original[:127],
    'truncated': original[:-1],
    'extra_bytes': original + b'\0',
    'bad_magic': b'INVALID!' + original[8:],
    'bad_version': patch(8, 2),
    'bad_size': patch(12, 0xffffffff),
    'bad_crc': patch(16, 0),
    'bad_vocab_count': patch(24, 1),
    'bad_node_count': patch(32, 0xffffffff),
    'bad_section': patch(40, 0xfffffffc),
    'bad_reserved_header': patch(80, 1),
    'bad_offset': patch(header[10] + 4, 0xffffffff, True),
    'empty_piece': patch(header[10] + 4, 0, True),
    'nan_score': patch(header[11], 0x7fc00000, True),
    'bad_type': patch(header[12], 0xffffffff, True),
    'bad_hash_id': patch(header[13], 262146, True),
    'bad_node_edges': patch(header[14], 0xffffffff, True),
    'bad_node_id': patch(header[14] + 8, 262146, True),
    'bad_user_id': patch(header[14] + 12, 1, True),
    'bad_edge_label': patch(header[15], 256, True),
    'cyclic_edge': patch(header[15] + 4, 0, True),
    'edge_out_of_bounds': patch(header[15] + 4, header[8], True),
}
with tempfile.TemporaryDirectory(prefix='gemma-corrupt-') as directory:
    path = Path(directory) / 'tokenizer.compact'
    for name, data in cases.items():
        if data is not None:
            path.write_bytes(data)
        result = subprocess.run([str(args.build_dir / 'gemma-tokenize'), '--model-dir', directory,
                                 '--text', 'hello'], capture_output=True, timeout=10)
        assert result.returncode == 1 and not result.stdout and b'error:' in result.stderr, (name, result)
        assert b'Sanitizer' not in result.stderr and b'runtime error:' not in result.stderr, (name, result.stderr)
print(f'PASS: {len(cases)} missing/corrupt/unsupported compact models rejected')
