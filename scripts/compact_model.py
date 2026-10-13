#!/usr/bin/env python3
"""Offline compiler for the pinned Gemma model. See docs/compact-format.md."""
import hashlib
import json
import struct
import zlib
from pathlib import Path
from sentencepiece import sentencepiece_model_pb2

SLOTS = 524288
MASK64 = (1 << 64) - 1


def hash_piece(piece):
    h = 14695981039346656037
    for byte in piece:
        h = ((h ^ byte) * 1099511628211) & MASK64
    return h


def compile_model(directory):
    # Do not silently compile another model with different normalization rules.
    from prepare_models import EXPECTED
    for name, sha in EXPECTED.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Unsupported source model: {name}')
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString((directory / 'tokenizer.model').read_bytes())
    data = json.loads((directory / 'tokenizer.json').read_text())
    expected_decoder = {'type': 'Sequence', 'decoders': [
        {'type': 'Replace', 'pattern': {'String': '▁'}, 'content': ' '},
        {'type': 'ByteFallback'}, {'type': 'Fuse'}]}
    special_ids = {t['id'] for t in data['added_tokens'] if t['special']}
    if (data['decoder'] != expected_decoder or
            special_ids != {0, 1, 2, 3, 4, 105, 106, 255999, 256000, 262144}):
        raise ValueError('Unsupported decoder or special-token IDs')
    norm, trainer = proto.normalizer_spec, proto.trainer_spec
    if (trainer.model_type != 2 or not trainer.byte_fallback or
            trainer.bos_id != 2 or trainer.unk_id != 3 or
            norm.name != 'identity' or norm.precompiled_charsmap or
            norm.add_dummy_prefix or norm.remove_extra_whitespaces or
            not norm.escape_whitespaces or proto.HasField('denormalizer_spec') or
            len(proto.pieces) != 262144):
        raise ValueError('Unsupported SentencePiece rules')
    pieces = [p.piece.encode('utf-8') for p in proto.pieces]
    scores = [p.score for p in proto.pieces]
    types = [p.type for p in proto.pieces]
    if any(t not in (1, 2, 3, 4, 6) for t in types):
        raise ValueError('Unsupported piece type (including UNUSED resegmentation)')
    added = data['added_tokens']
    if len(added) != 6415 or data['model']['type'] != 'BPE':
        raise ValueError('Unsupported added-token table')
    # A shared trie has distinct terminals for raw added-token matching and
    # SentencePiece user-defined matching AFTER whitespace normalization.
    children, terminals = [{}], [[0, 0]]

    def insert(token, token_id, which):
        node = 0
        for byte in token:
            if byte not in children[node]:
                children[node][byte] = len(children)
                children.append({})
                terminals.append([0, 0])
            node = children[node][byte]
        if terminals[node][which]:
            raise ValueError('Duplicate trie terminal')
        terminals[node][which] = token_id + 1

    seen_ids = set()
    for token in added:
        if any(token[k] for k in ('single_word', 'lstrip', 'rstrip', 'normalized')):
            raise ValueError('Unsupported added-token matching rule')
        token_id, text = token['id'], token['content'].encode('utf-8')
        if token_id in seen_ids or not text:
            raise ValueError('Duplicate/empty added token')
        seen_ids.add(token_id)
        if token_id < len(pieces):
            if pieces[token_id] != text:
                raise ValueError('Added token disagrees with vocabulary')
        elif token_id == len(pieces):
            pieces.append(text)
            scores.append(0.0)
            types.append(0)  # Added-only; never eligible for ordinary BPE.
        else:
            raise ValueError('Non-contiguous added token ID')
        insert(text, token_id, 0)
    for token_id, piece_type in enumerate(types):
        if piece_type == 4:
            if token_id not in seen_ids:
                raise ValueError('User-defined symbol missing from added tokens')
            insert(pieces[token_id], token_id, 1)
    if len(pieces) != 262145 or pieces[-1] != b'<image_soft_token>':
        raise ValueError('Unexpected vocabulary extension')
    offsets, blob = [0], bytearray()
    for piece in pieces:
        blob.extend(piece)
        offsets.append(len(blob))
    slots = [0] * SLOTS
    for token_id, piece in enumerate(pieces):
        pos = hash_piece(piece) & (SLOTS - 1)
        while slots[pos]:
            pos = (pos + 1) & (SLOTS - 1)
        slots[pos] = token_id + 1
    nodes, edges = [], []
    for child, terminal in zip(children, terminals):
        nodes.extend([len(edges) // 2, len(child), *terminal])
        for byte, target in sorted(child.items()):
            edges.extend([byte, target])
    output = bytearray(128)
    header = [0] * 32
    header[2:10] = [1, 0, 0, 262144, len(pieces), SLOTS, len(children), len(edges) // 2]
    sections = [struct.pack(f'<{len(offsets)}I', *offsets),
                struct.pack(f'<{len(scores)}f', *scores), bytes(types),
                struct.pack(f'<{len(slots)}I', *slots),
                struct.pack(f'<{len(nodes)}I', *nodes),
                struct.pack(f'<{len(edges)}I', *edges), blob]
    for index, section in enumerate(sections, 10):
        output.extend(b'\0' * (-len(output) % 4))
        header[index] = len(output)
        output.extend(section)
    header[3] = len(output)
    header[4] = zlib.crc32(output[128:])
    header[17:20] = [len(blob), 2, 3]
    output[:128] = struct.pack('<32I', *header)
    output[:8] = b'G3TOK\r\n\0'
    path = directory / 'tokenizer.compact'
    temporary = path.with_suffix('.compact.tmp')
    temporary.write_bytes(output)
    temporary.replace(path)
    print(f'Prepared {path.name}: {len(output)} bytes ({len(output)/2**20:.3f} MiB)')
    return {'file': path.name, 'format_version': 1, 'bytes': len(output),
            'sha256': hashlib.sha256(output).hexdigest()}


if __name__ == '__main__':
    compile_model(Path(__file__).resolve().parents[1] / 'models')
