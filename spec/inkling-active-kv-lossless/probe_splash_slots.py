"""Sample BF16 global-attention pages from a public-input Splash diagnostic run."""
import argparse
import importlib
import json
from pathlib import Path
import struct
import sys


def crc_table():
    table = []
    for i in range(256):
        for _ in range(8):
            i = (i >> 1) ^ (0x82F63B78 if i & 1 else 0)
        table.append(i)
    return table


TABLE = crc_table()


def crc(data):
    value = 0xffffffff
    for b in data:
        value = TABLE[(value ^ b) & 255] ^ (value >> 8)
    return value ^ 0xffffffff


def slim_pages(folder, count):
    records = (folder / 'kv.records').read_bytes()
    magic, version, label_size, stride = struct.unpack_from('<8sIIQ', records)
    if (magic, version, stride) != (b'SPLASHSF', 1, 6 << 20):
        raise ValueError('requires the Inkling V1 BF16 KV slot layout')
    size = ((16 + label_size + 4 + 63) // 64) * 64
    slots = []
    for start in range(4096, len(records) - size + 1, size):
        record = records[start:start + size]
        tag, checksum, length = struct.unpack_from('<IIQ', record)
        if tag == 0x53524543 and length == 1 << 20 and crc(record[:16 + label_size]) == struct.unpack_from('<I', record, 16 + label_size)[0]:
            slots.append(((start - 4096) // size, checksum))
    if len(slots) < count:
        raise ValueError(f'only {len(slots)} eligible slim slots')
    with (folder / 'kv.slots').open('rb') as f:
        for i in range(count):
            idx, checksum = slots[i * (len(slots) - 1) // max(1, count - 1)]
            f.seek(idx * stride)
            page = f.read(1 << 20)
            if crc(page) != checksum:
                raise ValueError(f'payload changed for slot {idx}; rerun on a stable snapshot')
            yield page


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('codec_directory', type=Path)
    parser.add_argument('--pages', type=int, default=12)
    parser.add_argument("--block-words", type=int, default=1024)
    args = parser.parse_args()
    sys.path.insert(0, str(args.codec_directory.resolve()))
    codec = importlib.import_module('codec')
    result = {k: [0, 0] for k in ('K', 'V')}
    for page in slim_pages(args.folder, args.pages):
        for i in range(16):
            tensor = page[i * 65536:(i + 1) * 65536]
            packed, _ = codec.encode(tensor, args.block_words)
            if codec.decode(packed) != tensor:
                raise ValueError('restored bytes differ')
            row = result[('K', 'V')[i % 2]]
            row[0] += len(tensor)
            row[1] += len(packed)
    print(json.dumps(result))
