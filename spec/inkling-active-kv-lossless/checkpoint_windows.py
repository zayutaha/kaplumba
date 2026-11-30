"""Audit publicly generated persistent V1 Inkling records. Outputs counts only."""
import json
from pathlib import Path
import struct
import sys

from probe_splash_slots import crc


def records(path, expected_label):
    blob = path.read_bytes()
    magic, version, label_bytes, stride = struct.unpack_from('<8sIIQ', blob)
    if magic != b'SPLASHSF' or version != 1 or label_bytes != expected_label:
        raise ValueError('unexpected persistent-cache record format')
    size = (16 + label_bytes + 4 + 63) // 64 * 64
    for offset in range(4096, len(blob) - size + 1, size):
        record = blob[offset:offset + size]
        magic, checksum, length = struct.unpack_from('<IIQ', record)
        if not magic:
            continue
        if magic != 0x53524543 or crc(record[:16+label_bytes]) != struct.unpack_from('<I', record, 16+label_bytes)[0]:
            raise ValueError('unrecognized or damaged slot record')
        yield record[16:16+label_bytes], (offset-4096)//size*stride, length, checksum


def windows(folder):
    blocks = {}
    for label, off, length, checksum in records(folder/'kv.records',169):
        node, parent = struct.unpack_from('<QQ',label)
        blocks[node] = parent, off, length, checksum
    saved = {}
    for label, _, _, _ in records(folder/'state.records',24):
        node, _, tokens, _ = struct.unpack('<QQII',label)
        tail = []
        while node and len(tail)<32:
            parent, off, length, checksum = blocks[node]
            if length != 6<<20:
                raise ValueError('resume window is missing a full page')
            tail.append((off, checksum))
            node=parent
        saved[tokens]=tail
    return saved, blocks


if __name__=='__main__':
    windows_by_token, blocks = windows(Path(sys.argv[1]))
    full = {off for _, off, size, _ in blocks.values() if size==6<<20}
    union = {off for tail in windows_by_token.values() for off,_ in tail}
    print(json.dumps({'resume_points': {k:len(v) for k,v in sorted(windows_by_token.items())},
                      'full_disk_pages': len(full), 'full_pages_in_saved_windows':len(union & full),
                      'full_pages_outside_windows':len(full-union)}))
