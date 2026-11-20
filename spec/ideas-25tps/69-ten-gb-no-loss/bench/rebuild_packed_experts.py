#!/usr/bin/env python3
"""Rebuild splash-iq3-packed/experts.bin + experts.idx from the source GGUF shards.

No model load, no GPU, no product-code change.  The file only makes expert
reads contiguous on disk; it costs zero RAM.

Usage: python3 bench/rebuild_packed_experts.py <gguf-dir> <out-prefix>
"""
import json
import os
import struct
import sys

from gguf_expert_inventory import inventory

PAGE = 16384
EXPERTS = 512
# Per-expert projection bytes, derived from GGUF next-tensor offsets and
# confirmed against the original experts.idx (spec 69 ledger).
BYTES = {16: 524800, 17: 524800, 18: 627200, 19: 460800,
         20: 921600, 21: 704000, 22: 524800, 23: 870400, 42: 460800}
NICE = {16: 'iq2xxs', 17: 'iq2xs', 18: 'iq3xxs', 19: 'iq1s', 20: 'iq4nl',
        21: 'iq3s', 22: 'iq2s', 23: 'iq4xs', 42: 'q2_0'}


def align_up(n, a=PAGE):
    return (n + a - 1) & ~(a - 1)


def main():
    gguf_dir, prefix = sys.argv[1], sys.argv[2]
    shards = sorted(f for f in os.listdir(gguf_dir) if f.endswith('.gguf'))
    tensors = []
    for shard in shards:
        path = os.path.join(gguf_dir, shard)
        tensors.extend((shard, off, tt, name)
                       for name, dims, tt, off in inventory(path) if 'exps' in name)
    if len(tensors) != 48 * 3:
        raise SystemExit('expected 144 expert tensors, got %d' % len(tensors))
    for _, _, tt, name in tensors:
        if tt not in BYTES:
            raise SystemExit('unknown expert type %d for %s' % (tt, name))

    out_bin = prefix + '.bin'
    out_idx = prefix + '.idx'
    dst = 0
    entries = []
    for shard, off, tt, name in tensors:
        size = BYTES[tt]
        for e in range(EXPERTS):
            src = off + e * size
            entries.append((shard, src, dst, size, tt))
            dst = align_up(dst + size)
    total = dst
    print(f'{len(entries)} projections, {total/1e9:.2f} GB packed', flush=True)

    handles = {s: open(os.path.join(gguf_dir, s), 'rb') for s in shards}
    with open(out_bin, 'wb') as packed:
        for i, (shard, src, d, size, tt) in enumerate(entries):
            f = handles[shard]
            f.seek(src)
            data = f.read(size)
            if len(data) != size:
                raise SystemExit('short read at %s:%d' % (shard, src))
            packed.seek(d)
            packed.write(data)
            if (i + 1) % 8192 == 0:
                print(f'  {i+1}/{len(entries)}', flush=True)
    for f in handles.values():
        f.close()
    # The index maps the GGUF source offset to the packed offset.  Source
    # offsets are unique across the two shards for these tensors.
    with open(out_idx, 'w') as idx:
        for _, src, d, size, _ in entries:
            idx.write(f'{src} {d} {size}\n')
    print('wrote', out_bin, out_idx, flush=True)


if __name__ == '__main__':
    main()
