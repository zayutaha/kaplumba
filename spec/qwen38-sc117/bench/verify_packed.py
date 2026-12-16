#!/usr/bin/env python3
"""T5.2 verify a packed expert sidecar byte-for-byte against the source GGUF shards.

Usage: verify_packed.py <gguf-dir> <prefix> [--sample N]
Recomputes the (shard, src, dst, size) list with the spec-69 inventory, checks the .idx matches it
exactly, checks src offsets are unique across shards (the .idx has no shard column), then compares
every region (or N random regions with --sample) of <prefix>.bin with the shard bytes.
Exit 0 only if all checks pass. Prints a fingerprint line (shard name, size, mtime_ns) on success.
"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../ideas-25tps/69-ten-gb-no-loss/bench'))
from gguf_expert_inventory import inventory
import rebuild_packed_experts as rb


def expected(gguf_dir):
    shards = sorted(f for f in os.listdir(gguf_dir) if f.endswith('.gguf'))
    out, dst = [], 0
    for shard in shards:
        for name, dims, tt, off in inventory(os.path.join(gguf_dir, shard)):
            if 'exps' not in name:
                continue
            size = rb.BYTES[tt]
            for e in range(rb.EXPERTS):
                out.append((shard, off + e * size, dst, size))
                dst = rb.align_up(dst + size)
    return shards, out


def main():
    gguf_dir, prefix = sys.argv[1], sys.argv[2]
    sample = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[3] == '--sample' else None
    shards, ent = expected(gguf_dir)
    if len(ent) != 48 * 3 * 512:
        sys.exit('FAIL entry count %d' % len(ent))
    srcs = [s for _, s, _, _ in ent]
    if len(set(srcs)) != len(srcs):
        sys.exit('FAIL duplicate source offsets across shards; .idx would be ambiguous')
    idx = [tuple(map(int, l.split())) for l in open(prefix + '.idx')]
    if idx != [(s, d, n) for _, s, d, n in ent]:
        sys.exit('FAIL .idx differs from recomputed layout')
    if os.path.getsize(prefix + '.bin') < ent[-1][2] + ent[-1][3]:
        sys.exit('FAIL .bin too short')
    todo = ent if sample is None else random.Random(117).sample(ent, sample)
    hs = {s: open(os.path.join(gguf_dir, s), 'rb') for s in shards}
    with open(prefix + '.bin', 'rb') as b:
        for i, (shard, src, d, n) in enumerate(todo):
            hs[shard].seek(src); b.seek(d)
            if hs[shard].read(n) != b.read(n):
                sys.exit('FAIL bytes differ at entry %d shard %s src %d dst %d' % (i, shard, src, d))
    for s in shards:
        st = os.stat(os.path.join(gguf_dir, s))
        print('fingerprint', s, st.st_size, st.st_mtime_ns)
    print('OK %d regions compared of %d' % (len(todo), len(ent)))


if __name__ == '__main__':
    main()
