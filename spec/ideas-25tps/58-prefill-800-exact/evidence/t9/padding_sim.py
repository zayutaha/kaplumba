# CPU-only: padding and item counts of the listed m32l passes under the probe's routing model
# (each row: 10 distinct experts uniform over 512). Rounding rules: base = moe_matmul_rows (8/16/32),
# tail8 = 8-row granularity (8/16/24/32). Items: one per tile, or a pair (full 32-row tile + next tile of same expert).
import numpy as np, sys
E, TOPK = 512, 10
def tiles_of(counts):
    # tile rows per expert: 32-row tiles then the remainder (expert-major, as the grouping does)
    out = []
    for c in counts:
        while c > 32: out.append((e, 32)); c -= 32
        if c: out.append((e, c))
    return out
def items_and_padding(counts, round8):
    # counts: per-expert routed rows for one tiling
    padded = lambda r: (min(32, (r + 7) // 8 * 8) if round8 else (8 if r <= 8 else 16 if r <= 16 else 32))
    live = exe = items = pairs = 0
    for c in counts:
        if c == 0: continue
        full, rem = divmod(c, 32)
        tl = [32] * full + ([rem] if rem else [])
        i = 0
        while i < len(tl):
            items += 1
            if tl[i] == 32 and i + 1 < len(tl):
                live += 64 if False else tl[i] + tl[i+1]
                exe += 32 + padded(tl[i+1]); pairs += 1; i += 2
            else:
                live += tl[i]; exe += padded(tl[i]); i += 1
    return live, exe, items, pairs
def routes(rng, rows):
    counts = np.zeros(E, dtype=np.int64)
    for _ in range(rows):
        counts[rng.choice(E, TOPK, replace=False)] += 1
    return counts
def chunk_counts(rng, sizes):
    # one tiling per chunk (routes inside a chunk); merged = one tiling over all rows
    return [routes(rng, s) for s in sizes]
configs = {
  "A today 2048/2048/692": [2048, 2048, 692],
  "B balanced 1596x3": [1596, 1596, 1596],
  "C merged 4788": [4788],
}
rng = np.random.default_rng(1)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
print("config,round8,live,exec,waste_pct,items,pairs (mean over %d routing draws)" % reps)
for name, sizes in configs.items():
    for r8 in (False, True):
        acc = np.zeros(4)
        for _ in range(reps):
            tot = np.zeros(4)
            for cnt in chunk_counts(rng, sizes):
                tot += np.array(items_and_padding(cnt, r8))
            acc += tot
        live, exe, items, pairs = acc / reps
        print(f"{name},{'tail8' if r8 else 'base'},{live:.0f},{exe:.0f},{100*(exe-live)/live:.1f},{items:.0f},{pairs:.0f}")
