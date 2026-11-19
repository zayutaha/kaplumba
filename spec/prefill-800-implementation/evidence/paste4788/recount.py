"""Recount routed experts from the three prefill parts of the canonical request."""
import gzip
from collections import Counter
from pathlib import Path


def recount(lines):
    live = 0
    rounded = 0
    tiles = 0
    groups = Counter()
    if len(lines) != 48 * 3:
        raise ValueError("expected three chunks for each of 48 layers")
    for index, line in enumerate(lines):
        layer, part, *entries = line.split()
        layer, part = int(layer), int(part)
        if (layer, part) != divmod(index, 3):
            raise ValueError("missing, repeated or misordered layer/chunk")
        expected = 10 if layer == 47 else 10 * (1664, 1664, 1460)[part]
        observed = 0
        for entry in entries:
            expert, rows = map(int, entry.split(":"))
            if not (0 <= expert < 512 and 1 <= rows <= 32):
                raise ValueError("invalid expert or row count")
            observed += rows
            tiles += 1
            rounded += (rows + 7) // 8 * 8
            groups[layer, expert] += rows
        if observed != expected:
            raise ValueError(f"layer {layer} chunk {part}: expected {expected} routes, got {observed}")
        live += observed
    merged_tiles = sum((n + 31) // 32 for n in groups.values())
    merged_rows = sum((n + 7) // 8 * 8 for n in groups.values())
    return dict(live=live, tiles=tiles, rounded_rows=rounded,
                merged_tiles=merged_tiles, merged_rounded_rows=merged_rows)


if __name__ == "__main__":
    with gzip.open(Path(__file__).with_name("request-tiles.txt.gz"), "rt") as stream:
        print(recount(stream.readlines()))
