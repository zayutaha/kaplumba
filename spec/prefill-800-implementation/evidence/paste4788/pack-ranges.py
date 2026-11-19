"""Convert a time-windowed packed-file trace to an optimistic sorted replay."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
run = json.loads((root / "ranges-run/result.json").read_text())
reads = []
for line in (root / "readranges").read_text().splitlines():
    timestamp, offset, size = map(int, line.split())
    if run["start_us"] <= timestamp <= run["first_us"]:
        reads.append((offset, offset + size))
if not reads:
    raise ValueError("no reads in first-token window")
ranges = []
for start, end in sorted(reads):
    if ranges and start <= ranges[-1][1]:
        ranges[-1][1] = max(ranges[-1][1], end)
    else:
        ranges.append([start, end])
stats = dict(reads=len(reads), issued_bytes=sum(b-a for a,b in reads),
             distinct_bytes=sum(b-a for a,b in ranges))
# Zero gap omits all duplicate bytes. Bridging small gaps exchanges bytes for fewer IOs.
for gap in (0, 65536):
    spans = []
    for start, end in ranges:
        if spans and start - spans[-1][1] <= gap:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    pieces = []
    for start, end in spans:
        while start < end:
            size = min(end-start, 4*1024*1024)
            pieces.append((start,size))
            start += size
    (root / f"ranges-{gap}").write_text("".join(f"{at} {n}\n" for at,n in pieces))
    stats[f"replay_bytes_{gap}"] = sum(n for _,n in pieces)
print(json.dumps(stats))
