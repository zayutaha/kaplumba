"""Compute required expert payload and reconcile all projection sizes with the on-disk index."""
from collections import Counter, defaultdict
import gzip
from pathlib import Path
import re

root = Path(__file__).resolve().parent
headers = root.parents[2] / "ideas-25tps/64-radical-prefill-tests/evidence/x3/raw-gguf-headers.txt"
index = Path.home() / ".kaplumba/models/splash-iq3-packed/experts.idx"
sizes = {"IQ2_S": 524800, "IQ3_XXS": 627200, "IQ3_S": 704000, "Q2_0": 460800,
         "IQ4_XS": 870400, "IQ4_NL": 921600}
active = defaultdict(set)
with gzip.open(root / "request-tiles.txt.gz", "rt") as records:
    for line in records:
        layer, _, *entries = line.split()
        active[int(layer)].update(int(entry.split(":")[0]) for entry in entries)
expected = Counter()
payload = 0
for layer, gate, up, down in re.findall(r"layer=(\d+) gate=(\w+) up=(\w+) down=(\w+)", headers.read_text()):
    for fmt in (gate, up, down):
        expected[sizes[fmt]] += 512
        payload += len(active[int(layer)]) * sizes[fmt]
actual = Counter(int(row.split()[2]) for row in index.read_text().splitlines())
if expected != actual or sum(actual.values()) != 48*512*3:
    raise ValueError("format sizes or layer counts do not match packed index")
print("Distinct routed experts:", sum(map(len, active.values())))
print("Required packed projection payload in bytes:", payload)
