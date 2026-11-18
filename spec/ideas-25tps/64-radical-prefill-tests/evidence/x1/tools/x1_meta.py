from pathlib import Path
from collections import Counter
import math
from x1_assay import parse_tensors, TYPES

c = Counter(); n = Counter()
for p in sorted((Path.home()/".kaplumba/models/splash-iq3").glob("*.gguf")):
    _, _, ts = parse_tensors(p)
    for name, dims, typ, _ in ts:
        if typ in TYPES and "_exps.weight" in name:
            c[TYPES[typ][0]] += math.prod(dims) // TYPES[typ][1] * TYPES[typ][2]
            n[TYPES[typ][0]] += 1
print("files", sorted(str(p) for p in (Path.home()/".kaplumba/models/splash-iq3").glob("*.gguf")))
print("bytes", dict(c))
print("tensors", dict(n))
