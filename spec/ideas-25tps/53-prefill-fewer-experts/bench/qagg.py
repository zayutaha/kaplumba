#!/usr/bin/env python3
"""spec 53: compare quality arms to k10. usage qagg.py <dir>"""
import sys, json, collections, statistics
d = sys.argv[1]
def seqs(label):
    by = collections.OrderedDict()
    for l in open(f"{d}/{label}.topk.jsonl"):
        j = json.loads(l); by.setdefault(j["request"], []).append(j)
    # long prompts are the requests whose first position is large (prefill > 1000 tokens)
    out = [v for v in by.values() if v and v[0]["position"] > 1000]
    return out
base = seqs("k10"); texts = json.load(open(f"{d}/k10.json"))
print("prompts", len(base))
for k in (sys.argv[2:] or ["k9", "k8", "k7", "k6"]):
    s = seqs(k); res = json.load(open(f"{d}/{k}.json"))
    same = sum(res["md5"][f"q{i}"] == texts["md5"][f"q{i}"] for i in range(8))
    first_top1 = 0; dl = []; div = []; margins = []
    for a, b in zip(base, s):
        if a[0]["token"] == b[0]["token"]: first_top1 += 1
        la = dict((t, v) for t, v in a[0]["top"]); lb = dict((t, v) for t, v in b[0]["top"])
        dl += [abs(la[t] - lb[t]) for t in la if t in lb]
        n = next((i for i, (x, y) in enumerate(zip(a, b)) if x["token"] != y["token"]), None)
        div.append(n if n is not None else "=")
        if n is not None:
            t = a[n]["top"]; margins.append(round(t[0][1] - t[1][1], 2))
    print(f"{k}: identical answers {same}/8 | first word same {first_top1}/8 | first-word top-5 score shift mean {statistics.mean(dl):.3f} max {max(dl):.3f} | first different word at {div} | base score gap there {margins}")
