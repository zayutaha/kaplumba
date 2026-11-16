import json, sys
# Prints the read counters of each step's /status delta: python3 reads.py <arm dir>...
for d in sys.argv[1:]:
    r = json.load(open(d + "/result.json"))
    for s in r["steps"]:
        dl = s["status_delta"]
        keys = [k for k in dl if any(w in k for w in ("read_bytes", "prefetch", "unused", "useful", "prefetched", "demand"))]
        print(d, s["name"], "ttft", round(s["ttft"] or -1, 2))
        for k in sorted(keys):
            v = dl[k]; print("   %-70s %s" % (k, round(v / 1e9, 3) if abs(v) > 1e6 else v))
