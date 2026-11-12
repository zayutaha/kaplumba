# Usage: python3 -I decode_topk_stats.py <dir with chunk-0000N.bin>  (pure stdlib; SPDF v1 records, 25,880 B each)
import struct, sys, collections, statistics as st
base = sys.argv[1]
REC = 25880; HDR = 24; FEAT = 25600; K = 32
stages = collections.Counter(); pmax = []; psum = []; ptok = []
for fn in ["chunk-00000.bin","chunk-00001.bin","chunk-00002.bin"]:
    data = open(base + "/" + fn, "rb").read()
    off = 64
    while off + REC <= len(data):
        req, pos, tok, stage, _ = struct.unpack("<QQIHH", data[off:off+HDR])
        stages[stage] += 1
        tk = struct.unpack("<%dI" % K, data[off+HDR+FEAT: off+HDR+FEAT+K*4])
        pr = struct.unpack("<%df" % K, data[off+HDR+FEAT+K*4: off+REC])
        pmax.append((max(pr), stage)); psum.append(sum(pr))
        ptok.append(None if stage==0 else sum(p for t, p in zip(tk, pr) if t == tok))
        off += REC
print("stages", dict(stages))
for s in sorted(stages):
    v = [a for a, b in pmax if b == s]
    print("stage", s, "n", len(v), "mean pmax %.4f median %.4f frac>0.9 %.3f" % (st.mean(v), st.median(v), sum(x > 0.9 for x in v)/len(v)))
print("topk mass mean %.4f min %.4f" % (st.mean(psum), min(psum)))
pt=[x for x in ptok if x is not None]; print("decode mean p(sampled) %.4f median %.4f" % (st.mean(pt), st.median(pt)))
