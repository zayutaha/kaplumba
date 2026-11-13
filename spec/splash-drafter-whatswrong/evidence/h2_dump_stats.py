import sys, os, json, collections
import numpy as np
sys.path.insert(0, os.path.expanduser('~/.kaplumba/scratch/draft-ft/trainer'))
from dataset import SPDFReader
DUMP = os.path.expanduser('~/.kaplumba/scratch/draft-ft/data200k/dump')
split = json.load(open('/Users/zayaantaha/coding/kaplumba/spec/splash-drafter-ft3/evidence/split.json'))
val = set(split['val'])
reqs = collections.defaultdict(list)
stages = collections.Counter()
for r in SPDFReader(DUMP).read_records():
    stages[r.stage] += 1
    reqs[r.request_id].append(r)
print('stages', dict(stages), 'requests', len(reqs), 'val', len(val))
n = 0; top1_prev = 0; mass_prev = []; real_prev = 0; top1_mass = []; ctx_gt2048 = 0; dec_total = 0
prefix_of = {}
for rid, recs in reqs.items():
    recs.sort(key=lambda r: r.position)
    pre = [r.token_id for r in recs if r.stage == 0][:64]
    prefix_of[rid] = tuple(pre)
    emitted = set(); idx = 0
    for r in recs:
        if r.stage != 0 and r.topk_probs is not None and float(np.sum(r.topk_probs)) > 0.5:
            dec_total += 1
            toks = np.asarray(r.topk_tokens); pr = np.asarray(r.topk_probs)
            prev = np.array([t in emitted for t in toks])
            mass_prev.append(float(pr[prev].sum()))
            top1 = int(toks[np.argmax(pr)])
            top1_prev += int(top1 in emitted)
            real_prev += int(r.token_id in emitted)
            top1_mass.append(float(pr.max()))
            if r.position - recs[0].position > 2048: ctx_gt2048 += 1
            n += 1
        emitted.add(r.token_id) if r.stage != 0 else None
mp = np.array(mass_prev)
print('decode samples', n, 'of', dec_total)
print('top1 already emitted in request: %.3f' % (top1_prev / n))
print('realized token already emitted: %.3f' % (real_prev / n))
print('target mass on previously-emitted top-32 tokens: mean %.3f median %.3f' % (mp.mean(), np.median(mp)))
print('mean top1 prob %.3f' % np.mean(top1_mass))
print('share of samples with anchor >2048 tokens into request: %.3f' % (ctx_gt2048 / n))
# leakage: val requests whose first 64 prompt tokens equal a train request's prefix
trainp = collections.Counter(prefix_of[r] for r in reqs if r not in val and len(prefix_of[r]) >= 16)
leak = sum(1 for r in val if len(prefix_of[r]) >= 16 and trainp[prefix_of[r]] > 0)
print('val requests sharing a 64-token prompt prefix with a train request: %d of %d' % (leak, len(val)))
lens = np.array([max(r.position for r in recs) - min(r.position for r in recs) for recs in reqs.values()])
print('request span tokens: median %d p90 %d max %d' % (np.median(lens), np.percentile(lens, 90), lens.max()))
c = collections.Counter(prefix_of.values())
print('distinct 64-token prompt prefixes %d over %d requests; prefixes shared by >1 request: %d requests' % (len(c), len(reqs), sum(v for v in c.values() if v > 1)))
print('prefix lengths: min %d' % min(len(p) for p in prefix_of.values()))
