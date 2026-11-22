#!/usr/bin/env python3
"""Spec 79 R3: inspect dump layout / join. Read-only, python3 -I."""
import sys, os, struct
sys.path.insert(0, '/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages')
import numpy as np

DUMP = os.path.expanduser('~/.kaplumba/data/draft-proofreader')
CH = DUMP + '/chunk-00000.bin'
DR = DUMP + '/draft_reference.bin'

# ---- chunk ----
REC = 25880
NFILE = (os.path.getsize(CH) - 64) // REC
print('chunk records', NFILE, 'file bytes', os.path.getsize(CH))
f = open(CH, 'rb')
hdr = f.read(64)
print('chunk header', struct.unpack('<8I', hdr[:32]))
f.seek(64 + 0*REC)
r = f.read(REC)
print('rec0 req,pos,tok,stage', struct.unpack('<QQIH', r[:22]))
ids = np.frombuffer(r, dtype='<u4', count=32, offset=25624)
p = np.frombuffer(r, dtype='<f4', count=32, offset=25752)
print('rec0 top32 ids first 8', ids[:8], 'p first 8', np.round(p[:8],4), 'psum', p.sum())
feat = np.frombuffer(r, dtype='<u2', count=12800, offset=24)
print('feat dtype u2 count', feat.shape, 'min/max', feat.min(), feat.max())

# gather request ids, positions, top-32 id union size (stream, low RAM)
reqs = np.empty(NFILE, dtype=np.uint64)
poses = np.empty(NFILE, dtype=np.uint64)
toks = np.empty(NFILE, dtype=np.uint32)
stages = np.empty(NFILE, dtype=np.uint16)
vset = set()
f.seek(64)
for i in range(NFILE):
    rr = f.read(REC)
    reqs[i], poses[i], toks[i], stages[i] = struct.unpack('<QQIH', rr[:22])
    vset.update(np.frombuffer(rr, dtype='<u4', count=32, offset=25624).tolist())
f.close()
print('requests', len(set(reqs.tolist())), 'positions range', poses.min(), poses.max())
print('stage counts', {int(s):int((stages==s).sum()) for s in set(stages.tolist())})
print('top32 union size', len(vset), 'max id', max(vset))
np.save(os.path.join(os.path.dirname(__file__), 'idx_reqs.npy'), reqs)
np.save(os.path.join(os.path.dirname(__file__), 'idx_poses.npy'), poses)
np.save(os.path.join(os.path.dirname(__file__), 'idx_toks.npy'), toks)
np.save(os.path.join(os.path.dirname(__file__), 'idx_stages.npy'), stages)

# ---- draft reference ----
DREC = 1364
ND = (os.path.getsize(DR) - 64) // DREC
print('\ndraft cycles', ND, 'file bytes', os.path.getsize(DR))
g = open(DR, 'rb')
print('draft header', struct.unpack('<8I', g.read(64)[:32]))
g.seek(64)
dreq = np.empty(ND, dtype=np.uint64); dapos = np.empty(ND, dtype=np.uint64)
cand0 = np.empty((ND,16), dtype=np.uint32); logit0 = np.empty((ND,16), dtype=np.float32)
q0 = np.empty((ND,16), dtype=np.float32)
for i in range(ND):
    rr = g.read(DREC)
    dreq[i], dapos[i], cc = struct.unpack('<QQI', rr[:20])
    cand0[i] = np.frombuffer(rr, dtype='<u4', count=16, offset=20)
    logit0[i] = np.frombuffer(rr, dtype='<f4', count=16, offset=468)
    q0[i] = np.frombuffer(rr, dtype='<f4', count=16, offset=916)
g.close()
print('draft requests', len(set(dreq.tolist())), 'anchor pos range', dapos.min(), dapos.max())
print('q0 row sum min/max', q0.sum(1).min(), q0.sum(1).max())
print('argmax logit == cand0 rate', (np.argmax(logit0,1)==0).mean())
print('argmax q0 == cand0 rate', (np.argmax(q0,1)==0).mean())
np.save(os.path.join(os.path.dirname(__file__), 'dreq.npy'), dreq)
np.save(os.path.join(os.path.dirname(__file__), 'dapos.npy'), dapos)

# check: for each draft cycle, does chunk have (req, apos+1)?
# build a dict of (req,pos)->index
key = { (int(a),int(b)):i for i,(a,b) in enumerate(zip(reqs,poses)) }
hit = sum(1 for a,b in zip(dreq,dapos) if (int(a),int(b+1)) in key)
print('cycles with chunk record at apos+1:', hit, '/', ND)
