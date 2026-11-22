#!/usr/bin/env python3
"""Spec 79 R3: offline information-bound probe.

Predict the verifier's post-filter next-token distribution p from exactly what the
drafter sees at position 1 of a cycle: target features of the previous position
(5 layers x 2560 bf16) + the anchor token + the drafter's own 16 candidate ids
and raw logits.  All inputs come from the dump and the drafter safetensors; no
model load, no build.  Reports held-out alpha1 = sum_x min(q(x),p(x)).

Labels printed are MEASURED (read from file) or DERIVED (arithmetic on those).
"""
import sys, os, struct, json, time
sys.path.insert(0, '/Users/zayaantaha/Library/Python/3.9/lib/python/site-packages')
import numpy as np

DUMP = os.path.expanduser('~/.kaplumba/data/draft-proofreader')
CH = DUMP + '/chunk-00000.bin'
DR = DUMP + '/draft_reference.bin'
SAFE = os.path.expanduser('~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2/model.safetensors')
HERE = os.path.dirname(__file__)
REC, DREC = 25880, 1364
SEED = 0
rng = np.random.default_rng(SEED)

def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def log(msg):
    print('[' + time.strftime('%H:%M:%S') + '] ' + msg, flush=True)

# ---------- 1. load draft reference, position 1 ----------
ND = (os.path.getsize(DR) - 64) // DREC
dreq = np.empty(ND, dtype=np.uint64); dapos = np.empty(ND, dtype=np.uint64)
cand = np.empty((ND,16), dtype=np.int64); rawlogit = np.empty((ND,16), dtype=np.float32)
q_today = np.empty((ND,16), dtype=np.float32)
with open(DR,'rb') as g:
    g.read(64)
    for i in range(ND):
        rr = g.read(DREC)
        dreq[i], dapos[i], _ = struct.unpack('<QQI', rr[:20])
        cand[i] = np.frombuffer(rr, dtype='<u4', count=16, offset=20)
        rawlogit[i] = np.frombuffer(rr, dtype='<f4', count=16, offset=468)
        q_today[i] = np.frombuffer(rr, dtype='<f4', count=16, offset=916)
log('draft reference loaded: %d cycles' % ND)

# ---------- 2. load chunk records needed: (req,apos), (req,apos+1) ----------
key2idx = {}
NFILE = (os.path.getsize(CH) - 64) // REC
reqs = np.load(HERE+'/idx_reqs.npy'); poses = np.load(HERE+'/idx_poses.npy')
for i in range(NFILE):
    key2idx[(int(reqs[i]), int(poses[i]))] = i

N = ND
feat = np.empty((N,12800), dtype=np.float32)          # features at apos+1 (from processing apos)
feat_anchor = np.empty((N,12800), dtype=np.float32)   # features at apos (one position earlier)
anchor_tok = np.empty(N, dtype=np.int64)
id32 = np.empty((N,32), dtype=np.int64)
pv32 = np.empty((N,32), dtype=np.float32)
realized = np.empty(N, dtype=np.int64)
with open(CH,'rb') as f:
    f.read(64)
    for i in range(ND):
        r_, a_ = int(dreq[i]), int(dapos[i])
        jn = key2idx[(r_, a_+1)]
        f.seek(64 + jn*REC); rr = f.read(REC)
        feat[i] = bf16(np.frombuffer(rr, dtype='<u2', count=12800, offset=24))
        id32[i] = np.frombuffer(rr, dtype='<u4', count=32, offset=25624)
        pv32[i] = np.frombuffer(rr, dtype='<f4', count=32, offset=25752)
        realized[i] = struct.unpack('<I', rr[16:20])[0]
        ja = key2idx[(r_, a_)]
        f.seek(64 + ja*REC); ra = f.read(REC)
        feat_anchor[i] = bf16(np.frombuffer(ra, dtype='<u2', count=12800, offset=24))
        anchor_tok[i] = struct.unpack('<I', ra[16:20])[0]
log('chunk features joined')

# p on the 16 candidates (0 where candidate not in verifier top-32)
p_cand = np.zeros((N,16), dtype=np.float32)
for i in range(N):
    mp = {int(t):float(p) for t,p in zip(id32[i], pv32[i])}
    for c in range(16):
        p_cand[i,c] = mp.get(int(cand[i,c]), 0.0)
psum = p_cand.sum(1)
log('support ceiling (all cycles) = %.4f  (MEASURED p on dump candidates)' % psum.mean())

# ---------- 3. token embedding from drafter selector codebook (memmap slice) ----------
with open(SAFE,'rb') as sf:
    hn = struct.unpack('<Q', sf.read(8))[0]
    meta = json.loads(sf.read(hn))
off, ln = meta['candidate_selector.predecessor_codebook']['data_offsets']
base = 8 + hn + off
alltok = np.unique(np.concatenate([cand.ravel(), id32.ravel(), anchor_tok]))
# bf16 -> f32 rows via memmap of raw bytes
cb_raw = np.memmap(SAFE, dtype=np.uint16, mode='r', offset=base, shape=(248320*256,))
tokemb = np.empty((len(alltok),256), dtype=np.float32)
tok2row = {int(t):i for i,t in enumerate(alltok)}
for i,c in enumerate(cand.ravel()):
    pass
for k,t in enumerate(alltok):
    cb = cb_raw[int(t)*256:(int(t)+1)*256]
    tokemb[k] = bf16(cb)
cand_emb = np.empty((N,16,256), dtype=np.float32)
for i in range(N):
    for c in range(16):
        cand_emb[i,c] = tokemb[tok2row[int(cand[i,c])]]
log('token embeddings loaded from selector.predecessor_codebook (%d distinct tokens)' % len(alltok))

# ---------- 4. fixed random projections (seeded, no learning) ----------
D_FEAT = 192
P_feat = rng.standard_normal((12800, D_FEAT)).astype(np.float32) / np.sqrt(12800)
with np.errstate(all='ignore'):
    zfeat = feat @ P_feat                     # N x D_FEAT
    zanchor = feat_anchor @ P_feat            # N x D_FEAT
P_tok = rng.standard_normal((256, 64)).astype(np.float32) / np.sqrt(256)
with np.errstate(all='ignore'):
    tok64 = tokemb @ P_tok                    # Ut x 64
print('NaN check zfeat=%d zanchor=%d tok64=%d' % (np.isnan(zfeat).sum(), np.isnan(zanchor).sum(), np.isnan(tok64).sum()), flush=True)
zfeat = np.nan_to_num(zfeat); zanchor = np.nan_to_num(zanchor); tok64 = np.nan_to_num(tok64)
cand64 = np.empty((N,16,64), dtype=np.float32)
for k,t in enumerate(alltok):
    pass
for i in range(N):
    for c in range(16):
        cand64[i,c] = tok64[tok2row[int(cand[i,c])]]
# raw anchor token embedding projection (from codebook)
anc_tok64 = np.empty((N,64), dtype=np.float32)
for i in range(N):
    anc_tok64[i] = tok64[tok2row[int(anchor_tok[i])]]

# ---------- 5. train / held-out split BY REQUEST ----------
ureq = np.unique(dreq)
rperm = rng.permutation(len(ureq))
ntr = int(0.7*len(ureq))
tr_req = set(ureq[rperm[:ntr]].tolist())
te_req = set(ureq[rperm[ntr:]].tolist())
tr = np.array([int(r) in tr_req for r in dreq])
te = ~tr
log('train cycles %d / held-out cycles %d (%d / %d requests)' % (tr.sum(), te.sum(), len(tr_req), len(te_req)))

# valid rows: p_cand has mass and q_today sums to 1
valid = (psum > 1e-6) & (np.abs(q_today.sum(1)-1) < 1e-3)
trv = tr & valid; tev = te & valid
log('valid train %d / valid held-out %d' % (trv.sum(), tev.sum()))

def alpha(q, p):
    return float(np.minimum(q, p).sum(1).mean())

def ce_loss(logits, target):
    lsm = logits - logits.max(1, keepdims=True)
    lse = np.log(np.exp(lsm).sum(1, keepdims=True))
    logp = lsm - lse
    return float(-(target*logp).sum(1).mean())

def softmax(logits):
    m = logits.max(1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(1, keepdims=True)

results = {'meta': {'N':N,'n_train':int(trv.sum()),'n_test':int(tev.sum()),
                    'n_train_req':len(tr_req),'n_test_req':len(te_req),'seed':SEED,
                    'support_ceiling_all':float(psum.mean())}}

# ---- P0: today's q (dump) ----
results['P0_q_today'] = {'alpha_heldout': alpha(q_today[tev], p_cand[tev]),
                          'alpha_train': alpha(q_today[trv], p_cand[trv])}
log('P0 q_today alpha held-out = %.4f' % results['P0_q_today']['alpha_heldout'])

# ---- P1: temperature on raw logits (grid, fit on train) ----
bestT, bestA = None, -1
for T in [0.05,0.1,0.15,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0,1.5,2.0]:
    q = softmax(rawlogit[trv]/T)
    a = alpha(q, p_cand[trv])
    if a > bestA: bestA, bestT = a, T
q = softmax(rawlogit[tev]/bestT)
results['P1_logit_temperature'] = {'T':bestT, 'alpha_heldout':alpha(q,p_cand[tev]),
                                    'alpha_train':bestA}
log('P1 best T=%.2f alpha held-out = %.4f' % (bestT, results['P1_logit_temperature']['alpha_heldout']))

# ---------- trainable probes (numpy Adam) ----------
def train_probe(name, feat_fn, n_iter=400, lr=0.02, wd=1e-5):
    """feat_fn(params, batch_idx) -> logits (B,16). Params is dict of arrays."""
    params = init_params[name]()
    m = {k:np.zeros_like(v) for k,v in params.items()}
    v_ = {k:np.zeros_like(v) for k,v in params.items()}
    b1,b2,eps = 0.9,0.999,1e-8
    tgt = p_cand[trv] / np.maximum(psum[trv,None], 1e-9)
    idxs = np.where(trv)[0]
    for it in range(1, n_iter+1):
        b = rng.choice(len(idxs), size=min(256,len(idxs)), replace=False)
        ii = idxs[b]
        lg = feat_fn(params, ii)
        lsm = lg - lg.max(1, keepdims=True)
        prob = np.exp(lsm); prob /= prob.sum(1, keepdims=True)
        dlog = (prob - tgt[b]) / len(ii)     # d CE / d logits
        grads = feat_fn_grad(name, params, ii, dlog)
        for k in params:
            g = grads[k] + wd*params[k]
            m[k] = b1*m[k] + (1-b1)*g
            v_[k] = b2*v_[k] + (1-b2)*g*g
            mh = m[k]/(1-b1**it); vh = v_[k]/(1-b2**it)
            params[k] -= lr*mh/(np.sqrt(vh)+eps)
    lgs = feat_fn(params, np.where(tev)[0])
    qh = softmax(lgs)
    a = alpha(qh, p_cand[tev])
    lgtr = feat_fn(params, idxs)
    atr = alpha(softmax(lgtr), p_cand[trv])
    results[name] = {'alpha_heldout':float(a), 'alpha_train':float(atr),
                     'final_ce_train':ce_loss(lgtr, tgt), 'iters':n_iter}
    log('%s alpha held-out = %.4f (train %.4f)' % (name, a, atr))
    return params

# ---- P2: bilinear features x token-embedding (no raw logit) ----
# score(x) = (A z_feat) . tok64(x) + b ; z_feat in R^D_FEAT, tok64 in R^64
def init_p2():
    return {'A':rng.standard_normal((64,D_FEAT)).astype(np.float32)*0.05,
            'b':np.zeros(1,dtype=np.float32)}
def f_p2(p, ii):
    z = zfeat[ii] @ p['A'].T            # B x 64
    return np.einsum('bd,bcd->bc', z, cand64[ii]) + p['b']
def g_p2(p,ii,dlog):
    z = zfeat[ii]; e = cand64[ii]
    gA = np.einsum('bc,bcd,be->de', dlog, e, z)
    gb = np.array([dlog.sum()], dtype=np.float32)
    return {'A':gA, 'b':gb}
init_params = {'P2_feat_bilinear':init_p2}
feat_fns = {'P2_feat_bilinear':f_p2}
feat_grads = {'P2_feat_bilinear':g_p2}
def feat_fn_grad(name,p,ii,dlog):
    return feat_grads[name](p,ii,dlog)
train_probe('P2_feat_bilinear', feat_fns['P2_feat_bilinear'])

# ---- P3: logit scalar + bilinear features ----
def init_p3():
    return {'beta':np.array([1.0],dtype=np.float32), 'b':np.zeros(1,dtype=np.float32),
            'A':rng.standard_normal((64,D_FEAT)).astype(np.float32)*0.05}
def f_p3(p, ii):
    z = zfeat[ii] @ p['A'].T
    return p['beta']*rawlogit[ii] + np.einsum('bd,bcd->bc', z, cand64[ii]) + p['b']
def g_p3(p,ii,dlog):
    z = zfeat[ii]; e = cand64[ii]
    gbeta = np.array([(dlog*rawlogit[ii]).sum()], dtype=np.float32)
    gb = np.array([dlog.sum()], dtype=np.float32)
    gA = np.einsum('bc,bcd,be->de', dlog, e, z)
    return {'beta':gbeta,'b':gb,'A':gA}
init_params['P3_logit_plus_feat'] = init_p3
feat_fns['P3_logit_plus_feat'] = f_p3
feat_grads['P3_logit_plus_feat'] = g_p3
train_probe('P3_logit_plus_feat', feat_fns['P3_logit_plus_feat'])

# ---- P4: MLP over [zfeat, zanchor, anc_tok64, rawlogit] -> 16 logits ----
XIN = np.concatenate([zfeat/3.0, zanchor/3.0, anc_tok64/2.0, np.tanh(rawlogit)], axis=1).astype(np.float32)
def init_p4():
    H = 128
    return {'W1':rng.standard_normal((XIN.shape[1],H)).astype(np.float32)*0.08,
            'b1':np.zeros(H,dtype=np.float32),
            'W2':rng.standard_normal((H,16)).astype(np.float32)*0.08,
            'b2':np.zeros(16,dtype=np.float32)}
def f_p4(p, ii):
    h = np.tanh(XIN[ii] @ p['W1'] + p['b1'])
    return h @ p['W2'] + p['b2']
def g_p4(p,ii,dlog):
    h = np.tanh(XIN[ii] @ p['W1'] + p['b1'])
    gW2 = h.T @ dlog
    gb2 = dlog.sum(0)
    dh = dlog @ p['W2'].T
    dh = dh*(1-h*h)
    gW1 = XIN[ii].T @ dh
    gb1 = dh.sum(0)
    return {'W1':gW1,'b1':gb1,'W2':gW2,'b2':gb2}
init_params['P4_mlp'] = init_p4
feat_fns['P4_mlp'] = f_p4
feat_grads['P4_mlp'] = g_p4
train_probe('P4_mlp', feat_fns['P4_mlp'], n_iter=500, lr=0.01)

# ---------- 6. ceilings on the held-out split ----------
results['ceilings_heldout'] = {
    'support_ceiling': float(psum[tev].mean()),
    'mode_ceiling_in16': float(p_cand[tev].max(1).mean()),
    'fraction_p_argmax_in_candidates': float((id32[tev][np.arange(tev.sum()), np.argmax(pv32[tev],1)][:,None] == cand[tev]).any(1).mean()),
    'fraction_rows_one_hot_p': float((pv32[tev].max(1) > 0.999).mean()),
}
log('ceilings: support %.4f mode %.4f' % (results['ceilings_heldout']['support_ceiling'],
                                          results['ceilings_heldout']['mode_ceiling_in16']))

with open(HERE+'/probe_results.json','w') as f:
    json.dump(results, f, indent=1)
log('saved probe_results.json')
print(json.dumps(results, indent=1))
