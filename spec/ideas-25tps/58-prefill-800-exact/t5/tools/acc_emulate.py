# T5 accumulation-order test (research tool, NOT product code). Which accumulation model reproduces the ANE output
# for the random K=2560 layer? Emulated in numpy with exact IEEE fp16 (add/mul rounded to fp16 per op) or fp32.
#   t5venv/bin/python t5/tools/acc_emulate.py <datadir> <evidence_dir>
import sys, os, json, numpy as np
D, EV = sys.argv[1], sys.argv[2]
tag, N = "K2560_N6144", 6144
K = 2560
x = np.fromfile(os.path.join(D, f"x_{tag}.f16"), dtype=np.float16).reshape(2048, K)
q = np.load(os.path.join(D, f"q_{tag}.npy")); d = np.load(os.path.join(D, f"d_{tag}.npy"))
W16 = (d.astype(np.float32)[:, :, None] * q.reshape(N, K // 32, 32).astype(np.float32)).reshape(N, K).astype(np.float16)
ane = np.fromfile(os.path.join(EV, f"ane_fp16_{tag}.f16"), dtype=np.float16).reshape(2048, N)
rows, cols = slice(0, 16), slice(0, 512)           # subset: 16 x 512 outputs
xs = x[rows].astype(np.float32)                     # (16, K)
ws = W16[cols].astype(np.float32)                   # (512, K)
target = ane[rows, cols]
ref_row = {}


def score(name, acc32):  # acc32: fp32 (16,512) result -> fp16 output and comparison to ANE
    y = acc32.astype(np.float16)
    eq = float(np.mean(y == target))
    ref_row[name] = {"bit_equal_to_ane": eq, "max_abs_diff_to_ane": float(np.max(np.abs(y.astype(np.float32) - target.astype(np.float32))))}


# products: x (fp16) * w (fp16) -> exact in fp32 (11+11 bits); emulate fp16 product rounding for the fp16 path
prod32 = xs[:, None, :] * ws[None, :, :]            # (16,512,K) exact fp32 products
score("fp32_sequential", np.cumsum(prod32, axis=2, dtype=np.float32)[:, :, -1])


def chunk_fp32_then_fp16(C):
    p = prod32.reshape(16, 512, K // C, C)
    part = np.cumsum(p, axis=3, dtype=np.float32)[..., -1]        # fp32 per chunk
    tot = part.astype(np.float16)
    acc = np.zeros((16, 512), np.float16)
    for c in range(K // C):
        acc = (acc + tot[:, :, c]).astype(np.float16)              # fp16 running sum of chunk partials
    return acc.astype(np.float32)


def fp16_sequential():
    p16 = prod32.astype(np.float16)                                  # fp16 products
    acc = np.zeros((16, 512), np.float16)
    for k in range(K):
        acc = (acc + p16[:, :, k]).astype(np.float16)
    return acc.astype(np.float32)


score("fp16_sequential_products_and_sum", fp16_sequential())
for C in [16, 32, 64, 128, 256]:
    score(f"fp32_chunk{C}_then_fp16_sum", chunk_fp32_then_fp16(C))
out = {"subset": "16 rows x 512 cols, K=2560, GPU-semantics weights (fp16(d*q))", "models": ref_row}
import json as j
j.dump(out, open(os.path.join(EV, "acc_emulate.json"), "w"), indent=2)
print(j.dumps(out, indent=2))
