# T5 microbenchmark generator (research tool, NOT product code). Writes Core ML .mlpackage files and raw
# binary inputs/references into an output dir (scratchpad, not committed).
#   t5venv/bin/python t5/tools/gen_models.py <outdir>
# Models (M=2048 rows, prefill-like):
#   fp16_K{K}_N{N}.mlpackage : weight = GPU-staged fp16(d*q) values, mb.linear, fp16 in/out.
#   q8blk_K{K}_N{N}.mlpackage: weight = constexpr_blockwise_shift_scale(int8 q, fp16 d per 32 along K).
#   acc_K10240_N320.mlpackage: cancellation probe for fp16 accumulation (x=1, w=fp16(1e-4)).
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.converters.mil.mil import Program

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
M = 2048
SHAPES = [(2560, 6144), (6144, 2560), (10240, 320)]  # (K, N)
BLOCK = 32
rng = np.random.default_rng(58)


def q8_blocks(W):  # W: (N,K) fp32 -> (q int8 (N,K), d fp16 (N,K/32))
    N, K = W.shape
    B = W.reshape(N, K // BLOCK, BLOCK)
    d = (np.abs(B).max(axis=2) / 127.0).astype(np.float16)
    dq = d.astype(np.float32)[:, :, None]
    q = np.clip(np.rint(np.where(dq > 0, B / np.where(dq > 0, dq, 1), 0)), -127, 127).astype(np.int8)
    return q.reshape(N, K), d


def build_fp16(K, N, W16, path):
    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        w = mb.const(val=W16, name="w")
        return mb.linear(x=x, weight=w, name="y")
    save(prog, path)


def build_q8blk(K, N, q, d, path):
    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(x):
        w = mb.constexpr_blockwise_shift_scale(data=q, scale=d, name="w")
        return mb.linear(x=x, weight=w, name="y")
    save(prog, path)


def save(prog, path):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(path)
    print("wrote", path, flush=True)


for K, N in SHAPES:
    W = rng.normal(0, 0.02, (N, K)).astype(np.float32)
    q, d = q8_blocks(W)
    # GPU staging: fp16(float(d) * float(q)), exact product rounded once to fp16 (gguf_linear stage is half).
    W_gpu = (d.astype(np.float32)[:, :, None] * q.reshape(N, K // BLOCK, BLOCK).astype(np.float32)).reshape(N, K)
    W_gpu16 = W_gpu.astype(np.float16)
    x = rng.normal(0, 1, (M, K)).astype(np.float16)
    tag = f"K{K}_N{N}"
    x.tofile(os.path.join(OUT, f"x_{tag}.f16"))
    np.save(os.path.join(OUT, f"q_{tag}.npy"), q)
    np.save(os.path.join(OUT, f"d_{tag}.npy"), d)
    # references
    ref_fp32 = x.astype(np.float32) @ np.ascontiguousarray(W_gpu.T)   # exact-weight fp32 reference (contiguous: numpy NaN-warning bug on strided .T)
    ref_gpu = x.astype(np.float32) @ np.ascontiguousarray(W_gpu16.astype(np.float32).T)  # GPU semantics: fp16 w, fp16 x, fp32 acc
    ref_gpu.astype(np.float32).tofile(os.path.join(OUT, f"refgpu_{tag}.f32"))
    ref_fp32.astype(np.float32).tofile(os.path.join(OUT, f"ref32_{tag}.f32"))
    build_fp16(K, N, W_gpu16, os.path.join(OUT, f"fp16_{tag}.mlpackage"))
    build_q8blk(K, N, q, d, os.path.join(OUT, f"q8blk_{tag}.mlpackage"))

# cancellation probe: K=10240, N=320; x = 1, w = fp16(1e-4) everywhere -> exact sum from fp16 weights
K, N = 10240, 320
w = np.full((N, K), np.float16(1e-4), dtype=np.float16)
np.ones((M, K), dtype=np.float16).tofile(os.path.join(OUT, "x_acc.f16"))
ref_acc = float(np.float64(np.float16(1e-4)) * K)
np.array([ref_acc], dtype=np.float64).tofile(os.path.join(OUT, "refacc_scalar.f64"))
build_fp16(K, N, w, os.path.join(OUT, f"acc_K{K}_N{N}.mlpackage"))
print("acc reference", ref_acc)
