# T5 quantized-weight placement probe (research tool, NOT product code). Which int8 compressed-weight encodings
# does the ANE accept for a linear/conv weight? Same K=2560, N=6144, M=2048 shape as the real dense layers.
#   qa_rowblk : constexpr_blockwise_shift_scale, block = full K (one scale per output row)
#   qa_affine : constexpr_affine_dequantize (iOS16 op, per-output-row scale, int8)
#   qa_blk32_conv : constexpr_blockwise_shift_scale, block 32 along K, conv1x1 (NCHW) -- same as conv_q8blk
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
M, K, N = 2048, 2560, 6144
rng = np.random.default_rng(3)
q = rng.integers(-127, 128, (N, K), dtype=np.int8)
s_row = (rng.uniform(0.5, 1.5, (N, 1)) * 1e-3).astype(np.float16)
s_blk = (rng.uniform(0.5, 1.5, (N, K // 32)) * 1e-3).astype(np.float16)


def save(prog, name):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS18 if hasattr(ct.target, 'macOS18') else ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(os.path.join(OUT, name + ".mlpackage"))
    print("wrote", name, flush=True)


@mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
def qa_rowblk(x):
    w = mb.constexpr_blockwise_shift_scale(data=q, scale=s_row, name="w")
    return mb.linear(x=x, weight=w, name="y")
save(qa_rowblk, "qa_rowblk")


@mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS16)
def qa_affine(x):
    w = mb.constexpr_affine_dequantize(quantized_data=q, scale=s_row.astype(np.float16), zero_point=np.zeros((N, 1), np.int8), axis=0, name="w")
    return mb.linear(x=x, weight=w, name="y")
save(qa_affine, "qa_affine")


@mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=types.fp16)], opset_version=ct.target.iOS18)
def qa_blk32_conv(x):
    w = mb.constexpr_blockwise_shift_scale(data=q.reshape(N, K, 1, 1), scale=s_blk.reshape(N, K // 32, 1, 1), name="w")
    return mb.conv(x=x, weight=w, name="y")
save(qa_blk32_conv, "qa_blk32_conv")
