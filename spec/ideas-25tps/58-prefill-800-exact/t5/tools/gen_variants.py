# T5 layout variants (research tool, NOT product code): the same matmuls expressed as NCHW 1x1 convolutions
# (input [1,K,1,M], weight [N,K,1,1]), which is the layout the ANE is normally fed. Also the int8 blockwise
# weight as a conv weight. Output rows are transposed back by the caller.
#   t5venv/bin/python t5/tools/gen_variants.py <outdir>
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
M = 2048
SHAPES = [(2560, 6144), (6144, 2560), (10240, 320)]
BLOCK = 32


def save(prog, path):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(path)
    print("wrote", path, flush=True)


for K, N in SHAPES:
    tag = f"K{K}_N{N}"
    src = os.environ["T5DATA"]  # directory written by gen_models.py
    q = np.load(os.path.join(src, f"q_{tag}.npy"))
    d = np.load(os.path.join(src, f"d_{tag}.npy"))
    W16 = (d.astype(np.float32)[:, :, None] * q.reshape(N, K // BLOCK, BLOCK).astype(np.float32)).reshape(N, K).astype(np.float16)
    W4 = W16.reshape(N, K, 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def conv_fp16(x):
        w = mb.const(val=W4, name="w")
        return mb.conv(x=x, weight=w, name="y")
    save(conv_fp16, os.path.join(OUT, f"conv_fp16_{tag}.mlpackage"))

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, K, 1, M), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def conv_q8(x):
        w = mb.constexpr_blockwise_shift_scale(data=q.reshape(N, K, 1, 1), scale=d.reshape(N, K // BLOCK, 1, 1), name="w")
        return mb.conv(x=x, weight=w, name="y")
    save(conv_q8, os.path.join(OUT, f"conv_q8blk_{tag}.mlpackage"))
