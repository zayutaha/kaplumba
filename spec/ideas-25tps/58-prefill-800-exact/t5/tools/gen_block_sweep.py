# T5 block-size sweep (research tool, NOT product code): constexpr_blockwise_shift_scale int8 weight with block
# size B along K for a linear, shape K=2560 N=6144 M=2048. Which B does the ANE place on ANE?
#   python gen_block_sweep.py <outdir>   (the affine probe is included as qa_affine: iOS16 per-row int8)
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
M, K, N = 2048, 2560, 6144
rng = np.random.default_rng(11)
q = rng.integers(-127, 128, (N, K), dtype=np.int8)


def save(prog, name, target):
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=target,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(os.path.join(OUT, name + ".mlpackage"))
    print("wrote", name, flush=True)


for B in [32, 64, 128, 256, 512, 2560]:
    s = (rng.uniform(0.5, 1.5, (N, K // B)) * 1e-3).astype(np.float16)

    def make(scale):
        @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def prog(x):
            w = mb.constexpr_blockwise_shift_scale(data=q, scale=scale, name="w")
            return mb.linear(x=x, weight=w, name="y")
        return prog
    save(make(s), f"blk{B}", ct.target.macOS15)

s_vec = (rng.uniform(0.5, 1.5, (N,)) * 1e-3).astype(np.float16)


@mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS16)
def qa_affine(x):
    w = mb.constexpr_affine_dequantize(quantized_data=q, scale=s_vec, zero_point=np.zeros((N,), np.int8), axis=0, name="w")
    return mb.linear(x=x, weight=w, name="y")
save(qa_affine, "qa_affine", ct.target.macOS15)
