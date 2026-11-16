# T5 magnitude probe with random-sign weights (research tool, NOT product code). Same K=10240, N=320, M=2048 fp16
# linear with W = s * N(0,1) fp16 for s in {1, 1e-2, 1e-3, 1e-4}; x = N(0,1) fp16. Reference: fp32 accumulate of the
# fp16 weights (x and W exactly as stored in fp16). Writes x, reference and the mlpackages.
#   python gen_scale_probe.py <outdir>
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
M, K, N = 2048, 10240, 320
rng = np.random.default_rng(21)
x = rng.standard_normal((M, K)).astype(np.float16)
x.tofile(os.path.join(OUT, "x_scale.f16"))
base = rng.standard_normal((N, K)).astype(np.float32)
for s in [1.0, 1e-2, 1e-3, 1e-4]:
    tag = f"{s:g}".replace(".", "p").replace("-", "m")
    W = (base * s).astype(np.float16)
    ref = x.astype(np.float32) @ np.ascontiguousarray(W.astype(np.float32).T)
    ref.astype(np.float32).tofile(os.path.join(OUT, f"ref_s{tag}.f32"))

    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(xin):
        return mb.linear(x=xin, weight=mb.const(val=W), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(os.path.join(OUT, f"scale_s{tag}.mlpackage"))
    print("wrote", tag, flush=True)
