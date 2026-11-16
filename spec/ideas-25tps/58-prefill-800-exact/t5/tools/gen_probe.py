# T5 accumulation probes (research tool, NOT product code). K=10240, N=320, M=2048, fp16 linear.
#   P_ones : w = 1.0 everywhere, x = 1.0          -> exact 10240
#   P_1e4  : w = fp16(1e-4), x = 1.0              -> exact 1.024169921875 (the original probe)
#   P_1e4x : w = fp16(1e-4), x = 0.5 (exact 0.5)   -> exact 0.512084960937
#   P_rand : w = fp16(1e-4) + tiny per-element jitter (not constant), x = 1.0 -> exact sum of the fp16 w's
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
M, K, N = 2048, 10240, 320
rng = np.random.default_rng(7)
cases = {
    "P_ones": (np.ones((N, K), np.float16), np.ones((M, K), np.float16)),
    "P_1e4": (np.full((N, K), np.float16(1e-4), np.float16), np.ones((M, K), np.float16)),
    "P_1e4x": (np.full((N, K), np.float16(1e-4), np.float16), np.full((M, K), 0.5, np.float16)),
    "P_rand": ((np.float16(1e-4) * (1 + 0.01 * rng.standard_normal((N, K)))).astype(np.float16), np.ones((M, K), np.float16)),
}
for name, (w, x) in cases.items():
    x.tofile(os.path.join(OUT, f"x_{name}.f16"))
    exact = (w.astype(np.float64).sum(axis=1) * x[0].astype(np.float64).mean())  # per-column exact, x constant per row
    np.asarray(exact, np.float64).tofile(os.path.join(OUT, f"exact_{name}.f64"))
    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(xin):
        return mb.linear(x=xin, weight=mb.const(val=w), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(os.path.join(OUT, f"probe_{name}.mlpackage"))
    print("wrote", name, "exact row-sum[0] =", float(exact[0]), flush=True)
