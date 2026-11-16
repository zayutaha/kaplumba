# T5 magnitude probe (research tool, NOT product code): constant weight w, x = 1, K=10240, N=320, M=2048.
# Exact result = 10240 * fp16(w). Shows whether the constant-weight error depends on weight magnitude.
#   python gen_mag_probe.py <outdir> ; then ane_bench on each probe_w<tag>.mlpackage with --out
import sys, os, numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
M, K, N = 2048, 10240, 320
np.ones((M, K), np.float16).tofile(os.path.join(OUT, "x_ones.f16"))
for w in [1.0, 0.1, 1e-2, 1e-3, 1e-4]:
    w16 = np.float16(w)
    W = np.full((N, K), w16, np.float16)
    tag = f"{w:g}".replace(".", "p").replace("-", "m")

    @mb.program(input_specs=[mb.TensorSpec(shape=(M, K), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def prog(xin):
        return mb.linear(x=xin, weight=mb.const(val=W), name="y")
    m = ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                   compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)
    m.save(os.path.join(OUT, f"probe_w{tag}.mlpackage"))
    print("wrote", tag, "exact", float(np.float64(w16) * K), flush=True)
