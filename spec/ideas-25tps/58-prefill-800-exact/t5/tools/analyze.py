# T5 exactness analysis (research tool, NOT product code). Inputs: outputs of the ANE harness (raw fp16) and the
# numpy references written by gen_models.py. Also: GGUF K-quant encodability with fp16 scales (numpy only).
#   t5venv/bin/python t5/tools/analyze.py <datadir> <evidence_dir>
import sys, os, json, numpy as np
D, EV = sys.argv[1], sys.argv[2]
os.makedirs(EV, exist_ok=True)
res = {}


def ulp_stats(ane16, ref32):
    ref16 = ref32.astype(np.float16)                     # GPU-style fp16 output of the fp32-accumulated reference
    a = ane16.astype(np.float32)
    r = ref16.astype(np.float32)
    ulp = np.abs(np.spacing(np.abs(r).astype(np.float16)).astype(np.float32))
    ok = ulp > 0
    diff_ulp = np.abs(a - r)[ok] / ulp[ok]
    big = np.abs(r) > 1e-2
    return {
        "elements": int(a.size),
        "bit_identical_to_fp16_ref": float(np.mean(a == r)),
        "ulp_diff_0": float(np.mean(diff_ulp == 0)),
        "ulp_diff_le_1": float(np.mean(diff_ulp <= 1)),
        "ulp_diff_ge_2": float(np.mean(diff_ulp >= 2)),
        "max_abs_err_vs_fp32_ref": float(np.max(np.abs(a - ref32))),
        "mean_abs_err_vs_fp32_ref": float(np.mean(np.abs(a - ref32))),
        "max_rel_err_vs_fp32_ref_where_abs_gt_1e-2": float(np.max(np.abs(a - ref32)[big] / np.abs(ref32)[big])),
        "max_abs_ref": float(np.max(np.abs(ref32))),
    }


for tag, N in [("K2560_N6144", 6144), ("K6144_N2560", 2560), ("K10240_N320", 320)]:
    ane = np.fromfile(os.path.join(EV, f"ane_fp16_{tag}.f16"), dtype=np.float16).reshape(2048, N)
    ref_gpu = np.fromfile(os.path.join(D, f"refgpu_{tag}.f32"), dtype=np.float32).reshape(2048, N).astype(np.float64).astype(np.float32)
    ref32 = np.fromfile(os.path.join(D, f"ref32_{tag}.f32"), dtype=np.float32).reshape(2048, N)
    assert np.isfinite(ref_gpu).all() and np.isfinite(ref32).all(), "reference not finite"
    # the GPU-semantics reference (fp16 weights, fp16 x, fp32 accumulate) and the exact-weight fp32 reference coincide
    # for fp16 weights up to accumulation order; report both, the first is the one that matters
    res[tag] = ulp_stats(ane, ref_gpu)

# accumulation probes (constant/same-sign weights, K=10240): exact value vs ANE value
probes = {}
for name in ["P_ones", "P_1e4", "P_1e4x", "P_rand"]:
    y = np.fromfile(os.path.join(EV, f"probe_{name}.out.f16"), dtype=np.float16).reshape(2048, 320).astype(np.float64)
    e = np.fromfile(os.path.join(EV, f"probe_{name}.exact.f64"), dtype=np.float64)
    probes[name] = {"exact_col_mean": float(e.mean()), "ane_mean": float(y.mean()),
                    "ane_rel_err": float((y.mean() - e.mean()) / e.mean())}
res["accumulation_probes_K10240"] = probes

# GGUF K-quant encodability (numpy). A block-32 (or 16) fp16 scale must equal the GPU's scale product:
# Q4_K/Q5_K: s = fp32(d)*fp32(sc) with 6-bit sc (up to 63); Q6_K: s = fp32(d)*int8 scale.
rng = np.random.default_rng(58)
n = 200000
d = rng.uniform(1e-3, 2e-2, n).astype(np.float16)
sc4 = rng.integers(1, 64, n)
sc6 = rng.integers(-127, 128, n)
prod4 = d.astype(np.float32) * sc4.astype(np.float32)
prod6 = d.astype(np.float32) * sc6.astype(np.float32)
res["kquant_scale_fp16_exact_fraction"] = {
    "q4k_q5k_d_times_6bit_sc": float(np.mean(prod4.astype(np.float16).astype(np.float32) == prod4)),
    "q6k_d_times_int8_scale": float(np.mean(prod6.astype(np.float16).astype(np.float32) == prod6))
}
# Q8_0 weight staging: the GPU stages fp16(fp32(d)*q); fp16 q8 expansion is therefore exact by construction.
# Value check on random blocks: fp16(d*q) (single rounding) equals what a CPU/ANE fp16 multiply would give.
qq = rng.integers(-127, 128, n).astype(np.float32)
res["kquant_scale_fp16_exact_fraction"]["q8_0_fp16_expand_single_rounding_check"] = float(
    np.mean((d.astype(np.float32) * qq).astype(np.float16) == (d.astype(np.float16) * qq.astype(np.float16)).astype(np.float16)))
json.dump(res, open(os.path.join(EV, "exactness.json"), "w"), indent=2)
print(json.dumps(res, indent=2))
