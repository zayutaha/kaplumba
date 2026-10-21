# T5f weighted K4 prefill probe

Command: `scripts/gpuq try -- cargo run --release -p kaplumba-engine --example k4_prefill_probe`.
The temporary example was removed after collection. It measured the complete
production `encode_gemm` transform/GEMM/finalize chain, using two rotating
packed-weight regions, 10 repetitions, four interleaved baseline samples per
rep, and the three forced candidates. Pipeline construction was outside the
timed region (959.277 ms). This is a GPU-only synthetic projection probe, not
model TTFT.

Fixture batches are the 12 rendered query counts
`[28,29,33,34,36,38,39,41,43,44,46,51]`. Each per-rep weighted sum is
`sum(shape multiplicity * full-chain GPU milliseconds)`. Baseline uses the
median of its four same-rep measurements per shape; candidates use the one
interleaved observation per shape and rep. Rows below give medians of ten
weighted totals.

| Rendered Q | 128x64 baseline ms | 32x64/2SG ms (gain) | 32x64/4SG ms (gain) | 32x32/4SG ms (gain) |
|---:|---:|---:|---:|---:|
| 28 | 1304.2 | 936.1 (28.2%) | 498.2 (61.8%) | 661.3 (49.3%) |
| 29 | 1303.3 | 975.7 (25.1%) | 500.1 (61.6%) | 675.8 (48.2%) |
| 33 | 1303.6 | 1346.4 (-3.3%) | 847.5 (35.0%) | 958.6 (26.5%) |
| 34 | 1302.6 | 1360.9 (-4.5%) | 856.6 (34.2%) | 956.9 (26.4%) |
| 36 | 1298.4 | 1420.2 (-9.4%) | 849.9 (34.2%) | 938.9 (27.6%) |
| 38 | 1302.3 | 1409.7 (-8.2%) | 856.7 (34.7%) | 953.5 (26.6%) |
| 39 | 1304.9 | 1388.1 (-6.4%) | 844.1 (35.6%) | 953.5 (26.8%) |
| 41 | 1298.2 | 1399.9 (-7.8%) | 854.5 (34.2%) | 970.7 (25.5%) |
| 43 | 1305.2 | 1405.7 (-7.7%) | 848.5 (35.2%) | 952.2 (27.1%) |
| 44 | 1299.2 | 1399.8 (-7.7%) | 871.3 (32.9%) | 976.7 (24.8%) |
| 46 | 1306.4 | 1431.6 (-8.7%) | 853.6 (34.6%) | 955.7 (26.9%) |
| 51 | 1309.0 | 1506.9 (-15.1%) | 857.3 (34.2%) | 988.1 (24.5%) |

The 4-SG 32x64 candidate is the clear winner, but misses the 300 ms target by
at least 198 ms even at Q=28; at Q=33–51 it takes 844–871 ms. Its weighted
median per-query range is 493.6–522.9 ms at Q=28 and 829.8–893.1 ms across
Q=33–51; corresponding MAD is 2.5–12.9 ms. The 2-SG candidate loses to the
baseline for every Q≥33. The 32x32 candidate also loses to 4-SG 32x64 across
all Q. Thus none is eligible for default dispatch or T5h acceptance.

There are 6,720 data rows (8 shapes × 12 Q × 10 reps × 7 measurements). The
four-position weighted A/A control means across Q/reps were 1311.58, 1307.89,
1309.66, and 1309.20 ms, a 0.28% range. This is much smaller than the
candidate gains. Raw data is `k4-prefill-probe.csv`.

Validation: `cargo fmt --all -- --check` and `git diff --check` passed. No
model was loaded. The model memory/swap gate remains closed; this probe does
not establish absolute chat TTFT, long-context speed, logits or token identity.
