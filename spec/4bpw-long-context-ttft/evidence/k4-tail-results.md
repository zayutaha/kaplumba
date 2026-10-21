# T5g2 invalid-fragment pruning

The T5g2 candidate is a forced-only clone of the measured 32x64/4SG K4
kernel. It skips SIMD-group matrix work for row fragments entirely beyond Q,
while all groups still stage shared weights and reach both threadgroup barriers.
The check is SIMD-group uniform. No production default changed.

Exactness: raw FP32 and finalized FP16 bits matched baseline for Q=1,7,8,9,
15,16,17,28,29,31,32,33,39,40,41,43,47,48,51,63,64,65; packed guard offsets;
and all eight manifest projection shapes at Q=33. Reversing the second-fragment
condition made the exactness test fail at Q=9, then the restored test passed.

Timing command: `scripts/gpuq try -- cargo run --release -p kaplumba-engine --example k4_tail_probe`.
It measured 8 shapes × 12 query sizes × 10 reps, alternating the original
32x64/4SG route and tail-skip route with same-arm controls. Pipeline build was
outside timing (908.878 ms). Data: `k4-tail-probe.csv`. For each rep, each arm's
two observations per shape were median-combined and multiplied by the
checkpoint shape multiplicity before summing.

| Q | Original weighted ms | Tail-skip ms | Candidate change |
|---:|---:|---:|---:|
| 28 | 508.8 | 558.2 | 9.7% slower |
| 29 | 501.5 | 556.4 | 10.9% slower |
| 33 | 841.5 | 808.2 | 4.0% faster |
| 34 | 838.5 | 809.1 | 3.5% faster |
| 36 | 842.7 | 807.1 | 4.4% faster |
| 38 | 839.3 | 816.8 | 2.7% faster |
| 39 | 848.0 | 813.7 | 4.2% faster |
| 41 | 847.3 | 885.0 | 4.2% slower |
| 43 | 848.7 | 893.2 | 5.0% slower |
| 44 | 846.2 | 891.4 | 5.1% slower |
| 46 | 856.2 | 899.1 | 5.0% slower |
| 51 | 842.4 | 919.8 | 9.2% slower |

Same-arm repeated observation median absolute delta is 0.77% for the original
and 0.67% for the candidate. The 2.7–4.4% improvements at Q=33–39 clear this
measurement noise but miss the spec's 5% minimum usefulness gate. The other
fixture sizes regress materially. Retain only as an off-by-default diagnostic
for possible composition with a larger query tile; do not select it in
production. It does not approach the <300 ms goal.

No model was loaded. No long-context, chat TTFT, token-identity, or memory
acceptance claim follows from this synthetic projection measurement.
