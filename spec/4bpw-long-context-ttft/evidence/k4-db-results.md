# T5g4 ping-pong K4 pipeline

The temporary diagnostic cloned the 32x32/4SG K4 route and used two 5,120 B
weight stages plus two 4,096 B activation stages (18,432 B static
threadgroup memory). It primed stage 0, then decoded weights and copied
activations for the alternate stage while the current stage ran MMA, with one
end-of-chunk threadgroup barrier. The pipeline was selected with 128 threads;
the dispatcher requires `max_total_threads_per_threadgroup() >= 128`. Source
and test-only variant were removed after the negative measurement.

Exactness: raw FP32 and finalized FP16 bits passed the 22-query boundary set
from Q=1 through Q=65, packed offsets and all eight production shapes at Q=33.
Changing the ping-pong index to constant stage 0 failed raw equality at Q=1;
restoring the index passed. The focused exactness test took 3.37 s. This
validates the tested branch, not a performance benefit.

The expanded forced-variant fallback matrix also caught that the T5g2/T5g3
experimental ids were missing from the K4-only eligibility guard: a forced
tail arm could dispatch on K3/MCG. The guard now routes both diagnostic ids to
the baseline unless rate=4, MCG, and col-major mode=1. The complete fallback
matrix and all tile tests pass after the fix.

Timing command: `scripts/gpuq try -- cargo run --release -p kaplumba-engine --example k4_db_probe`.
The temporary probe measured all eight checkpoint shapes, 12 fixture query
counts, 10 reps, with two samples each for 32x32/4SG and double-buffered arms,
plus the best 32x64/4SG reference. Pipeline construction took 915.590 ms
outside the timed region. A/A median absolute paired deltas were 0.84% and
1.10% for the two 32x32 arms. Raw rows: `k4-db-probe.csv`.

| Q | 32x64 best ms | 32x32 single-stage ms | Double-buffer ms | Double-buffer vs best |
|---:|---:|---:|---:|---:|
| 28 | 506.7 | 662.5 | 986.3 | 94.7% slower |
| 29 | 500.9 | 670.1 | 1014.7 | 102.6% slower |
| 33 | 844.6 | 958.0 | 1234.8 | 46.2% slower |
| 34 | 838.7 | 952.6 | 1241.8 | 48.1% slower |
| 36 | 841.3 | 958.6 | 1258.1 | 49.5% slower |
| 38 | 840.2 | 953.8 | 1270.1 | 51.2% slower |
| 39 | 843.4 | 952.1 | 1267.7 | 50.4% slower |
| 41 | 842.1 | 951.8 | 1279.5 | 52.0% slower |
| 43 | 843.0 | 953.3 | 1305.3 | 54.8% slower |
| 44 | 850.8 | 950.5 | 1313.5 | 54.4% slower |
| 46 | 851.5 | 962.3 | 1343.2 | 57.7% slower |
| 51 | 849.6 | 984.8 | 1363.0 | 60.4% slower |

The double-buffer path is 29–51% slower than its 32x32 single-stage control
and 46–103% slower than the best candidate. The 18,432 B stages cross the
documented occupancy cliff, and the per-step staging work dominates any
overlap. Retire the variant; do not keep its code or default route. The 32x64
four-SIMD-group two-word kernel remains the fastest measured candidate at about
0.50 s for Q=28 and 0.84–0.87 s for Q=33–51. The <300 ms goal remains unmet.

GPU-only synthetic projection data is not full chat TTFT, full-model
logit/token equivalence, or long-context acceptance. No model was loaded.
