# T5g42 — 16x64/8SG versus current chat route

The existing forced-only 16x64/8SG K4 variant (ID 17) was compared directly
with chat's 32x64/4SG variant (ID 7), using the production encode/finalize
entry point, all eight checkpoint projection shapes, checkpoint multiplicity,
two rotating packed-weight buffers and ten interleaved A/B/A samples per shape.
Every measured baseline/candidate pair had identical raw FP32 and finalized
FP16 output bits and reported the expected dispatch ID.

| Q | Run 1 baseline → candidate | Gain | A/A | Run 2 baseline → candidate | Gain | A/A |
|---:|---:|---:|---:|---:|---:|---:|
| 14 | 555.579 → 356.464 ms | +35.839% | 2.830% | 632.492 → 416.518 ms | +34.146% | 1.975% |
| 16 | 483.266 → 315.252 ms | +34.766% | 3.347% | 478.939 → 309.782 ms | +35.319% | 2.829% |

The candidate clears the synthetic gate in both runs at both Q values. Its
weighted projection total is 309.8–416.5 ms, already at or above the entire
300 ms TTFT budget before attention and chat work. This qualifies the candidate
for a safe end-to-end model A/B, but does not establish sub-300 ms TTFT. Current
memory status is unsafe for loading: 0.6 GiB top-unused and 4213 MiB swap. No
model run or default-route change was made.

The full focused tile suite passed 18 tests with 13 ignored in 28.93 s.
Raw logs: `k4-chat-vs-16x64-8sg-run1.log`,
`k4-chat-vs-16x64-8sg-run2.log`, and `k4-chat-vs-16x64-8sg-suite.log`.
