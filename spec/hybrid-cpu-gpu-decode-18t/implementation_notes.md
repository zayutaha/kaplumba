# Implementation notes: hybrid CPU+GPU decode to 18 tok/s

## 2026-10-19 — Specification only

- User confirmed every clarification default: hybrid CPU+GPU output-row
  partitioning is authorized as a research axis; pure Rust plus raw Metal;
  absolute bit exactness; unchanged 3.0/6.0-bpw checkpoint; no lookup table,
  pattern/prefetch work, format change, or second checkpoint; M4 Pro-specific
  optimization with GPU-only fallback.
- Primary acceptance: exactly 512 starting KV positions, 256 generated tokens,
  temperature 1.0, top-k 64, top-p 0.95, seed 42, median >=18.00 tok/s over at
  least five interleaved A/B pairs. Long acceptance: exactly 16,384 starting KV
  positions and median >=15.50 tok/s. Greedy is byte-identical and may regress
  by no more than 1% in median throughput.
- CPU budget: at most nine performance workers, leaving one performance core
  and all efficiency cores unclaimed. Higher generation-time package power is
  acceptable only if the 1,024-token soak does not thermally collapse.
- Pre-integration gates: CPU share completes with >=20% deadline margin;
  60-boundary synchronization costs <3.0 ms median/<5.0 ms p95; concurrent
  projection gain >=12% and >=3x A/A noise; conservative mission ledger saves
  >=6.5 ms and predicts <=54.0 ms/token.
- Current relevant implementation facts: weights use shared Metal arena buffers
  (`crates/engine/src/weights.rs:89-245`) or mmap-backed `StorageModeShared |
  HazardTrackingModeUntracked` views (`weights.rs:1827-1861`); production SK2
  raw dispatch is in `crates/kernels/src/linear.rs:2582-2635`; active 3-bpw
  state/decode helpers are in `crates/kernels/src/linear_repacked.metal:58-129`.
- A read-only Copilot critique agreed the idea is physically plausible only in
  a narrow window. Its strongest falsifiers were shared-bandwidth contention,
  CPU completion becoming the critical path, and 60 handoffs consuming the
  entire 6-7 ms target saving. Those concerns became R5-R8 and T4-T7.
- No implementation, test code, model load, GPU run, or performance claim was
  made while drafting this specification. Existing unrelated untracked files
  were left untouched.

## 2026-10-19 — T0 baseline and ledger

- Reconciled the exact 512-token baseline from
  `spec/decode-boost-30pct/evidence/candidate/t2m-short/samples.txt`: median
  14.863 tok/s (14.857–14.868), equivalent to 67.28 ms/step. The corresponding
  long series in `candidate/t2m-long/samples.txt` is 13.277 tok/s
  (13.272–13.286). Both use 256 generated tokens and the specified Gxma-repacked
  sampled settings.
- Retained T79 as a secondary candidate, not the resource-clean baseline:
  14.946 short and 13.345 long, but system swap rose from 1,239.12 MiB to a
  2,123.31 MiB peak during the series (`candidate/t79-combined-sg4/summary.txt`).
  Its short improvement over T2m is only 0.083 tok/s and does not establish the
  task's zero-system-swap acceptance.
- Corrected R8 and the plan's mission gate: 18 tok/s is 55.556 ms/step; the
  54.0 ms integration ceiling requires 13.28 ms saved from 67.28 ms, rounded up
  to 13.3 ms. The previous 6.5 ms gate was inconsistent with this baseline.
- Exact trellis census from
  `~/.kaplumba/models/Gxma-repacked/quantization_config.json`: Gate
  2,601,123,840 B; Up 2,601,123,840 B; Down 2,601,123,840 B; Q 1,156,055,040 B;
  K 454,164,480 B; V 412,876,800 B; O 1,156,055,040 B; LM head
  1,056,964,608 B. Gate+Up=5,202,247,680 B; QKV=2,023,096,320 B; all listed
  trellis=12,039,487,488 B. Complete streamed decode weights are
  12,058,001,636 B including auxiliary tensors; these totals are not
  interchangeable.
- T79's trace selected
  `linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8` for fused QKV and
  `linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved` for the MLP/down
  candidate. The fused Gate/Up production path is
  `linear_gemv_ishizuki_k3_fused2_2col_sk2`; see `linear.rs:2582-2635` and
  `:2720-2790`. Sampled chat selects device sampler params and pipelines when
  supported (`chat.rs:861-881`); default top-k is 64.
- Fail-first ledger check: jq aggregation passed for the clean checkpoint
  census; changing the extracted `gate_proj` classification to
  `corrupted_gate` exited nonzero with
  `family gate_proj missing/misclassified: expected 2601123840 bytes`; rerunning
  the clean assertion passed. Command logic enumerated `.tensor_storage`,
  grouped `.trellis` payloads by tensor-family suffix, and asserted Gate/Up/Down
  totals plus Q+K+V. No persistent test/code file was necessary for this
  read-only evidence-ledger task.
- T0 exact active-route evidence is bounded by the recorded T79 trace and
  `linear.rs` source anchors. It is not a claim that every family was traced on
  the current build. The next capability task must independently validate the
  production APIs before any integration.
