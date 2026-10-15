# Baseline audit (initial implementation pass)

This is an incomplete baseline pin. Record facts and blockers; do not use historical rates as the corrected acceptance baseline.

- Repo HEAD before implementation: `ea2d6b4` (documentation follow-up; earlier spec commits present).
- Device from repo instructions: M4 Pro, 20 GPU cores, 273 GB/s peak, 24 GiB unified memory.
- Current path inspection: `linear_repacked.metal` production selection already calls `extract_v_mcg_32_scalar` in fused2/fused3 split-K; `generate.rs` has device sampling and pipelining; `encoder.rs` deferred command-buffer limit is 350; active decode defaults to complete loaded vocabulary after `8f92ebc`.
- Current full-vocabulary model throughput, checkpoint hashes, fixture token hashes, A/A noise, footprint and swap baseline: **not measured in this pass**. Existing historical evidence is not substituted.
- GPU status at start: no model owner, 1.5 GiB top-unused, 1000 MiB swap; below the ~14 GiB model-load threshold. No model command started.
- Compile gate: initial workspace compile found removed residency API. Restored it (T4b). A full-workspace test then found stale 4096 threshold assertion; updated to current measured 512 behavior.
- `cargo test --workspace --no-run` passed after the API was restored and before the production builder call was added; the focused residency test then rebuilt the latest code. Focused `attention_decode_flash_matches_split` passes 3/3 after its stale assertion correction.
- Next: rerun `cargo test --workspace`; then when `gpuq status` shows >=14 GiB available, pin immutable checkpoint/config/fixtures and run corrected full-vocab A/A baseline under `scripts/gpuq try --`.
