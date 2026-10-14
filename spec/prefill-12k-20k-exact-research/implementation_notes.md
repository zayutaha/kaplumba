# Research handover

Scope initially confirmed by user: current branch/Gxma-repacked/M4 Pro; fresh 12k–20k prompts; exact raw FP32/FP16 and identical greedy/fixed-seed tokens. Subsequently expanded explicitly: “you can implement the spec too. no approval needed just implement the spec and ensure we get to 150t/s (at least).” Implementation and testing are now authorized; the 150 target must be measured honestly.

Source pin: `7178dee`; working tree clean before creating this folder. Existing decode research is separate.

Initial source finding: `model.rs:4179` sets text projection permutation mode 1 for checkpoint layout `colmajor`; `linear.rs:3740` excludes mode 1 from REGPIPE research eligibility. Therefore historical row-major REGPIPE measurements are not a current Gxma-repacked baseline.

Initial attention finding: `attention.metal:1600` full flash loop iterates its entire dispatch key range; `:1690` applies causal/window masks after QK; PV still executes on zero probabilities. Whole masked tiles are a candidate, subject to uniformity and bit-exactness probes. Sliding scalar GQA already avoids dead-key loads (`:834`) and zero-weight PV (`:894`), so the same claim must not be made about its expensive arithmetic.

Prior negative experiments read: `spec/prefill-24k-90tps/pragma_peak_report.md` rejects pragma/unroll and split accumulator fixes; corrects native MMA ceiling to ~8.30 TFLOPS and rejects transferring transcription results to shipping source. `spec/engine-performance/implementation_notes.md` reports many failed GEMM retile/prefetch experiments. Treat these as historical evidence, not new measurements.
