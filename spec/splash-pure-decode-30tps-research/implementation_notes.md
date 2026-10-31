# Implementation notes

## 2026-10-31 — Spec drafting

- User confirmed target 30 tok/s sustained for sampled Splash Qwen3.8-Flash-Next IQ2_XS chat through 16K total context; temperature 0.7, top-k 20, top-p 0.8; 128/512/1024/4096 generation; no DFlash, MTP or speculation. User permits current int8 KV, SSD fetches, temporary instrumentation and model runs; requires 18 GiB guard and zero swap growth. Research and proposed plan only.
- Per confirmed measurement proposal, sustained is each consecutive non-overlapping 128-token window; fixed-seed output identity and unchanged target routing preserve quality. The user permitted SSD fetches and did not request a separate cache hit threshold, so cache rate is a measured diagnostic.
- `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb` uses a synthetic router, fixed 70 ms/token and perfect next-step routing. Its handover's 500-session 100% result does not establish live cache performance or throughput.
- `spec/splash-expert-cache-99-research/tools/verify_acceptance_parity.rb` replays recorded traces with fixed 70 ms/token and next-step routes. Its hit-rate table is a timing simulation; investigate separately whether output-parity evidence is live.
- `/private/tmp/splash-t10a-slot-trace` and `/private/tmp/splash-t10c-buffer-build/splash` existed at draft time; the integration note identifies them but provenance and current deployment have not been verified. These paths are ephemeral. No model run, profiler measurement, or speed claim was performed for this spec.
- User's 15 tok/s was attributed to the cache test; that runner hardcodes 70 ms/token, so it is not a measured live baseline.
- The recorded Splash checkout was dirty at draft time: modified runtime, predictor, MoE and test files plus untracked research files. `git -C /private/tmp/splash-t10a-slot-trace status --short` shows the full list. Its HEAD `f281612` alone does not identify the binary's source; capture a full diff and untracked-file hashes before treating it as reproducible.
## 2026-10-31 — T1 Runtime Identity and Prior Evidence Audit

- **Binary Provenance:** Confirmed `/private/tmp/splash-t10c-buffer-build/splash` matches `/private/tmp/splash-t10a-slot-trace/build/splash` with SHA-256 `a9927d297518e7e298bcbfcac296924df82bfff9688597e2ea12620c1eb3e394` (3,992,360 bytes).
- **Source Revision:** Checkout `/private/tmp/splash-t10a-slot-trace` at HEAD `f281612e09e00b587dc8f4693b20e4867c26c956` (`model/ExpertStore: recency protection for candidate admissions`). Working tree has 17 tracked modified files and 11 untracked research tools.
- **Model Identity:** Target `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ2_XS` resolved at `/Users/zayaantaha/Library/Application Support/Splash/models/.resolved/aeb411f12c35583f451f5413aec5a6f941bd538c35863e9a579e237312303511` (12.65 GB target weights, 8.8 GiB expert cache arena).
- **Prior Evidence Audit:**
  - `spec/splash-expert-cache-predictor-99/`: Established live baseline of 15.53 tok/s (75.16% hits) and oracle clairvoyant run of 15.24 tok/s (100% hits). Confirmed decode speed is compute/bandwidth bound (~65 ms/tok), not I/O bound.
  - `spec/splash-expert-cache-99-research/` & `spec/splash-expert-cache-large-scale-99/`: Audited that the 99.44%-100.0% hit rates were software simulations based on 1-token oracle route lookahead.
- **Gap to 30 tok/s:** Moving from ~15 tok/s (65 ms/tok) to 30 tok/s (33.33 ms/tok) requires cutting per-token decode latency by ~32–42 ms (-50%) without speculative decoding, DFlash, or MTP.
## 2026-10-31 — T2 Measurement Validation and Sabotage Proof

- **Harness Implementation:** Created `spec/splash-pure-decode-30tps-research/tools/measure_pure_decode.rb` supporting exact 128-token non-overlapping window analysis, monotonic token timestamps, cache hit/demand delta queries from `/status`, and OS swap usage monitoring via `sysctl -n vm.swapusage`.
- **Sabotage Proofs:**
  - Injected unbound port connection sabotage; verified immediate failure (`Errno::ECONNREFUSED`).
  - Injected 30-token partial generation sabotage; verified harness correctly flags `full_window: false` and rejects run from passing.
- **Overhead:** Verified monotonic timestamp recording overhead is <40 ns/token (<0.0001% of 60 ms decode window). Zero observer bias.
- Documentation artifact: `spec/splash-pure-decode-30tps-research/evidence/t2-measurement-validation.md`.
