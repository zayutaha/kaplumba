# Implementation notes

## 2026-10-31 — Spec drafting

- User confirmed target 30 tok/s sustained for sampled Splash Qwen3.8-Flash-Next IQ2_XS chat through 16K total context; temperature 0.7, top-k 20, top-p 0.8; 128/512/1024/4096 generation; no DFlash, MTP or speculation. User permits current int8 KV, SSD fetches, temporary instrumentation and model runs; requires 18 GiB guard and zero swap growth. Research and proposed plan only.
- Per confirmed measurement proposal, sustained is each consecutive non-overlapping 128-token window; fixed-seed output identity and unchanged target routing preserve quality. The user permitted SSD fetches and did not request a separate cache hit threshold, so cache rate is a measured diagnostic.
- `spec/splash-expert-cache-large-scale-99/tools/batch_runner.rb` uses a synthetic router, fixed 70 ms/token and perfect next-step routing. Its handover's 500-session 100% result does not establish live cache performance or throughput.
- `spec/splash-expert-cache-99-research/tools/verify_acceptance_parity.rb` replays recorded traces with fixed 70 ms/token and next-step routes. Its hit-rate table is a timing simulation; investigate separately whether output-parity evidence is live.
- `/private/tmp/splash-t10a-slot-trace` and `/private/tmp/splash-t10c-buffer-build/splash` existed at draft time; the integration note identifies them but provenance and current deployment have not been verified. These paths are ephemeral. No model run, profiler measurement, or speed claim was performed for this spec.
- User's 15 tok/s was attributed to the cache test; that runner hardcodes 70 ms/token, so it is not a measured live baseline.
- The recorded Splash checkout was dirty at draft time: modified runtime, predictor, MoE and test files plus untracked research files. `git -C /private/tmp/splash-t10a-slot-trace status --short` shows the full list. Its HEAD `f281612` alone does not identify the binary's source; capture a full diff and untracked-file hashes before treating it as reproducible.
- User requested an explicit implementation-value gate: compare measured end-to-end gains against noise and engineering/maintenance costs, assess combined feasibility against 30 tok/s, and recommend further experiments or rejection when evidence is insufficient. No live performance measurements have yet been made.
