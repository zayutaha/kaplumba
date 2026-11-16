# Tasks — spec/ideas-25tps/56

- [x] T1 (Dual-Engine CPU Prefill Split Integration): Integrate `CpuPrefillSplit` into `wt-gpufloor` with dense-only filtering, fixed 12% column partition, pre-allocated 128 MB shared buffer, and 5 ms latency fallback guard. Verify clean build with `make build/splash build/splash.metallib`. (Done in `wt-gpufloor` commit `257e9d6`)
- [x] T2 (Greedy Identity Verification): Run `ident.py` across all standard test prompts (`short`, `chat4`, `mid`, `paste5k`) to verify 4/4 exact bit-for-bit greedy md5 matches against base reference engine. (Done: 4/4 exact matches in `evidence/ident_t2/t2_dualengine.json`)
- [ ] T3 (Sabotage Sensitivity Verification): Deliberately corrupt the CPU slice (e.g. shift output values by 1.0f) and confirm that `ident.py` detects the failure on all prompts per AGENTS.md §3.4. Revert to clean build.
- [ ] T4 (End-to-End Speed & Footprint Benchmark): Run 2-round interleaved ABAB benchmark comparing pure GPU baseline vs Dual-Engine CPU+GPU on 4.7k and 7.2k prompts. Measure TTFT reduction, tok/s, and verify peak physical footprint remains ≤ 15.4 GiB and multi-turn decode latency is unimpaired.
