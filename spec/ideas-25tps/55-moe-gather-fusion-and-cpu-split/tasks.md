# Tasks — spec/ideas-25tps/55

- [x] T1 (Default Engine Speedups): Set in-code defaults for GPU copy (`SPLASH_RESIZE_GPU_COPY=1`), paired MoE (`SPLASH_PREFILL_MOE_LIST=2`), carried read-ahead (`SPLASH_PREFILL_CARRY_AHEAD=1`), live-last layer (`SPLASH_PREFILL_LIVE_LAST=1`), and staging places (`320`) in `wt-gpufloor`. Verify clean build. (Done in `wt-gpufloor` `fff1c9d`)
- [x] T2 (Identity Verification of Defaults): Run `ident.py` without extra flags to verify that the out-of-the-box engine produces 4/4 exact md5 matches. (Done: 4/4 exact matches on short, chat4, mid, paste5k)
- [ ] T3 (Sabotage Verification): Deliberately sabotage one of the default paths and confirm that `ident.py` fails with 100% sensitivity per AGENTS.md §3.4. Revert to clean build.
- [ ] T4 (End-to-End ABAB Speed & Memory Verification): Run 2-round interleaved benchmark comparing default engine vs prior baseline. Confirm paste5k TTFT ≤ 12.55 s, flat peak footprint ≤ 15.42 GiB, and intact multi-turn decode latency.
