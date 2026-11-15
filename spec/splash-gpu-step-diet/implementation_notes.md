# implementation notes — splash-gpu-step-diet

## 2026-11-15 implementer session (Sonnet) — verdict: KILL, no code change worth keeping
Env: worktree ~/.kaplumba/dev/wt-gpu-diet (branch agent/gpu-diet from agent/stack f9a6381), `make -j8`. The CYC/TAIL/BLK/RD/SPIN stamp commits from
agent/rc29 (133fe20 00ea228 89c9b12 f2ecbc3 2eed4b6) were cherry-picked (they were NOT in agent/stack); 274ad2a adds LD/RD sub-stamps
(SPLASH_READ_TRACE=1: LD pre/route/stage/post, RD finish_ms/issue_ms). All env-gated, no behaviour change.
Harness: bench/{ssd_run,abab,ident}.py retargeted to wt-gpu-diet; bench/analysis/{cmds.awk,stats.sh} from rc29-harness. Run: `python3 bench/ssd_run.py c 1 <out> SPLASH_TAIL_TRACE=1 SPLASH_BLOCK_TRACE=1 SPLASH_READ_TRACE=1`.
GOTCHA: do not launch abab.py with `nohup ... &` from a tool call that is also backgrounded: it started TWO runners (two servers, same port); killed all and reran clean.
GOTCHA: run-to-run variance is large (same binary 10.4 cold first run, 13.4, 15.2, 16.2); the first run after idle was 10.4 tg/s. Discard a cold first run.
GOTCHA: abab.py footprint reads `footprint` rounded GB (15360 = "15 GB") for every run: footprint NOT measured at 1 MB resolution. No allocation changed, so no memory change by construction.

### R1 breakdown, one traced run (evidence/t1-trace2, 15.24 tg/s, 619 decode cycles, mean ms/cycle)
| bucket | ms | how |
| host-step window = pickup 1.74 + work 64.21 + signal 1.74 | 67.70 | BLK |
| GPU-only span (span 107.09 - host window) = kernels not overlapped with a host step | 39.38 | CMD/SPIN |
| engine gap finalize->submit | 2.26 | TAIL |
| finalize | 0.01 | TAIL |
| sum | 109.35 vs wall 109.38 (0.03%) | closes |
Inside the host-step work (run t1-trace3, 13.43 tg/s slow-disk run, per cycle): demand finish() wait 50.4 ms, issue->finish (early-ahead planning and again-prep, runs while reads are in flight) 26.8, pre-read (stage start to first read issue) 0.18, route 0.43, post-stage planning 0.16, LD/RD stamps 51.5 loads/cycle.
R1 amendment (D1): pre-read host staging = 0.18 ms/cycle << 6.2 ms threshold => candidate (d) REJECTED (the pre-read planning the D1 note assumed is already tiny; the large ~27 ms host planning is issue->finish, i.e. already under the reads).
GPU kernel time by category (op timers, 579 decode cycles = 27792 loads / 48 blocks; evidence/t1-bucket-table.txt; op timers inflate small dispatches):
| category | ms/cycle | dispatches/cycle |
| MoE routed expert kernels (gate_up + down) | 16.68 | 94 |
| dense GGUF projections (q8/q6k/q5k/q4k/iq4xs/af4/bf16) | 15.22 | 233 |
| expert copy/repack into slots | 2.59 | 63 |
| hyper-connection | 1.55 | 256 |
| GDN scan/prepare/gate | 1.11 | 70 |
| attention + indexer | 1.01 | 62 |
| router/route/gather/group/combine | 0.92 | 125 |
| float projections | 0.86 | 63 |
| other | 0.08 | 8 |
| total | 40.01 | 974 |
Op-timer total 40.0 ms matches span-minus-host-window 39.4 ms. Drafter is inside the same command (not separable). The 109 ms cycle is therefore ~40 GPU kernels + ~68 host-step window (of which ~half is blocked on SSD finish, the rest planning that overlaps reads and fixed pickup/signal latency 3.5) + 2.3 gap.

### R2 ranking and why nothing was built
- (a) dense fusion: fused decode dispatches already exist (LinearGguf.cpp fusedSegments: qkv|z|ab, q|k|v, gate/up one pass). 233 remaining dispatches are o-proj/shared-expert/down etc. of mixed quant formats; ideas-25tps/19 measured isolated q8 at 182-240 GB/s and a pf2 variant 0%. Upper bound if all dense ran at 182 GB/s: ~1.9 GB/cycle -> 10.6 ms vs 15.2 = <=4.6 ms (4%), and launch overhead is the cost, not kernel speed. Would need a multi-format grouped kernel; estimated gain < 5% gate. Not built.
- (b) host round trips: pickup+signal 3.5 + gap 2.3 = 5.8 ms (5.3%) is the whole prize and is per-host-step latency (~36 us x 2 x 48 steps) already mitigated by HostStepGpu::Awake spin; removing it means removing the 48 expert-load host steps. Not built.
- (c) MoE kernel efficiency: 16.7 ms for ~1.5 GB of expert bytes/cycle (718 routed x 2.1 MB slot) = ~90 GB/s (estimate, bytes from status counters, not per-dispatch). Existing tile variants exist behind SPLASH_MOE_TILE; A/B measured below. nm variant was already killed (spec/splash-moe-nonmma-decode: +9% slower).
- (d) rejected by measurement (above). GPU/expert overlap is already on (EXECUTION=overlap).

### T6 ABAB (evidence/t6-moe-tile.log, sampled 1024 tok seed 42, 3 interleaved pairs, arm c config, SPLASH_MOE_TILE variants)
base (staged) median 15.42 (15.29-15.95); staged_c128 15.48 (15.45-15.86, +0.4%); staged_b2 15.16 (14.84-15.21, -1.7%); staged_b2_c128 15.03 (14.91-15.08, -2.5%). All inside spread; none >= +5%. KILL all.
Identity (T5) not run: nothing passed the speed gate (and no flag is proposed), so identity/sabotage is moot. T7: kill; ~/.kaplumba/bin/stack/splash NOT redeployed, no backup made.
Branch agent/gpu-diet keeps only the env-gated stamp commits (not merged into agent/stack).
