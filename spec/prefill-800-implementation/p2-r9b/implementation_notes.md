# P2 R9b implementation notes

No implementation or verification has occurred. Spec prepared 2026-11-17 from the reviewed coordinator plan and spec 58 T10b notes. Start only after the coordinator assigns this work package and points to the committed P0 evidence and P0/T11 source worktree. Keep this log current; record exact route vectors, byte counts, timeout/precompile details, commands, commits, and negative results.

## T2 GPU per-route comparison (2026-11-17)

Scope stayed at T2: no model load, model/server run, T3 integration, or timing gate. Build used `build-p2`; all build/GPU commands ran through gpujob. The P0 vector was `2048,2048,603` (N=4699). For the listed m32l study, commands included `SPLASH_MOE_TILE=staged`; otherwise iq4nl selected the register tile and did not provide the required `moe_expert_gguf_m32l_*` functions. Identical gate/up/down formats use the non-mixed m32l kernel names.

### Build and precompile

Build command:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- make -j8 BUILD=build-p2 build-p2/splash.metallib build-p2/engine-tests/moe-m32-probe`

Build passed after correcting the new Makefile target to set `BUILD_CONFIG := $(CONFIG_DIGEST)`. Successful build log: `evidence/p2-r9b/build-probe-success.gpujob.log`.

Final precompile command:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_PRECOMPILE=1 MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Outcome: `PRECOMPILE READY: 24 pipeline dispatch variants, no command buffer submitted`. The dispatch list included chunk routing, `moe_gather_rows_list`, `moe_expert_gguf_m32l_gate_up`, `moe_expert_gguf_m32l_a`, merged routing, and `moe_gather_rows_list_merged`; no unrelated pipeline family was added. Observed gpujob wall time was about 15 seconds including wrapper startup/queue. Log: `evidence/p2-r9b/iq4nl-all-formats-precompile-sabotage-off-final.gpujob.log`.

### Per-format commands and results

Commands used this template, one gpujob at a time:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 FMT FMT FMT`

For sabotage, the same command added `SPLASH_MOE_MERGED_SABOTAGE=1`. For revert, sabotage was omitted. The argv order is rounds, gate, up, down.

| Format | A vs A2 determinism | C merged vs A today | Sabotage result |
|---|---|---|---|
| iq2s | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120187953 of 120294400 differ [PASS] |
| iq3s | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120188125 of 120294400 differ [PASS] |
| iq4nl | BITWISE IDENTICAL, 0 of 120294400 bf16 elements differ | BITWISE IDENTICAL, 0 of 120294400 differ | SABOTAGE DETECTED, 120187523 of 120294400 differ [PASS] |

The sabotage diagnostic was `SABOTAGE DETECTED (<count> of 120294400 bf16 elements differ) [PASS]`; no run printed `SABOTAGE NOT DETECTED`. These mismatches came from `params.sabotage` corrupting the source token in `moe_gather_rows_list_merged`, not from changing an output after the expert passes. Every arm reported zero `routeRows/groupedRoutes mismatches`; the merged path routed one 4699-row group and gathered from the three separate chunk input buffers using chunk offsets. Probe output did not print a memory statistic.

After all sabotage runs, the revert command was:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

Revert passed: `C merged: BITWISE IDENTICAL (0 of 120294400 bf16 elements differ)`; A vs A2 was also 0/120294400. Log: `evidence/p2-r9b/per-route/iq2s-revert-check-sabotage-off.gpujob.log`.

### Probe defects corrected and dead ends

- Replaced the old “C merged” one-N-row chunk arm with one N-row routing/grouping pass; its merged gather reads separate chunk buffers, then one listed gate/up and down pass runs over group tiles. Per-route output indexing maps `token offset * topK + local route` and skips the shared route slot when reading routeRows.
- Removed the old post-hoc `outC[0]` flip. The sabotage flag now reaches `params.sabotage` in the real merged gather source selector. Added `total_rows` to the merged-gather ABI so sabotage wraps at N while chunk offsets continue to identify source buffers.
- The first corrected comparison had all 120294400 elements differ because the subset helper's fallback expert passes filtered descriptors by subset tags that this standalone study did not set. The probe now supplies explicit all-tile gather/pass lists and invokes the listed expert passes, which matches the m32l path and avoids subset-tag filtering.
- Initial probe-target build failed because its custom Makefile target had an empty build-config digest. After adding the target-specific digest, a later build caught probe-local `plans`/`cs` scope and unused-parameter errors; those were corrected. The final build passed.
- One precompile attempt set env vars before gpujob rather than inside its command, so the wrapper ran the default 2048-row benchmark instead. Its output is retained as `default-probe-env-placement-dead-end.gpujob.log`, excluded from T2 results; it inadvertently printed timing output. Correct precompile commands put env vars after `gpujob ... -- env`.
- iq4nl initially selected the register pipeline and reported `missing Metal function: moe_expert_gguf_sg`. Re-running precompile and the remaining arms with `SPLASH_MOE_TILE=staged` selected the requested listed m32l path.
- No command hit the post-precompile 120-second timeout. No memory value was printed by the per-route study.

Run stdout and gpujob logs, including setup dead ends, are retained under `evidence/p2-r9b/per-route/` and its parent directory. No task checklist was edited.

Exact probe invocations (each command was run separately through gpujob, in the order below; the sabotage form adds the env flag inside the wrapped command):

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq3s iq3s iq3s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Sabotage invocations used those same three commands with `SPLASH_MOE_MERGED_SABOTAGE=1` inserted after `SPLASH_MOE_MERGED=1`; the final revert invocation repeated the iq2s command without that flag.

Exact sabotage invocations:

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq2s iq2s iq2s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq3s iq3s iq3s`

`python3 /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/bench_common/gpujob.py p2 --timeout 3600 -- env MOE_PROBE_CHUNKS=2048,2048,603 SPLASH_MOE_MERGED=1 SPLASH_MOE_MERGED_SABOTAGE=1 SPLASH_MOE_TILE=staged ./build-p2/engine-tests/moe-m32-probe ./build-p2/splash.metallib 3 iq4nl iq4nl iq4nl`

Clarification on the env-placement dead end: the accidental default benchmark printed `graph GPU ms (median of 3): 38.582` and `replay total ms: 38.504`; it was not a T2 timing run and was not used for any decision. Its full output is retained in `evidence/p2-r9b/default-probe-env-placement-dead-end.gpujob.log`.
