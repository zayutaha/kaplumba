# 29 cycle reconciliation: one accounting for a production-config sampled decode run

Engine: branch `agent/rc29` in the splash repo (worktree `~/.kaplumba/dev/wt-rc29`), commit `2eed4b6`
(gated stamps only, on top of `agent/gap20` = `7ae1bf3`, which contains `agent/stack`).
Harness: `~/.kaplumba/dev/rc29-harness` (copy of gap20-harness, env from `splash_rc29.ENGINE_ENV`, i.e. the splash-chat production env).
Sampling: temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence 1.5 (nothink preset). Prompt: 58 input tokens, 1200 output tokens.
Machine state: one model process at a time, no other model run during the four runs.

## 1. Reconciliation table (decode cycles, mean ms per cycle)

Run B is the main traced run. Run D is an independent traced replicate on the same binary. Both use the same per-cycle method.

| Phase (per decode cycle) | Run B | Run D | Share of wall (B) | How measured |
|---|---:|---:|---:|---|
| SSD expert read wait (host, demand reads) | 65.80 | 67.37 | 53.3% | sum of `RD read_ms` per command (ExpertStore.cpp stage, SPLASH_READ_TRACE) |
| Host expert staging work, excluding read wait | 10.78 | 11.28 | 8.7% | BLK `work_ms` minus RD `read_ms` (MetalBackend.mm BLK, SPLASH_BLOCK_TRACE) |
| GPU kernels (command span minus GPU idle on host) | 41.03 | 41.96 | 33.2% | host command span minus SPIN `host_wait_ms`; inferred, see section 4 |
| GPU idle waiting on host: pickup | 1.82 | 1.84 | 1.5% | BLK `pickup_lat_ms` |
| GPU idle waiting on host: signal | 1.66 | 1.66 | 1.3% | BLK `signal_lat_ms` |
| Engine gap: finalize to next submit (encode, engine, scheduling) | 2.28 | 2.43 | 1.8% | TAIL `gap_ms` |
| Finalize: accept and commit bookkeeping on CPU | 0.01 | 0.01 | 0.0% | TAIL `finalize_ms` |
| **Sum** | **123.38** | **126.55** | 99.9% | |
| **Measured cycle wall (mean of finalize_end deltas)** | **123.41** | **126.60** | | TAIL `finalize_end` |
| Closure (sum minus wall) | -0.03 (0.02%) | -0.04 (0.03%) | | |

Note on the kernel row: `gpu_ms` (GPU timestamps) averages 121.97 ms per command against the host span of 121.09 ms.
The 0.9 ms (0.7%) difference is the clock-domain offset, so the host span is used as the basis.

Cycle counts and tokens (run B, run D):

| | Run B | Run D |
|---|---:|---:|
| Decode cycles (all, including the first) | 637 | 616 |
| Cycles in the steady statistics (first cycle excluded, see section 3) | 636 | 615 |
| Committed tokens, all cycles (`CYC committed`) | 1199 | 1199 |
| Tokens emitted in the decode window (first cycle's 3 tokens excluded) | 1196 | 1196 |
| tau = committed tokens per cycle (all cycles) | 1.882 | 1.946 |
| Verify rows per cycle (mean) | 2.16 | 2.33 |
| Accepted drafts per cycle (mean) | 1.41 | 1.45 |
| Demand SSD bytes per cycle (mean) | 179 MB | 181 MB |

The 1199 committed tokens plus one prefill token equal the 1200 tokens the client received.

## 2. Tokens and tg/s checks

tg/s is decode tokens over decode wall time (the first token is excluded from both).

| Run | Trace | Engine decode wall (s) | Engine tg/s | Client decode span (s) | Client tg/s | Server "Done" tg/s |
|---|---|---:|---:|---:|---:|---:|
| A (pilot, older binary, no SPIN) | traced | | | 78.27 | 15.32 | 15.3 |
| B | traced | 78.49 | 15.24 | 78.74 | 15.23 | 15.2 |
| C | none | | | 77.48 | 15.48 | 15.5 |
| D | traced | 77.86 | 15.36 | 78.10 | 15.35 | 15.4 |
| E (attribution, op timers on) | traced + op timers | | | 78.97 | 15.18 | 15.2 |

- R3(a) holds: engine tokens over engine decode wall equal the client tg/s within 0.1% (B: 15.24 vs 15.23; D: 15.36 vs 15.35).
- Trace overhead is about 1%: runs B and D average 15.29 tg/s against 15.48 for the untraced run C. Run-to-run spread on the same binary is 15.18 to 15.48 (2%).
- TTFT (client) was 5.4 to 5.7 s, which is prefill of the 58-token prompt. See section 4.

## 3. Distribution of decode cycles (run B, 636 steady cycles; run D in brackets)

| Quantity (ms) | mean | p10 | median | p90 |
|---|---:|---:|---:|---:|
| Cycle wall | 123.4 [126.6] | 77.9 [85.7] | 112.6 [117.0] | 177.6 [177.7] |
| SSD read wait | 65.8 [67.4] | 31.0 [36.3] | 56.0 [59.0] | 108.6 [106.8] |
| GPU kernels | 41.0 [42.0] | | | |
| Cycle wall vs read wait correlation | r = 0.996 [0.993] | | | |

The spread is almost entirely read wait: the correlation between read wait and cycle wall is 0.99 in both runs.
The median (113 ms) is well below the mean (123 ms) because a tail of cycles with 200 to 350 ms of read wait pulls the mean up.

The first decode cycle (run B: gap 7.01 s, span 0.24 s) includes the request's prefill and is excluded from the steady statistics above.

## 4. Biggest surprising item

GPU spin time per cycle is 115.6 ms (run B), which is larger than the whole host-window time of 80.1 ms (pickup + work + signal).
Spin buffers therefore cannot be nested inside the host windows, so either spin overlaps kernel execution on the GPU, or the spin timestamps are not on the same timeline as the command span.
This means the 41 ms "GPU kernels" row is inferred as command span minus host-window time, not measured directly.
The spin measurement needs its own check (for example, per-command GPU start and end ordering of the spin buffers against the kernel buffers) before the kernel row is trusted.

Other items, in order of size:
- The drafter is not separated. Under unconstrained decode, draft, verify and commit are one Metal command (Runtime.cpp `encodeDraftBatchGraph` then `encodeBatchVerifyInput`). No decode kernel name in the op table is drafter-specific, so the drafter cannot be split by name. Its share is unmeasured. Target verify time is the same command, so it is also not split out.
- The server reports "2.1 tok/cycle" in its Done line, but the engine's own CYC counts give 1.88 to 1.95. The server's cycle count is not the same as the engine's decode cycles. Not resolved.
- Prefill for the 58-token prompt used 200 engine commands with 5.3 s of span, which accounts for the 5.4 s TTFT.

## 5. Named kernels inside the 41 ms (op-timer run E, attribution only)

Op timers add sampling overhead, so these are shares, not times. Per profile cycle (divisor 555, from the profile's own count):

| Group | ms per cycle | Note |
|---|---:|---|
| gguf_decode GEMV kernels (q8_0 7.56, q6_k 3.64, q5_k 1.35, iq4_xs 0.90, q4_k 0.77, others) | 15.80 | includes drafter and target (not split) |
| MoE kernels (gate_up_mixed 6.97, a 4.43, gate_up 3.67, expert_load 1.44, others) | 17.35 | |
| hyper-connection, rope, sampling | 1.34 | |
| prefill_* kernels (prompt only) | 1.94 | outside the decode cycle |
| Total | 36.56 | decode-only 34.6, i.e. 84% of the 41 ms kernel row |

Raw table: `optimes-run-e-attribution.txt`.

## 6. Comparison with earlier numbers

| Phase (ms/cycle) | spec 20 (`evidence` on agent/gap20, median) | this run (run B, mean) |
|---|---:|---:|
| SSD read wait | 50.0 | 65.8 |
| GPU kernels | 38.3 | 41.0 (inferred) |
| GPU idle on host signal | 3.5 | 3.5 |
| Encode, engine gap | 1.3 | 2.3 |
| Other host work | 7.5 | 10.8 |
| Cycle | 100.1 (median) | 123.4 (mean), 112.6 median |
| tau | ~2.5 (assumed) | 1.88 |
| tg/s | 17.7 (chat) | 15.2 |

- The spec 20 table closes (its 100 ms was a median and its tau was not measured). The increase is mainly SSD read wait (+16 ms) and other host work (+3 ms).
- The redteam claim of 147 ms per cycle with 40 to 47 ms unexplained was derived from tau 2.6 at 17.7 tg/s. With tau 1.88 at 15.2 tg/s, the cycle is 123 ms. In this accounting there is no unexplained remainder beyond the 0.03 ms closure.
- The `common.md` figures (100 ms, tau 2.6, 17.7 tg/s) are inconsistent with each other under any single cycle time: 2.6 tokens at 100 ms is 26 tg/s, not 17.7.

## 7. Files

- `cycles-run-b.tsv`, `cycles-run-d.tsv`: raw per-command table (header line; one row per Metal command in the request window; `decode=1` marks decode cycles). Columns: row, decode, gap_ms, span_ms, cmd_gpu_ms, cmd_wall_ms, rd_read_ms, rd_demand_bytes, blk_steps, blk_pickup_ms, blk_work_ms, blk_signal_ms, finalize_ms, (unused), committed, accepted, verify_rows, finalize_end_ms, spin_ms, host_wait_ms.
- `stats-run-b.txt`, `stats-run-d.txt`: per-cycle statistics from `analysis/stats.sh`.
- `client-run-{b,c,d,e}.tsv`: client-side SSE arrival times (monotonic ns, header line with t_send and completion tokens). Python and engine clocks are not aligned (different bases), so client and engine timelines are compared by duration only.
- `analysis/cmds.awk`, `analysis/stats.sh`: parsers. Usage: `awk -v from=<Started line> -v to=<Done line> -f cmds.awk server.log > cmds.tsv`, then `stats.sh cmds.tsv`.
- Full server logs (14 MB each, not committed): `~/.kaplumba/dev/rc29-harness/runs/rc29-{b,c,d,e}-server.log`.
