# implementation notes — 32 agy-r42-verify

## V2 (offline, no model run) — done 2026-11-15
- Source: `~/.kaplumba/scratch/deep-oracle/trace-b0/routes.jsonl` (sha256 in `evidence/v2/trace_sha256.txt`; 40,560 `routes` records, 10 Nov, 468 decode cycles x 48 blocks). Same trace spec 17 used (`ideas-25tps/17-cache-policy-simulator/implementation_notes.md`).
- Script: `evidence/v2/v2_residency.rb` (copy of the replay used in scratch). Output: `evidence/v2/v2_output.txt`.
- Record layout (checked): `selected` = rows x (top_k+1) row-major, 512 = shared slot; decode records have rows=8, top_k=10.
- ASSUMPTION (not verifiable from trace): row 0 of each decode record is the anchor (committed) token, rows 1..7 are drafts.
- Replay: per-layer LRU, 93 slots/layer (spec 17 pool model), prefill warms unscored, decode scored by union per record.
- Results: draft-row expert resident 83.2% (1,307,794/1,572,480) vs anchor-row 86.6% (194,515/224,640); 87.1% of demand misses (202,857/232,982 unioned misses) are on experts used only by draft rows.
- MISMATCH: my LRU union-hit = 77.0%, spec 17 reports LRU 74.99% on the same accesses (both 1,013,398 accesses). Not resolved (touch-order variant gave 70.5%, also not 75.0%). Treat absolute MB as unreliable; relative shares are what this replay supports.
- Scale mismatch: this trace's LRU demand = 1,035 MB/cycle vs 179 MB/cycle measured in production (spec 29, run B). The trace is from an older engine/config, so absolute bytes do not transfer.
- Why the upper bound is not a go signal: the 87% figure assumes drafts could be re-routed to resident experts at zero acceptance cost. Required fields are missing from every trace found: (a) DFlash candidate lists and their logit margins (16 per position, `ExecutionGeometry.h:46`), (b) per-draft accept/reject, since `verify_rows` is constant `[3]` (spec 17 notes), (c) residency at the decision point in the production engine. Searched `spec/**` for draft-routing traces; none has these fields. The per-layer routes in `routes.jsonl` cover only the drafts that were actually verified.
- Verdict V2: cannot estimate the acceptance (tau) loss offline, so the requirement "estimate the saving with acceptance cost" is not met. Per the spec, stop. Recorded as NO-GO for offline evidence; a re-route experiment needs a live capture with candidate logits (not done).

## V1 (fixed3 vs prod ABAB) — DONE 2026-11-15, verdict KILL
- Protocol: 4 ABAB pairs (a1..a4 = `--verify-rows auto`, b1..b4 = `fixed3`), 1024 sampled tokens, seed 42, same prompt, same binary (see BINARY NOTE). Run via `evidence/v1/r42_run.py` (copy of scratch harness), one run per foreground call, because the first agent's abab.sh driver was killed. The disk lock was free for the whole resume; each run loaded in ~31 s and got the lock on the first try.
- Results (`evidence/v1/summary.txt`, medians in `evidence/v1/medians.txt`, client TSVs in `evidence/v1/runs/`):
  - client tok/s: prod 14.27, 14.06, 14.25, 14.38 (median 14.26); fixed3 13.38, 13.32, 13.35, 13.44 (median 13.37). fixed3 is -6.3%; ranges do not overlap (fixed3 max 13.44 < prod min 14.06).
  - tau (awk committed/cycle): prod 1.925, 1.917, 1.878, 1.899 (median 1.908); fixed3 2.024 in all four. fixed3 commits +6% more tokens per cycle.
  - ms/cycle (median cycle wall): prod 113.9, 115.1, 110.2, 111.1 (median 112.5); fixed3 133.5, 134.4, 133.6, 133.1 (median 133.6). fixed3 is +21 ms per cycle.
  - demand MB/cycle: prod 186.1, 187.8, 178.8, 182.0 (median 184.0); fixed3 234.5, 234.3, 234.0, 233.6 (median 234.1). fixed3 is +50 MB/cycle (+27%).
  - Per-row cost: this design cannot isolate a row cost. Crude arithmetic: +21 ms for +0.79 rows (3.00 vs 2.21 rows/cycle) is ~27 ms per extra row, including ~11 ms of extra demand I/O (50 MB at the ~4.5 GB/s disk rate). agy's "~2.5 ms per extra row" is not supported. A fixed1/fixed2 arm would be needed to isolate it; not run.
- Why it loses: the extra verified row raises tau by 0.12 tokens/cycle (+6%) but adds 21 ms to the cycle (+19%). Net tok/s goes down. Consistent with the spec 30 finding that the cycle is dominated by demand expert reads from SSD, which the third row inflates by 27%.
- Go/kill: KILL. Required go was fixed3 >= +5% non-overlapping; measured -6.3%, the opposite sign.
- Process notes: server logs (`runs/*-server.log`, ~13 MB each) are NOT committed; they live at `~/.kaplumba/scratch/r42-verify/runs/`. `r42_run.py` / `r42_summarize.py` still reference `~/.kaplumba/scratch/r42-verify` and `~/.kaplumba/dev/rc29-harness`; copies are in `evidence/v1/`.
- BINARY NOTE (carried over): the plan's `~/.kaplumba/bin/stack/splash` has no trace stamps, so tau/ms/MB-per-cycle need the wt-rc29 binary (`~/.kaplumba/dev/wt-rc29/build/splash`, commit 2eed4b6).
