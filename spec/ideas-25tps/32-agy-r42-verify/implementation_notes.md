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
