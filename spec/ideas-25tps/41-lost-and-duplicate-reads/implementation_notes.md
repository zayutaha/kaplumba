# implementation notes — 41

## 2026-11-15 Phase A (offline, cap4 only; cap1/2 use an older record format, cap3 is depth-3, cap5 has no ssd.csv)
Scripts: evidence/a3_bytes.py, evidence/a12_dups.py (run with PYTHONPATH=~/.kaplumba/scratch/r38 for ptparse). cap4 = 1024 sampled tok, 607 cycles (cycles 1-2 are prefill-related: 127-token prompt, TTFT 17.8 s). MB/token uses 1024 tokens.
### h3 (unattributed bytes) -- EXPLAINED, not a decode cost
spec 38's an5 attributed every demand read to the preceding cycle; reads in the 14-19 s gap after cycle 2 (and 3.4 GB after cycle 1) are PREFILL reads of the prompt.
Demand bytes by class: needed by routed experts 84.1 MB/token | in-cycle not needed 0.8 | prefill/gap 36.1 | before cycle 1 21.9 (prefill too). Decode demand = 84.9 MB/token, of which 99% needed.
The "~120 MB/token floor" used 1.4 MB/expert; real expert = 2.0 MB (median demand-only unpredicted, p10-p90 1.56-2.34). Floor = ~150 needed-nonresident/cycle x 2.0 MB x 607/1024 = ~177 MB/token. Live total 213 - 177 = 36-40 = the unused speculative bytes (39.9). Nothing is unattributed in decode.
### h2 (duplicate reads) -- REFUTED: 0 MB/token
Class-2 experts with both a spec row and a demand row (4,135): S 3.54 + D 4.71 MB/token = 2.0 MB/expert; (S+D)/full median 1.00, p99 1.16, none >1.25. These are piece-level splits (some pieces read speculatively, rest demand), not re-reads. Naive S+D-full "dup" estimate 7.9 MB/token is size variance only (a positive-bias artifact of using the median size).
### h1 (never started) -- confirmed mechanism, bytes unchanged, tiny time ceiling
Class-2 (predicted, not ready), 33,987 experts: in-flight-only 16,946 (49.9%), never-started 12,852 (37.8%), both 4,135 (12.2%), neither 164. 100% of them are in the issued plan I, so 'never started' = planned, still queued, then pulled out: stage() (ExpertStore.cpp ~1838-1843, 7b38449) calls readers->cancelScheduled() on every unadmitted piece of a routed speculative expert, then the unread pieces join `now.pieces` as demand (~1880-1890). (The halt at load(), ~3329, is a no-op on scheduled batches except cancelQueuedScheduled; same effect.) So correct predictions are ALREADY promoted to demand, not lost; they are not re-read (bytes identical).
Per-expert ready time after route(b) (p50/p90 ms): in-flight-only 0.25/0.55; never-started 1.29/2.27; both 2.33/4.47; unpredicted 1.55/4.19. Never-started gains only 0.26 ms over unpredicted.
Counterfactual (sum over blocks of max ready-after-route per cycle; now 41.7 ms/cycle): never-started made in-flight-like saves 2.0 ms/cycle (1.8% of ~110 ms); ALL class-2 made in-flight-like saves 12.3 ms/cycle (this is spec 39's lever, early submit); unpredicted experts (class 3, 17,327) keep the max high so the never-started fix is capped.
MB/token for h1: never-started demand bytes 25.9 (+4.7 'both') -- bytes that move from spec to demand queue, not extra bytes.
### Verdict: KILL Phase B. Ceiling for h1 is 2.0 ms/cycle (+1.8%) < the +3% keep bar even if perfectly realized; h2 and h3 have nothing to fix in decode. No engine edits, no worktree created, nothing deployed. Spec 39 untouched.
Caveats: one capture (cap4); timing is route-to-read-end per expert, ignores device contention changes; counterfactual cap 0.25 ms = in-flight median. Coverage claim here is analytic (no engine test), so no sabotage test applies.
