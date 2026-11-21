# P1b — full-span locality test on the ORIGINAL experts.bin (math mode, ONE helper; read-only, no new data files)

Read `work/p1/p1-a.md` first. It found that adjacency, not read size, makes reads fast: 3 adjacent 0.7 MB reads
≈ 1 merged 2.1 MB read ≈ 10.7–12.7 GB/s, vs ~6.0–6.3 GB/s for 3 far-apart reads. But its test files spanned only
6.36 GB. 12.7 GB/s exceeds the 6.69 GB/s ceiling measured on the full 51 GB file, and B's mincore residency swung
0→40%. This test removes both doubts by staying on the real 51 GB file.

Permissions: read-only access to `~/.kaplumba/models/splash-iq3-packed/experts.bin`, at most 40 GB read in total.
Write NO data files anywhere (scripts and logs only, in your job dir). RAM ≤1.5 GB. F_NOCACHE on every read fd.
Never load the model, run the engine or use the GPU. Reuse p1-a's mapping code (`work/p1/p1-a/check_mapping.py`).

Steps:
1. Residency map. mmap experts.bin read-only (do not touch the pages) and call mincore over it. Report the
   resident GB. Build the candidate set: decode expert-visits (block, expert) from `evidence/p0/trace.slots.jsonl`
   (stream it) whose 3 projection ranges are ALL non-resident, AND whose "near" span (step 2) is non-resident.
2. Arms, closed-loop, 8 threads, K in flight, same visit order as the trace, ≥8 GB read per arm:
   - FAR (today): per visit, 3 reads at the true gate/up/down offsets (≈360 MB apart, all 48 blocks).
   - NEAR (layout emulation): per visit, 3 reads with the same 3 sizes, back to back, starting at that visit's gate
     offset (they run into the neighbouring experts' gate data; that is fine, only the pattern matters).
   - NEAR-1: the same span as NEAR, as one read.
   - SABOTAGE: NEAR's 3 sizes, each sent to an independent random non-resident page-aligned offset anywhere in the
     file. It must come out ≈ FAR. If it does not, the test is broken and you must say so.
   Run FAR NEAR FAR NEAR FAR NEAR at K=7 (3 pairs, interleaved), then NEAR-1 and SABOTAGE at K=7, then FAR and NEAR
   at K=4 and K=12. Use DISJOINT visit subsets per arm-run, so no byte is read twice. Before and after every arm,
   mincore the ranges it read; any arm whose touched ranges end above 2% resident is VOID: rerun it on fresh visits.
3. Span check: repeat one NEAR and one FAR at K=7 restricted to the 6 blocks p1-a used (0,1,2,18,22,38). This shows
   how much of p1-a's 12.7 came from the small span.
4. Report a table (arm, K, GB read, GB/s, p50/p90 ms, residency after), the medians and spreads, FAR vs NEAR ratio
   at K=7, and the DERIVED cycle effect with FACTS §P0: 742 MB physical/cycle, 175 ms busy at a live 4.25 GB/s,
   25 ms idle. Scale the live 175 ms by FAR/NEAR. Do not use absolute replay rates for the live number.
   Verdict: `PROVEN <ratio>` only if SABOTAGE ≈ FAR (within 10%), NEAR > FAR by more than spread, and no VOID arms
   remain.

Output: `work/p1b/p1b-a.md`; scripts and logs in `work/p1b/p1b-a/`.
