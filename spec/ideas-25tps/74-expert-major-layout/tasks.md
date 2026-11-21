# Tasks — spec 74 (update after every task: status + commit hash)

- [x] T0 (058aa5e0; baseline median 11.38 tok/s [10.12–11.49], SSD fast6 4.13 GB/s, 746.6 MB/cycle) (coordinator) Gate 0 on today's layout: BASE ×3 sampled tg4 + 1 greedy (token reference) + 1 traced
  (`ssd_split.py` rate). Evidence `evidence/gate0/`. assert_config on every server.log.
- [x] T1 (4fbd2aa7; evidence/t1-layout.md: idx order down,gate,up → --order 1,2,0; max region 1.384 GB; no engine change) (Sonnet) Confirm the layout facts from the GGUF names and the .idx:
  - tensor order per block;
  - projection bytes per block;
  - that block regions are contiguous and non-overlapping;
  - the region size under the new placement equals the old one for all 48 blocks.
  Also read `ExpertStore.cpp` to confirm that no engine change is needed, that any .idx order is accepted, and what
  `SPLASH_PACKED_MERGE` requires. Output: `evidence/t1-layout.md` (path:line cites). No writes to the model dir.
- [x] T1b FAIL → STAGE STOPPED (NEAR1/FAR 0.999, NEAR/FAR 1.061; engine issues projection-major so expected live ≈0; see notes) (Sonnet, idle box only: no model, no keepers; the coordinator says GO) Re-run the P1b SSD test with the NEAR1 arm FIXED: 3 separate ~0.7 MB
  F_NOCACHE preads at adjacent offsets, not one merged 2.1 MB read. Use a copy of
  `73-decode-2x-verified/work/p1b/p1b-a/p1b_bench.py` placed in `bench/`; the real file is read-only. Pass: NEAR/FAR ≥ 1.06 with
  SABOTAGE ≈ FAR and no VOID arm (mincore residency ≈0 after each read). If it fails, STOP: the forecast is void
  (spec 73 PLAN S1a).
- [x] T2 (4fbd2aa7; 17 tests OK, re-run by coordinator; coordinator sabotage of block hash compare → 2 FAIL) (Sonnet) `bench/repack_expert_major.py` + `bench/test_repack.py` per plan §1/§3. All tests pass. Each
  safety test is shown to FAIL under its sabotage, with the observed failure recorded. Synthetic files only.
- [-] T3 NOT RUN (T1b fail) (Sonnet) Pre-pass hash of all 73,728 projections through the OLD .idx →
  `~/.kaplumba/models/splash-iq3-packed/experts.sha256` (read-only on the .bin). Record the wall time.
- [-] T4 NOT RUN (Sonnet, only after the coordinator says GO: idle box, T0 done) Run the forward repack in place, then the
  full verify, then the atomic .idx swap. Log to `evidence/t4-repack.log`.
- [-] T5 NOT RUN (coordinator) Post-repack: BASE ×3 + greedy identity + traced rate; compare with T0 per R6, then A-B-A if
  needed. Then write the verdict.
