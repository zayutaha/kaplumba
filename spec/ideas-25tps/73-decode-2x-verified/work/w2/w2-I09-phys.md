verdict: KILL

killing fact (if KILL): pre-read host staging = 0.18 ms/cycle MEASURED (589 cycles, 30,336 LD events; `issue->finish` planning 26.84 ms already runs under in-flight reads), vs the 6.2 ms/cycle (5%) gate and I09's claimed 10.78 ms removable — `spec/splash-gpu-step-diet/evidence/ld-split.txt:1-2`, `spec/splash-gpu-step-diet/implementation_notes.md:19-20` (R1 amendment: "candidate (d) REJECTED"). The exact mechanism (D1: move pre-read planning before/under the first demand read) was already killed on this number: `spec/splash-overlap-expert-wait/implementation_notes.md:8-9,57,66-67`; recorded dropped in `work/w1c/IDEAS.md:112`.

recomputed gain (physics angle): I09 arithmetic: 168.2−10.78=157.4 ms/cycle → 1000·2.055/157.4 = 13.06 tok/s (+7.1%) — DERIVED, but the 10.78 ms is the @15 GB ledger's total host staging (FACTS.md:45), NOT 10.7 GB (NOT FOUND, FACTS.md:48), and is mostly overlapped. Using the measured serial pre-read part: 168.2−0.18=168.02 → 1000·2.055/168.02 = 12.23 tok/s (+0.03, ~0). Even removing ALL genuinely serial host (pickup+signal 3.48 + gap 2.28 + pre-read 0.18 + route 0.43 + post 0.16 ≈ 6.5 ms): 168.2−6.5=161.7 → 12.71 tok/s (+0.5). Hard ceiling: delete the entire fixed GPU+host term G=32.73 ms → floor SSD leg = 971.2 MB/cyc·0.699/4.84 = 140.2 ms/cyc → 1000·2.055/140.2 = 14.7 tok/s (frame.py h=1, FACTS.md:138); 140.2 ms/cyc alone > 84.25 ms/cyc needed for 24.4 (FACTS.md:32) — DERIVED. "Stacked 16.65 @R6.69" double-counts R (separately capped co-condition, FACTS.md:139) and assumes uncalibrated h≈0.33 (frame.py:6-7 "NOT calibrated"), and still misses 24.4.

what would prove it offline: n/a (KILL). To re-open, a 10.7 GB LD/RD-stamp run would have to show pre-read (stage_total−read) > 6.2 ms/cycle; the 15 GB trace measured 0.18 and the 10.7 GB cycle is longer (smaller share) — kill strengthens.

notes:
- The function I09 targets is `ExpertStore::Impl::load` (ExpertStore.cpp:3305-3410, wt-59-t4i); its staging/planning already overlaps reads via early-ahead (`splash-overlap-expert-wait/implementation_notes.md:22-27`).
- "overlap vs full" already ~0% (11.330 vs 11.331 tok/s, same source:51): shipped overlap already realises the overlap I09 proposes.
- Bytes/token unchanged (0 MB delta): I09 cannot touch the binding SSD leg (472.6→472.6 MB/tok, 140.2 ms/cyc SSD floor).
- Source reports already rate this family dead: w1-L27-cont.md:91-99 (kill high confidence), w1-L27-phys.md:32-38,67-73.
- No exactness issue (pure host reorder); killed on magnitude/history, not correctness.
