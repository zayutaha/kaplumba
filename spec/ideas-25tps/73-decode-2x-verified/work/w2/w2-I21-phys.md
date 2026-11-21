verdict: SURVIVES (byte-free core) — but the claimed +10% magnitude does NOT survive; the "extra sibling node" sub-mechanism dies.

killing fact (if KILL): N/A for the core. Two bounded kills: (1) the ×1.10 τ is a W=4 artifact — τ(k=1,W=4)=2.3716→τ(k=4,W=4)=2.6093 (`/Users/zayaantaha/.kaplumba/dev/wt-70-t7/out/summary.md:29`), but the shipped adaptive verify averages ≈2.3 rows (FACTS.md:10,15), where T7 gives only +4.2–7.5% (W=2: 1.7131→1.7842, W=3: 2.1329→2.2919 — summary.md:13,20-22,27-28); (2) the "byte-gated extra sibling node" adds a verify row = +12.3 MB/layer ≈ +283 MB/cycle SSD (work/w1/w1-L10-arch.md:10), which collapses the 23.1 stack to ≈17 tok/s.

recomputed gain (physics angle): frame `wall = G + B(1−f)/R`, G=32.73 ms, R=4.84 GB/s, f=0.301, B=MB/tok×τ (FACTS.md:131-133, model/frame.py:9). RRSw keeps the row set ⇒ per-cycle bytes B flat (971.2 MB), io=140.3 ms, wall=173.0 ms unchanged; only τ rises, so tok/s = 1000τ/wall scales linearly.
  • Claimed ×1.10: τ 2.055→2.261, x 472.6→429.6 MB/tok, 11.88→13.07 tok/s model (12.19→13.41 from measured base); on 23.1 stack (h=1,R=6.69,x=414 MB/tok,B=851 MB,io=88.9 ms) → 25.43 tok/s. Arithmetic is CORRECT under the claim.
  • Realizable at ~2.3 rows: τ lift +4.2–7.5% ⇒ 12.4–12.8 standalone, 24.1–24.85 on stack — the lower half MISSES the 24.4 GO gate. Anchor derivation: τ'=1+1.10(τ₀−1)=2.16 ⇒ +5.1% ⇒ 24.31 on stack. — DERIVED.

what would prove it offline (if SURVIVES/UNSURE): replay `draft_reference.bin` with `wt-70-t7/bench/multicand_bound.py` restricted to the shipped preset (T=0.7/top_p=0.8, ~2.3 rows) to get τ(k=1)/τ(k=4) at W=2,3; assert Δunion=0 on routes.jsonl; feed the ratio into frame.tps() with B flat.

notes:
- Δunion=0 is the only reason the core survives; adding any sibling row reintroduces D15's union blowup (FACTS.md:119) — the byte-gated sub-mechanism must be stripped or proven union-flat.
- Adaptive-verify interaction: higher acceptance makes the logistic row chooser likely pick FEWER rows, shrinking both the τ lift and the byte cut; unmeasured, pushes toward the low end (~+5%).
- Page-cache L2 f and read-ahead are unchanged (same experts/cycle); higher τ means fewer cycles, slightly cutting the 10.7 ms/cycle seam idle (FACTS.md:162) — helps.
- τ lift is from a @15 GB dataset (FACTS.md:104-106), W≥3 cells are ESTIMATE, positions 5–7 never live-verified (summary.md:3): no measurement at the shipped 10.7 GB config exists.
- Cost is negligible: +k fp32 compares/gathers in sampling.metal:1649-1672 and a few KB uniforms — <<1 ms against 41 ms GPU/cycle (FACTS.md:43).
