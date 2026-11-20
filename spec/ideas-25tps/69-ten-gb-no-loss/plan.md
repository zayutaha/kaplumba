# Plan — 69
1. Measure first (T1–T2): ledger + arena sweep. Knobs: expert-memory MiB (9200M cap in handover), slot count.
   Footprint from /usr/bin/time -l only (never peak_resident_pages_bytes, AGENTS §10.3).
2. Free reclaim (T3): each candidate behind an env flag, ABAB vs off, ledger delta + tg/s.
   Touchpoints: prefill scratch owner, embedding loader (weights.rs), ExpertStore read path (F_NOCACHE to stop
   page-cache double copy), Metal buffer sizing, draft loader.
3. Give reclaimed MB back to the arena only if under 10 GB; otherwise bank it.
4. Smarter cache (T4) at the 10 GB point: next-use eviction + hot-set pinning (spec 38 work); then prefetch (T5).
5. Combined gate (T6): A1–A4.
Risks: kept/ready gains already plateaued in spec 38 ("Belady caps eviction"); if R4/R5 give <1 tok/s, the
remaining gap must come from R3 bytes put back into arena. Fallback: report the best ≤10 GB point + curve.
Mapping: R1→T1, R2→T2, R3→T3, R6→T3d, R4→T4, R5→T5, A*→T6.
