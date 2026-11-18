# Tasks
- [ ] S1a expert-kernel microbench variant (agy, wt-64b)
- [x] S1a+S1a2 KILLED (4ab85e7 on agent/radical-64b; evidence/s1a). All 4 variants bitwise (sabotage caught) but best = 6.01 TFLOPS (tail 8/4/1, +0.3%); coop-M -13..16%; Fable quad -4..-12% despite 44-45% quad coverage on real skew. Baseline m32l in microbench = 5.8-6.0 TFLOPS vs 4.94 in production X3 → the production gap is NOT the kernel. Old: Fable "quad" design (implementation_notes "Fable follow-up 5"): descriptor census (singles/pairs/eligible
  quads, time-weighted) + down-only quad kernel benchmark replaying real lists, bitwise vs m32l. Run after S1a.
- [ ] S1b KILLED (no variant). NEW S1c: find why production m32l runs 4.94 vs 5.8-6.0 in microbench (dispatch size/count 3,072, per-subset fragmentation, slot-plane layout, trace serialization). Measure only.
- [ ] (old) S1b integrate behind flag
- [ ] S2 whole CPU jobs
- [ ] S3 slot copy / conversions
- [ ] S4 scale check
- [x] R1 DONE (256e462 on agent/radical-64a; evidence/r1). Only 0.21 GB re-read (all slot evictions; 0 speculative waste). Unique-expert floor 45.3 GB request / ~46.1 GB physical; ≤40 GB UNATTAINABLE by caching. 800 storage lane stays at ~6.0 s best case. Re-read audit (measure only, for 800 stretch): physical ranges read twice in paste5k; savable bytes within the slot budget. Target ~40 GB.
- [ ] S3 options: (a) repack on a separate queue overlapping the next subset; (b) pre-repacked plane bytes on disk.
