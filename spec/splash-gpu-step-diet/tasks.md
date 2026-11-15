# tasks — splash-gpu-step-diet
- [x] T0 worktree ~/.kaplumba/dev/wt-gpu-diet (agent/gpu-diet from f9a6381), builds clean; bench scripts copied+retargeted (spec commit below).
- [x] T1 instrumented baseline: stamps cherry-picked (rc29) + LD/RD sub-stamps (engine 274ad2a); closure 0.03% of wall. Evidence t1-trace2/3, t1-optimes.
- [x] T2 ranked bucket table in implementation_notes.md (a)(b)(c)(d) with ms and bounds; (d) rejected: pre-read 0.18 ms/cycle.
- [x] T3 no-model microbench: SKIPPED. Dense fusion already exists in the stack; remaining dense bound <=4.6 ms (<5%); prior microbench 19 shows kernels at 182-240 GB/s.
- [x] T4 no new code flag; existing SPLASH_MOE_TILE variants (staged_c128/b2/b2_c128) tested as candidate (c).
- [x] T5 identity: N/A, no candidate passed the speed gate.
- [x] T6 ABAB 3 pairs x 4 arms: best staged_c128 +0.4% (inside spread). Footprint: not measured at MB resolution (abab.py reads rounded GB); no allocation changed.
- [x] T7 KILL with numbers. No redeploy.
