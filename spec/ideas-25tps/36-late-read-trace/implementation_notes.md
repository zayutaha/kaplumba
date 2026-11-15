# implementation notes — 36

## 2026-11-15 implementer
- Engine worktree ~/.kaplumba/dev/wt-latetrace (repo git dir ~/.kaplumba/dev/splash-exact/.git), branch agent/latetrace from agent/ssd-fill 7255791. Build: `make -j8` (~30 s).
- T1 afccb88: CSV now kind,cls,block,bytes,t0,t1,expert,aux. New: R rows carry group expert/count; `P,L` (load(b) entry t0, mutex acquired t1), `P,T` (stage(b) entry), `C,Y/N` (ahead group consumed / not, at countAhead), `W,F` (deferred in-flight wait, t0..t1, expert, count).
- T1b 6c43173 (coordinator addition: confidence): `Q` row per planned speculative group right after its `B,S` row: t0=rank in the first ranking that named the expert (UINT32_MAX = unscored, e.g. token-table seed), t1=score*1000 where score = sum over rows of (router weight + 100) (occurrences = floor(score/100), mean weight = (score-100*occ)/occ). Free: predictionSum already computed in rankedExperts; trace-only arrays traceScore/traceRank (2 x experts, allocated only when SPLASH_SSD_TRACE set). First ranking wins, so depth-1 score is kept over depth>=2. Source of idea: agy r42 turn4 #1/#2/#5.
- Harness: bench/ssd_run.py = ssd-fill copy retargeted to wt-latetrace and PORT 18961 (stack_ab default 18947 is the memsplit agent's; sharing it would let wait_ready see THEIR server while we queue on the lock). bench/ident.py imports it.
- Gotcha: rebuilding the binary while a queued harness run is waiting on the lock swaps the binary under the arms; I killed and restarted the identity run after the T1b build so both arms use the final binary.
- Analysis script: ~/.kaplumba/scratch/r36/lead36.py (copy in evidence/lead36.py.txt).
