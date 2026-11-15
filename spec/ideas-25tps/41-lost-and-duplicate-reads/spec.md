# 41 lost-and-duplicate-reads — recover the predicted-but-late experts that never started, stop double reads, explain the
# 50 MB/token of unattributed demand bytes
Source: ideas-25tps/38 (agent/precise 7b38449, captures ~/.kaplumba/scratch/r38/cap1..cap5). Live: predicted-but-late = 7.9% of
routed experts; of those 49% wait on an in-flight read, 38% NEVER STARTED, 12% were READ TWICE. Live reads 213 MB/token vs
~120 MB/token floor; ~1/3 of live demand bytes not attributable to needed experts (~50 MB/token).
Hypotheses to test: (h1) load() halts the previous block's unstarted speculative tasks (readers->halt(*ahead.batch),
ExpertStore.cpp ~3133-3155) — correct predictions dropped then re-read as demand; (h2) duplicates when a halted/in-flight
piece is re-issued as demand; (h3) unattributed bytes = granularity (whole-expert / tile / piece rounding), repack, or
reads for draft rows that are later rejected.
## Phase A (offline, on cap1..cap5 + spec 36 t3 trace): quantify h1/h2/h3 in MB/token and ms/cycle; name the exact code paths.
## Phase B (engine, after spec 39 has reported — it edits the same stage()/load() code; rebase on its branch agent/earlysub
   if kept): fixes behind env flags, e.g. keep (not halt) still-valid predicted tasks for experts the new block routes,
   promote them to demand instead of re-issuing; dedupe in-flight reads; fix whatever h3 finds.
R-B: greedy identity 2x256 + sabotage; ABAB >=3 pairs prod env; tg/s, hit mix (resident/source-ready/late/unpredicted),
   MB/token, footprint bytes. Keep at >= +3% non-overlapping (cheap, exact); deploy with backups.
## Restrictions
Exact. No memory increase. One model process at a time.
