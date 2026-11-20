# Assignment T16 — decode-cycle GPU launch profile and fusion go/no-go

Goal: decide whether fusing dense dispatches can save ≥3 ms per decode cycle at the 10.7 GB config.
If not, Phase 3b is KILLED with a written explanation. No engine code changes in this task.

## Read first
- Spec R10b (spec.md:62-64), tasks.md T16, plan.md step 9. Gate: GPU profile shows ≥3 ms/cycle saved, else kill.
- Prior evidence: ~/coding/kaplumba/spec/splash-gpu-step-diet/evidence/t1-optimes/optimes.txt
  (dense q8_0 `gguf_decode_q80_m8_a` 111.67 dispatches/cycle, 5.55 ms/cycle, 681.8 MB/cycle) and
  t1-bucket-table.txt (dense ≈233 dispatches / 15.22 ms per cycle of 974 total). Prior attempts at
  related speed work found ~0% (read implementation_notes.md:36); treat that as background, not proof.
- Profiler flags (splash repo, runtime/metal/MetalBackend.mm): SPLASH_GPU_OP_TIMES=1,
  SPLASH_GPU_OP_TIMES_FILE=<path>, SPLASH_GPU_OP_TRACE=<path> (needs OP_TIMES + SPLASH_GPU_LABELS=1).
  Header line gives cycles=N commands=M attributed_ms span_ms; per-op dispatches_per_cycle column.
  Profiling inflates time — use counts/shares, not throughput samples.

## Steps (work ONLY inside your worktree)
1. Copy ~/coding/kaplumba/spec/ideas-25tps/69-ten-gb-no-loss/bench/run69.py into your worktree's bench/ and
   edit the copy to accept extra env flags for the arm (or write a minimal harness that starts the server with
   production ENGINE_ENV from ~/.kaplumba/bin/splash-chat, EXPM=4950M, shared pool, no fixed slot table).
   The installed binary ~/.kaplumba/bin/stack/splash is fine for profiling — do not modify it.
2. Through gpujob.py, run one short decode at the 10.7 GB config with SPLASH_GPU_OP_TIMES=1 and
   SPLASH_GPU_OP_TIMES_FILE pointing into ./out/. Produce ./out/optimes.txt.
3. Parse it into a table: op name, dispatches/cycle, ms/cycle, share. Group which dispatches share an input.
   Concrete candidates to check (from code map): `gguf_decode_q80_m8_a` (~111/cycle, 5.55 ms/cycle),
   PLE key+value sharing h.pleRows (Qwen4ExpTarget.cpp:677-678), hyper-connection norm/combine/mix/low
   (~44/cycle each, ~1.55 ms/cycle total). Read the source in your worktree to confirm at file:line.
4. Estimate the MAXIMUM saving from fusing each candidate group. Count one launch's fixed overhead as
   (attributed_ms or span_ms) / total dispatches per cycle, and state that assumption explicitly as DERIVED.
   Compare the sum of realistic savings against the 3 ms/cycle gate. Write ./out/R10b-verdict.md:
   KILL or KEEP with the table, the arithmetic, and the exact source lines. Label MEASURED / DERIVED.
5. Verify the parser on a synthetic optimes table with a known total and catch a deliberate malformed row
   (sabotage: remove the header line, confirm failure message; record in ./out/sabotage.txt).

## Hard rules
- No engine changes, no installed binary changes, no new hardware ideas, no Python in engine code.
- Do not git add/commit. Finish with a short summary: measured dispatches/cycle, estimated saving, verdict.
