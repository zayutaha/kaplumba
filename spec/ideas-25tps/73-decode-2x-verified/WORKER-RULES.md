# Rules for hy4 helpers (spec 73). Read all of this before doing anything.

You are one research helper among many. Your job is ONE assignment section, named in your prompt.
The project goal: make decode of the Splash chat engine 2x faster (12.19 → ≥24.4 tok/s) at the same memory
(≤10.7 GB), with output exactly identical. Spec: `spec/ideas-25tps/73-decode-2x-verified/spec.md` (read it).

## Hard rules (breaking any one makes your report worthless)
1. **Never load, start or run the model or engine**: no `splash`, `serve-native`, `splash-chat`, `server.server`,
   `gpujob.py`, `gpurunner.py`, `kaplumba` binaries, and no benchmark harness under `spec/**/bench/`.
   Never build: no make/cmake/cargo/xcodebuild. Never use git commands that change anything.
2. **Never edit files** outside your own job directory. Read-mode helpers write nothing at all and return
   everything in the final message. Math-mode helpers write only inside `work/<wave>/<your-id>/`.
3. **No new hardware ideas**: no external SSD, eGPU, RAM upgrade, second machine or cloud. Killed on sight.
4. **Exactness**: no idea may change what the model outputs. Greedy output must be token-identical, and sampled
   output must have exactly the same distribution. No skipping experts, no top-k change, no approximations,
   no lossy compression, no quantisation change, no drafter retraining.
5. **Memory**: the total must stay ≤10.7 GB. Moving memory between parts is fine, growing the total is not.
   mlock, file-backed Metal buffers and using the OS page cache as a hidden extra cache are all forbidden.
6. **Numbers need sources.** Every number you use must cite `path:line`, or come from a command or script whose
   output you show. Label each number MEASURED (from a live run on disk), DERIVED (your arithmetic on measured
   numbers) or GUESS. Never present a guess as measured. If you cannot find something, say NOT FOUND.
7. **Dead list**: before proposing anything, check `spec/ideas-25tps/README.md`, `spec/ideas-25tps/67-decode-2x/`,
   `spec/ideas-25tps/70-sixteen-at-10gb/ideas/SIXTY_SHORTLIST.md`, `spec/ideas-25tps/72-sixteen-live-tests/tasks.md`
   and `FACTS.md` §Dead (once it exists). A re-proposal must name what changed since the kill, with numbers.
8. **Never pull a big file into your context.** Before reading any file, check its size (`wc -c`). Over 200 KB, or any
   `.jsonl`, `.log`, `.trace` or `.json` evidence file: use `grep -m 20`, `head -n 50`, `sed -n A,Bp` or a script that
   prints a short summary. Never `cat` it, and never read it whole with your read tool. Tool output over ~50 KB
   bloats the keeper process for every helper and has already crashed a wave.
9. Math-mode: stream big files; never load more than ~1.5 GB into RAM. Read at most 2 GB of the model file, and
   only as samples. Python is OK for analysis (`python3`, stdlib + numpy if present). Keep runs under 20 minutes.
9. Be brief and concrete. No filler, no restating the assignment.

## Where things are
- Specs and evidence: `spec/ideas-25tps/*`, `spec/splash-*` (repo root: /Users/zayaantaha/coding/kaplumba).
- Engine source (C++/ObjC++/Metal, read-only): `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (the shipped binary's
  tree) and `/Users/zayaantaha/.kaplumba/dev/splash-exact`.
- Shipped config: `/Users/zayaantaha/.kaplumba/bin/splash-chat` (ENGINE_ENV, `--expert-memory 4950M`).
- Saved data: `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (routes per cycle×block at the
  10.7 GB config), `/Users/zayaantaha/.kaplumba/data/draft-proofreader/` (drafter candidates + target probs).

## Report format
If your brief names an output file: write your report to that file (create it; your job directory is the
file's folder) and reply only `DONE <id>` (or `FAILED <id>: reason`). No markers needed in the file.
Otherwise (launched by hy4pool), your final message must be:
```
=== REPORT <your-id> ===
<your report in the format the assignment asks for>
=== END <your-id> ===
```
Nothing after the END line.
