# w1-L24-arch — L24 (drafter placement) × archaeologist stance

## Archaeology of the source (what is half-built / flag-gated / 15 GB-tuned)

1. **The substrate for "GPU work during a host `pread` wait" already exists and is ALREADY ON at
   10.7 GB.** `SPLASH_EXPERT_EXECUTION=overlap` is set in the shipped config
   (`~/.kaplumba/bin/splash-chat:26`), although the code default is `FullAfterLoad`
   (`runtime/model/ExpertExecution.hpp:20-26`). In that mode `ExpertStore.cpp:4093-4114` encodes a
   `graph.hostDeferred(...load/issue SSD reads...)`, then runs resident GPU dispatches (and the
   lookahead chain), then `graph.resume()` — i.e. GPU compute executes while the host issues and
   waits on reads. It is used for resident experts + lookahead, **not** for the drafter.
2. **The drafter is at the head of the single decode command.** In `Runtime::decodeAsync`,
   `encodeDraftBatchGraph` is encoded first (`runtime/model/Runtime.cpp:4118`), then
   `encodeTargetVerifyBatchForward` (`:4130`, where the MoE host read steps live), and the whole
   thing is submitted once (`:4156`). The engine's own invariant is "one command at a time"
   (`runtime/model/Qwen4Steps.cpp:488-492`). So the ~5.5–7 ms of DFlash GPU time
   (`60-decode-speed-freebuff/ideas.md:151`, GUESS; FACTS.md:48) is serialized before the first MoE
   read step — it is fixed work inside `G`, not hidden under the demand wait.
3. **A 3-command draft/target/commit pipeline is already built but flag-gated to constrained
   lanes only.** `ConstrainedDecodeTicket` (`Runtime.cpp:3240-3410`) splits a cycle into
   `[draft command] → host interlude → [target forward] → [commit]`. It is selected only when a
   lane has `ConstraintMode::TokenMask` (`Runtime.cpp:4045`, `:4119`); normal sampled decode uses
   the single command. This is a proven, shipped mechanism for placing the draft as its own GPU
   command — just not reachable from the sampled path.
4. **Cross-command read-ahead is already in flight at cycle start.** `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`
   (shipped, `splash-chat:32`) lets read-ahead pieces stay in flight into the next demand step
   (`ExpertStore.cpp:1994-2026`). So a draft placed at the head of the command is not necessarily
   running against an idle SSD — this is consistent with the R12 kill's note that "drafting runs
   inside the GPU window" (`README.md:16`).
5. **The hard dependency that limits this lens:** the current cycle's demand reads are the union
   over verified rows (`FACTS.md:76-79`), and the verified-row count comes from the draft's
   confidence. Therefore the host read callback in the MoE step cannot issue this cycle's demand
   reads before the draft completes. Only previously-issued read-ahead bytes are available to hide
   the draft under. This is the reason a pure placement change has a small ceiling.

No SPLASH_* flag that relocates the drafter relative to reads exists (grep of all `getenv("SPLASH_*`
in `runtime/`: only draft *behaviour* flags `SPLASH_DRAFT_MATCH_SAMPLER/MATCH_PENALTIES`,
`SPLASH_VERIFY_*`; nothing about placement). The placement is hard-coded in `decodeAsync`.

---

### IDEA A — Fold DFlash into the shipped `overlap` hostDeferred window
- lens / stance: L24 × archaeologist.
- mechanism: reuse the already-ON `SPLASH_EXPERT_EXECUTION=overlap` substrate
  (`splash-chat:26`; `ExpertStore.cpp:4093-4114`) and move the `encodeDraftBatchGraph` dispatches
  (`Runtime.cpp:4118`) out of the head of the decode command into the first MoE layer's
  `hostDeferred` GPU region, so the draft's 5.5–7 ms runs while the host issues/waits on demand
  reads. No new buffer, no kernel change: only where the draft dispatches are encoded.
- exact because: identical draft kernels, anchors, proposals, row choice, q and verify rule; only
  placement in the command stream changes. Greedy tokens and the sampled distribution are untouched.
- memory delta: 0 MB.
- gain arithmetic: hide ≈6 ms (GUESS — draft 5.5–7 ms @15 GB, `60-decode-speed-freebuff/ideas.md:151`)
  of `G = 32.73 ms/cycle` (FACTS.md:131): wall 168.2 → 162.2 ms/cycle (FACTS.md:15) → τ/wall =
  2.055/0.1622 = **12.67 tok/s** (DERIVED), +0.5 tok/s ≈ +4%. This is the `h` lever
  (FACTS.md:137-139), far short of 24.4 alone; it must multiply with R6.69 and byte cuts
  (FACTS.md:140-142). KILL RISK: point 5 above — this cycle's demand reads need the draft's row
  decision, so the only bytes in flight during the moved draft are leftover read-ahead pieces
  (`ExpertStore.cpp:1994-2026`), not demand reads.
- dead-list check: closest is R12 "drafter-critical-path DONE" (`README.md:16`) — it measured the
  2.2 ms **CPU** tail and stated drafting runs inside the GPU window; it never tested moving GPU
  draft time into the host demand-wait window. Also `w1-L17-inte.md:23-28` proposes the same fold,
  but does not cite the existing `overlap`/`hostDeferred` substrate or the row-dependency kill.
  Changed condition: at 10.7 GB the cycle is 168.2 ms vs 123.4 ms @15 GB (FACTS.md:15,41), a
  ~1.4× longer read window to hide into.
- cheapest offline test: from `29-cycle-reconcile/evidence/cycles-run-b.tsv` (@15 GB) plus the
  shipped `SPLASH_EXPERT_SLOT_TRACE` read_start/read_finish events (FACTS.md:148-149), check whether
  a ≥6 ms window exists at the head of the command in which read-ahead pieces are actually in
  flight; if none, KILL. Sabotage: zero the draft dispatch count in the trace model — any claimed
  overlap window must disappear.
- confidence: **low** — the row dependency likely prevents hiding under demand reads, and the
  stand-alone gain is < +5%.

### IDEA B — Un-gate `ConstrainedDecodeTicket` for the sampled path
- lens / stance: L24 × archaeologist.
- mechanism: the 3-command draft→host→target→commit ticket (`Runtime.cpp:3240-3410`) is built and
  shipped but only entered for `ConstraintMode::TokenMask` lanes (`Runtime.cpp:4045,4119`). Generalise
  it to the normal sampled path so the draft runs as its own command; in the host interlude the row-0
  (anchor) layer-0 reads can be issued while the draft command executes, since row 0 does not depend
  on proposals. Then submit the target command as today.
- exact because: identical kernels, buffers and order; identical q and acceptance; only command
  boundaries and the issue time of row-0 reads move. Row 0 is the committed anchor, so its route is
  draft-independent.
- memory delta: 0 MB.
- gain arithmetic: at most the same ≈6 ms draft hidden (GUESS) → +0.5 tok/s (DERIVED); subtract the
  extra submit gap 2.28 ms and pickup+signal 3.48 ms per added command boundary (`FACTS.md:47`) →
  net ≈ +0.2 tok/s (GUESS). Below the +3% bar.
- dead-list check: R12 (`README.md:16`) again — its "drafting runs inside the GPU window" claim
  means the remaining prize is exactly the small cross-command residue above; changed condition is
  only the longer 10.7 GB window, so this is a re-proposal with a weak changed-condition case.
- cheapest offline test: replay `cycles-run-b.tsv` to bound the per-cycle read preamble; if it is
  shorter than (6 + 2.28 + 3.48) ms the extra commands cannot pay. Sabotage: set the command-gap
  term to zero in the model — the predicted net must collapse to the single-command case.
- confidence: **low** — small ceiling and the extra command boundaries likely eat it.

## Bottom line (archaeologist)
The engine already contains both mechanisms this lens would need: the `overlap` `hostDeferred` GPU
window is ON at 10.7 GB, and the 3-command draft/target splitter is built but gated to constrained
lanes. Neither is a dormant flag that can simply be flipped for a win — the former is already used
for resident experts, and the latter's sampled-path generalisation is bounded by the fact that this
cycle's expert reads depend on the draft's verified-row decision (`FACTS.md:76-79`). The realisable
gain from moving the drafter alone is ≈ +0.4–0.5 tok/s (GUESS/DERIVED), i.e. it only matters as a
small contribution to the frame's `h` lever, never as a path to 24.4 by itself. The key thing for
the coordinator: do not count this twice — R12 already credits "drafting runs inside the GPU
window", so any h gain claimed here must be shown against a measured 10.7 GB slot trace, not assumed.
