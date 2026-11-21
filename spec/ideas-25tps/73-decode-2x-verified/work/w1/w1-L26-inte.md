# L26 — Drafter cost per cycle; exact reductions — stance: integrator

Read: FACTS.md (whole), LENSES.md §Stances/§Output, spec.md, WORKER-RULES.md, all `work/w0/w0-F8*.md`
drafter rows, `README.md`, engine source `wt-59-t4i` (`Runtime.cpp`, `DFlashDraft.cpp`,
`hyper_connection.metal`), `draft-proofreader/index.json`.

## Integrator framing (the honest bottom line first)

The only number that reaches 2x is bytes/token (472.6 → ≤185 MB/token, FACTS:32-33). The drafter's
*own cost* is 5.5–7 ms/cycle (GUESS, FACTS:48) and its CPU tail is 2.2 ms/cycle = 1.5% (DONE kill,
`README.md:12`). Against a 168.2 ms cycle (FACTS:15) and an ~84 ms/token cut requirement
(FACTS:32), **deleting the drafter's entire GPU cost saves ≈7/173 = +4% ≈ +0.5 tok/s (DERIVED)**.
So L26 is not a primary path; it is a small stackable lever. The only drafter quantity that
*multiplies* bytes/token is τ (committed tokens/cycle), which the drafter controls through
acceptance — and that couples L26 to L10/L01/L14, not to drafter micro-optimisation.

What the shipped stack does that blocks L26:
1. `runtime/model/Runtime.cpp:4098-4157` puts the 5-layer drafter (`encodeDraftBatchGraph`,
   DFlash + selection) in the **same commandGraph** as the target verify, but `decodeReads(items)`
   is issued at line 4125 **before submit**; the CPU tail is already 2.2 ms and drafting already
   "runs inside the GPU window" (`README.md:12`). So there is no exposed drafter ms on the host
   critical path to remove — the remaining question (is the GPU drafter ms hidden under the SSD
   wait?) is **NOT MEASURED** and decides whether Idea 1 has any headroom.
2. Adaptive sampled verify caps at `kSampledMaxRows=4` (`VerifyBudget.hpp:77`, FACTS:76) and picks
   rows by E[accepted]/cost with **no cache-residency term** — the 16 candidates/position the
   drafter already computes (FACTS:74, `draft-proofreader/index.json`: 7×16=112/cycle) are largely
   unused for τ.
3. The drafter already shares the target's Q6_K vocabulary head and reads its captured hidden via
   `hyper_connection_stream_mean` (`hyper_connection.metal:272-285`) — so head/norm reuse is done;
   the remaining 0.523 GB (FACTS:56) is 0.254 GB of BF16 selector codebooks, whose int8 form is
   −79 MB / −0.125 GB but τ-flat and sampled-exactness-unproven (FACTS:62; `w0-F8b-b.md:7`, kill).

---

### IDEA A — Split the draft command off the target graph so its ms hide under the SSD read window
- lens / stance: L26 × L17 (SSD idle gaps) × L20 (cross-layer pipelining); integrator "what blocks it".
- mechanism: Today the one `CommandGraph` at `Runtime.cpp:4098-4157` runs draft → target verify in
  sequence; `ConstrainedDecodeTicket` (`Runtime.cpp:3241-3257`, 3291-3335) already proves the two
  are independent (its comment: "the target forward is independent of the resulting masks") and
  runs them as separate submitted commands. Generalise that path to all lanes: submit a short
  draft-only graph at the moment SSD demand reads are issued, and submit the target-forward graph
  immediately after; the GPU waits on read events only where experts are consumed. The ~5.5–7 ms
  GPU drafter + 2.2 ms CPU tail then overlap the 65.8 ms demand-expert wait (FACTS:42), which the
  calibrated frame says does NOT currently overlap fixed work (o≈0, FACTS:133).
- exact because: no change to kernels, candidate set, q, or acceptance; only command-buffer
  ordering and wait placement. Greedy tokens and the sampled distribution are bit-identical.
- memory delta: 0 MB (no new buffers; reuses the existing `DecodeArena` lanes and the two-command
  machinery already present for constrained lanes).
- gain arithmetic: G 32.73 → 25.73 ms/cycle if all 7 ms is hidden; B(1−f)/R = 0.971 GB×0.699 /
  4.84 GB/s = 140.2 ms/cycle; cycle 173 → 166 ms; per token 84.2 → 80.7 ms → 12.19 → ~12.7 tok/s
  (**DERIVED**, ~+4%). This is an *additive* stack lever, not a multiplier: it only becomes a
  meaningful fraction after a byte-cutting lens shortens the cycle. Ceiling ~+4%, cannot reach 24.4.
- dead-list check: closest is `README.md:12` "drafter-critical-path DONE — CPU tail 2.2 ms/cycle
  (1.5%); drafting runs inside GPU window". Re-proposal is justified **only** if the unmeasured GPU
  drafter ms is proven to sit on the critical path; if the slot trace shows it already overlapped,
  this idea is a duplicate kill. Also distinct from `18/ane-drafter` (`w0-F8b-a.md:32`, 5.5–7→≥9 ms
  with two syncs, KILL) — no device change here.
- cheapest offline test: replay `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events
  (`ExpertStore.cpp:100`, FACTS:149) and `KAPLUMBA_GPU_PROFILE=1` op timers to see whether the
  draft kernels' GPU interval falls inside an SSD-read in-flight interval. Then feed the measured
  draft-ms-hidden fraction h into `model/frame.py` (`h` is explicitly UNCALIBRATED, FACTS:136).
  Kill if draft GPU interval is already ≥90% inside a read window.
- confidence: **low** — headroom ≤+4%, the premise is probably already false (R12 DONE), and h is
  uncalibrated.

### IDEA B — Re-spend the drafter's 16 free candidates as cache-resident exact multi-candidate rows
- lens / stance: L26 × L10 (multi-candidate verify, explicitly ALLOWED `spec.md:20`) × L01/L14
  (replacement / width-from-cache-state); integrator "pairs that multiply".
- mechanism: The drafter computes 7 positions × 16 candidates/cycle at no marginal cost
  (`draft-reference.bin`, index.json: candidate_count 112). Keep the exact RRSw acceptance
  (`sampling.metal:1649-1672`) but verify more than the sampled cap of 4 rows, selecting each
  extra row by whether its expert union is already resident (per-cycle sibling/union data is in
  `routes.jsonl`, FACTS:101-102). τ rises (divides bytes/token) while extra rows mostly hit the
  2362-slot arena, so bytes/cycle stays near flat — this is the multiply: tok/s ≈ wall_cycle⁻¹×τ
  and MB/token = (bytes/cycle)/τ, so a τ gain with flat bytes/cycle and flat cycle time multiplies
  rather than adds with L01/L03 (more effective slots) and L06 (packing).
- exact because: multi-candidate rejection sampling accepts any of the ranked candidates with the
  unchanged proposal q and residual resampling — greedy token-identical and distribution-exact by
  construction; row selection uses only cache state, not token probabilities.
- memory delta: 0 MB steady (verify rows are per-cycle scratch, `DecodeArena`, already sized to 8
  physical rows, FACTS:74). Any extra staging is fixed-size, independent of context.
- gain arithmetic: exact τ ceiling from the point-mass bound is 3.47 (`w0-F8e-a.md:30`); even if
  cycle time stayed at 168.2 ms, τ 2.055→2.38 gives 12.19×2.38/2.055 ≈ 14.1 tok/s and τ→3.47
  gives ≈20.6 tok/s (**DERIVED**, both <24.4). The KILL condition is the live all-rows measurement:
  τ 1.93→2.38 but cycle 112→237 ms, 14.63→9.02 tok/s (FACTS:28-29) — extra rows cost more than τ
  buys. This idea lives or dies on whether residency-selected rows keep bytes/cycle and cycle time
  flat; unconditional "more rows" is dead.
- dead-list check: nearest kills are wavefront verify (`README.md:13`, 0.4–1.9 ms ≤2%, ceiling 6%),
  verify truncation/sampled cap already in engine (`README.md` r40/26, "S3 shows 0% further gain"),
  and `70 D14`/`44` residency-biased q̃ (`w0-F8b-b.md:8`, ≤6.5% bytes <+3% bar). Changed condition:
  spec 73 explicitly allows multi-candidate verify (`spec.md:20`), and this proposal biases *which
  rows are verified* by cache residency rather than changing q — the q̃ kill does not apply. The
  all-rows 15 GB kill is at a different arena; 10.7 GB has no measure (FACTS:48-49).
- cheapest offline test: for each of the 3,154 `draft_reference.bin` cycles compute τ(k) under exact
  RRSw for k candidate rows (stdlib + numpy), and for each chosen row look up its expert union in
  `routes.jsonl` to get Δbytes/cycle under the shipped 2362-slot LRFU; feed (τ(k), bytes/cycle(k))
  into `model/speed_model.py` and require a 3.61%-in-sample model gain >5% with cycle time flat.
  Sabotage: force row selection to ignore residency; if the gain survives, the residency premise is
  false. Note positions 5–7 of the 7 were never live-verified (FACTS:105) — restrict to 1–4.
- confidence: **low** — τ ceiling alone misses 24.4, and the 15 GB all-rows live result is a strong
  negative; value is only as a multiplier on a byte-cutting stack.

## Verdict for this lens
L26 yields **no ≥24.4 path**. Its two defensible integrations are (A) ≤+4% from hiding drafter ms
that is probably already hidden, and (B) up to +16–69% from τ via multi-candidate verify, which is
conditional, capped below 24.4, and belongs mainly to L10. Recommend the coordinator bank L26 as a
*stackable minor*, not a stage; spend the kill-test budget on L01/L04/L17 instead. Drafter-specific
micro-kills (int8 codebook −79 MB τ-flat `w0-F8b-b.md:7`; proposalQkv reorder ~0.42 ms GUESS
`w0-F8c-c.md:11`/`00-fable-decode-answer.md:23-24`; ANE split `w0-F8b-a.md:32`; fine-tune ×4
`README.md:28`) should stay dead.
