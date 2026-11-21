# L43 Memory reshuffle 2 (KV/GDN state vs context, lane state, PLE, lm_head) — stance: integrator (w1-L43-inte)

Sources read (all read-only): `FACTS.md` (full), `LENSES.md`, `spec.md`, `WORKER-RULES.md`,
`spec/ideas-25tps/README.md:1-40`, `72-sixteen-live-tests/tasks.md:1-56`, dead reports
`work/w0/w0-F8a-a.md:22-29,68-69`/`w0-F8a-b.md:28-29`/`w0-F8a-c.md:21,45`,
`25-ple-read-path/implementation_notes.md:1-10`, `24-memory-overhead-audit/implementation_notes.md:5-23`,
`34-memory-split/implementation_notes.md:23-40`, `work/w1/w1-L02-inte.md:1-103`, plus engine source
`runtime/engine/MemoryPlan.cpp:17-32`, `runtime/model/StateLayout.hpp:15-125`,
`runtime/model/RuntimeArenas.hpp:33-56,530-560`, `runtime/model/RuntimeArenas.cpp:319-320`,
`runtime/ops/GDN.hpp:45-60`, `runtime/model/ExpertStore.cpp:288-301,386-394`,
`runtime/model/WeightSource.cpp:84-96`, `~/.kaplumba/bin/splash-chat:25-48,73-76`.

## Integrator finding first: every L43 sub-component is already at a closed endpoint

The shipped config fixes all four (`~/.kaplumba/bin/splash-chat:73-76`: `--ple-memory 25165824` = 24 MiB,
`--kv-format int8`, `--state-format fp32`, `--max-context 16384`; FACTS.md:55-62 for the ledger):

| L43 part | shipped value | why it is closed (source) |
|---|---|---|
| KV vs context | 0.109 GB at idle, int8 (FACTS.md:58) | 12 of 48 layers have KV at all (FACTS.md:65). int8 already ships: no quantisation change allowed (spec.md:28). Cross-turn int8 KV **reuse** is an EXACTNESS kill: 1/4 greedy pairs changed the answer, engine-level (`72/tasks.md:9-11`, T02 P12). Growing KV slots +300 MB → **+0.9 pt** only (`README.md:20`, F8a-a:22) |
| GDN state / lane state | 0.276 GB + 0.119 GB staging, fp32 recurrence (FACTS.md:57; `StateLayout.hpp:32-49`, `GDN.hpp:45-60`) | bf16 halves `elementBytes` (GDN.hpp:59-60) but is a state-quantisation change forbidden by spec.md:28 and has no exactness proof; 2 cells/lane are structural (`StateLayout.hpp:118`, `RuntimeArenas.cpp:320`). Removing the 0.119 GB staging is the user-parked SSD-state feature loss (FACTS.md:62; `w1-L02-inte.md:9-11`). D05 showed extra lanes cost −0.205 tok/s and reclaim zero arena (`72/tasks.md:26-29`) |
| PLE residency | 24 MiB / 63,608-row cache; 27,465 MiB streamed per run (`25-ple-read-path/implementation_notes.md:4-8`; FACTS.md:55) | The planner already caps it at `kTableShareBytes` 512 MiB and states explicitly that **a larger cache hits no more often and leaves streamed experts less** (`MemoryPlan.cpp:21-25`). Hits are only on previously-read rows; a 128K prompt reads ~1.1M distinct rows (~134 MB at the comment's implied 122 B/row), so at a 16K context the ~137K-row working set already fits in 24 MiB. No PLE-tagged timing exists in any trace (`25 notes:7-8`). Growing PLE is a substitution against the arena on a flat curve, not a gain |
| lm_head | Q6_K 0.53 GB resident (FACTS.md:55) | Its cost is **GPU compute inside dense GGUF 15.22 ms/cycle**, not SSD (FACTS.md:43-44). Streaming it would add ~530 MB/token of reads — more than the entire 472.6 MB/token budget (FACTS.md:14) — unless fully page-cached, which would grow Cached Files (forbidden, spec.md:31-32). It must stay resident |

**What today's shipped stack blocks:** the arena governor. D06 proved that shrinking reserves by 449 MB
moves resting footprint only 10.69→10.65 GB (noise) and that `Runtime.cpp:4011-4013` skips
`growExpertArena` whenever `slotsLent()!=0`, so a "donation" is inert; D23 proved a grown arena
shrinks back each turn and gained +0.39 tok/s inside spread at +1.8 GB peak (`72/tasks.md:17-19,34-37`).
L02 independently prices the entire L43 donor pool at ≤+0.27 tok/s (`w1-L02-inte.md:30-31,92-103`).
So L43 is a **budget-constrained lens, not a 2x lens**: at τ=2.055 the target 41.0 ms/token needs
≤185 MB/token (FACTS.md:32-33), and L43's whole movable pool is ≤0.244 GB of resident memory that
buys <1 pt of hit (`w1-L02-inte.md:29`).

## Pair analysis — which combos multiply, which substitute

- **Multiplies (only):** memory freed by L43 changes the *price* of a saved byte for the frame levers
  (h = fixed time hidden under SSD reads, R = SSD rate, f = page-cache share), or funds the extra
  in-flight read window those levers need without breaching the 10.7 GB footprint gate. The frame's
  h=1 alone is worth 12.19→14.7 tok/s and h=1+R=6.69 is 20.3 tok/s (FACTS.md:138-141, MEASURED-model).
  The pair is real because h/R set the exchange rate; L43 only supplies headroom.
- **Does NOT multiply (substitution):** shrinking KV/GDN/PLE/lm_head to grow the arena. All of these are
  concave curves over the same 10.7 GB budget; L01×L02 is already flagged as a substitution for exactly
  this reason (`w1-L02-inte.md:87-90`). Moving MB out of an already-saturated PLE row cache into an arena
  sitting just above its ~2064-slot cliff (FACTS.md:92; `w1-L02-inte.md:13-16`) loses more expert hits
  than the PLE reads it saves — the planner's own comment (`MemoryPlan.cpp:23-24`) says it.
- **Blocked by the page-cache gate:** increasing the in-flight read window may enlarge Cached Files.
  The shipped stack already uses READ_CACHE=1 (Cached Files 3.7–3.9 GB, FACTS.md:17,87-88) and
  `SPLASH_WEIGHT_NOCACHE=1` specifically so one-time weight loads do not evict those pages
  (`ExpertStore.cpp:386-394`, `WeightSource.cpp:84-96`, `splash-chat:31-37`). Any headroom reuse must
  hold Cached Files flat (spec.md:32).

---

### IDEA 1 — Spend the only clean L43 donor on the frame's read window, never on arena slots
- lens / stance: L43 memory reshuffle / integrator. Pair: **drafter-codebook int8 (L43 donor) × overlap
  (C-lens h and R)**. The donor is −125 MB Metal / −79 MB steady phys_footprint, greedy-identical, τ
  unchanged, with a loud τ collapse under kernel sabotage (`34-memory-split/implementation_notes.md:23-40`;
  FACTS.md:56,61 calls sampled exactness "unproven" — keep that gate). L02 already argued for
  overlap-gated donation; this record makes the **destination** specific: in-flight expert read staging,
  not arena slots, because D06 makes arena donation inert.
- mechanism: Keep `SPLASH_EXPERT_STAGING_LANES=1` and the 2362-slot arena fixed. Apply the int8 selector
  codebook to free 125 MB of Metal allocation; route that 125 MB into a deeper in-flight demand/read-ahead
  queue so the SSD can stay busy during the 32.73 ms of fixed GPU+host work (`FACTS.md:131-132`, frame
  G). Gate on `SPLASH_EXPERT_SLOT_TRACE` read_start/finish (`ExpertStore.cpp:100`; FACTS.md:148-149)
  showing idle SSD gaps at BASE — if the SSD is already ~100% busy the pair is dead.
- exact because: int8 changes only the drafter's selector-codebook representation; gate/up/down bytes,
  matvec, logits and q in the sampler are untouched (R34 greedy PASS, τ unchanged, sabotage → τ≈1.0).
  Changing *when* a read is issued changes no value and no combine order, so greedy tokens and the
  sampling distribution are identical. Two gates remain: a sampled acceptance test strong enough to
  catch a subtly wrong codebook (R34 showed greedy identity is vacuous for draft-only changes), and a
  read-order invariance assertion for the earlier issue.
- memory delta: −79 MB steady footprint / −125 MB Metal from the codebook; +X MB read window with hard
  gate X ≤ 79 MB so steady phys_footprint stays ≤10.7 GB (FACTS.md:17) and Cached Files do not rise.
  Arena and KV/state/PLE/lm_head unchanged.
- gain arithmetic: DERIVED/GUESS mixed. 79 MB of extra in-flight data at R=6.69 GB/s sustains
  79/6690 = **11.8 ms** of extra SSD-busy time per cycle (DERIVED), i.e. hides at most h≈11.8/32.73=0.36
  of G. Frame `wall = G(1−h) + B(1−f)/R` (FACTS.md:131-132) with G=32.73 ms, f=0.30, τ=2.055,
  B=971 MB/cycle, R=6.69 → SSD term 971×0.699/6.69 = 101.5 ms: h=0 → 134.2 ms → **15.3 tok/s**;
  h=0.36 → 32.73×0.64+101.5 = 122.4 ms → **16.8 tok/s**; h=1 → 101.5 ms → **20.3 tok/s**
  (matches FACTS.md:141). So funding h≈0.36 is worth at most **+1.5 tok/s over h=0 at R=6.69**, and
  that is a ceiling on the *overlap* stage, not an L43 contribution. **GUESS:** the achievable share —
  D39's early-submit before deferred wait was a live KILL at −0.5% (`w0-F8a-a.md:101`) and D36-a's
  ceiling was only 8.22 ms/cycle (`w0-F8a-a.md:95`). Standalone L43 contribution to 24.4: **0**; this
  is a headroom item for a stage owned by the C lens, and only if those stages are not already killed.
- dead-list check: closest kills — R34 KILL as a standalone tok/s lever (i8 −1.5% inside spread, split
  −0.8%, footprint gate −250 MB vs −79 MB achievable; `w0-F8a-c.md:45`), D06 KILL on arena donation
  (`72/tasks.md:34-37`), D05 KILL on extra lanes (`72/tasks.md:26-29`), D39/D36-a on the overlap itself
  (`w0-F8a-a.md:95,101`). Changed conditions: (a) L43 does not claim a tok/s gain for i8 — it claims
  79 MB of *budget*; (b) the destination is the read window, not arena slots or decode lanes, so D05/D06
  do not apply; (c) the frame levers h/R/f (FACTS.md:128-149) were not in any prior A/B. This does not
  revive the overlap kill — it only says where the memory would come from if the C lens revives it.
- cheapest offline test: (1) from the saved `SPLASH_EXPERT_SLOT_TRACE` (or spec-20 `ExpertStore.cpp:1899`
  read records) count SSD idle gaps per cycle at BASE; kill if there is no ≥10 ms/cycle idle window.
  (2) Re-run R34's C2 τ check on the draft-proofreader dataset to close the sampled-exactness gate.
  (3) Feed the measured gap into `model/speed_model.py` (FACTS.md:129) with h swept 0→0.36; sabotage by
  forcing h=0 — the reported gain must vanish. No model load, no build.
- confidence: **low** — the memory and exactness case is real but small, the gain belongs to a different
  lens whose early-submit form is already killed, and even the full theoretical overlap stack stops at
  23.1 tok/s (FACTS.md:142), below 24.4.

## Zero-idea verdict for the rest of L43

I propose **no other L43 ideas**. KV, GDN/lane state, PLE and lm_head are each closed by an exactness
kill, a spec restriction, the planner's own saturation comment, or their position on the flat cache
curve (table above). The one genuine integrator pairing (memory headroom × h/R) is recorded above as a
headroom item, not a 2x path. **R6 should assign L43 zero standalone gain**; the only number to carry
forward is the conditional −79 MB footprint / −125 MB Metal from the int8 codebook, and only if the
sampled-exactness gate is closed first. Spending kill budget here would not move the forecast; spend it
on the frame levers (h, R, f) and on bytes-per-miss / tokens-per-byte lenses instead.
