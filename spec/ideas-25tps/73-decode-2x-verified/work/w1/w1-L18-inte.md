# w1-L18-inte — per-arrival expert compute (L18), integrator stance

Integration note (what the shipped stack does that blocks L18):
- The engine ALREADY overlaps resident experts with the read wait: `ResidentSplitOverlap` runs the resident gate/up
  in the first deferred host interval (`/Users/zayaantaha/.kaplumba/dev/wt-59-t4i/runtime/model/ExpertStore.hpp:23-27`),
  with `addRoutedResident` / `addRoutedResidentOutput` and a single ordered `moe_combine` after the reads
  (`runtime/ops/MoE.hpp:515-523`, `runtime/ops/MoE.cpp:611`). L18 is an extension of this boundary into the
  *missing* set, not a new mechanism.
- Three blockers are stack-specific: (1) each extra host step costs pickup+signal ≈1.8+1.7=3.5 ms/cycle
  (`spec/splash-overlap-expert-wait/implementation_notes.md:69`, rc29); (2) the per-layer `finish()` barrier —
  48 waits/cycle, 0.69 ms each, 33.1 ms/cycle traced (`implementation_notes.md:41`); (3) the same deferred
  interval already carries the 1-layer lookahead chain (+25 ms/cycle GPU, `implementation_notes.md:49`,
  not re-derived) and the exact ordered combine must wait for all arrivals.
- The old kill was measured at 15 GB (resident_hit 81.4%, τ 1.882 — `implementation_notes.md:39,47`).
  At the 10.7 GB target, hit is 52.0% and τ 2.055 (`FACTS.md:14-15`). That is the changed condition: the
  missing compute to hide is ~2.7× larger, and the SSD window to hide it in is ~4× longer (SSD term ≈135 ms
  vs G=32.73 ms, `FACTS.md:131`), so the kill's arithmetic does not transfer.
- Pairings that do NOT work (checked, not proposed): L18×L23 direct-to-Metal (repack bit-transforms and
  tile-orders IQ3_S; raw read into slot is wrong — `work/w0/w0-F8b-b.md:31`, `60-decode-speed-freebuff/ideas.md:152`);
  L18×L05 per-projection cache (down-only ≥57% of bytes, 2.3–4.6× more reads — `70-sixteen-at-10gb/ideas/SIXTY_LOG.md:95-101`);
  L18×wider rows (+6% τ for +19% cycle; L18 cannot hide the byte cost — `67-decode-2x/discussion/00-fable-decode-answer.md:27`).

### IDEA A — Arrival-gated full expert pass in the 10.7 GB read window
- lens / stance: L18 / integrator (extends the shipped ResidentSplitOverlap boundary; combines with the
  longer 10.7 GB SSD wait).
- mechanism: Replace the per-layer demand `finish()` barrier in `ExpertStore::stage()` with per-arrival
  completion (`runtime/model/ExpertStore.cpp:2092-2148`, per-piece read `:1842`). For each missing expert,
  as its piece lands and is repacked, enqueue its gate/up AND down passes immediately, writing to the same
  `scratch.expertIntermediate` / `scratch.expertOutput` slots the exact pass uses (`runtime/ops/MoE.cpp:260-300`).
  Keep the single ordered `moe_combine` (`MoE.cpp:611`) after all arrivals. Schedule into the second
  half-round of the deferred interval so it does not displace lookahead (`ExpertStore.hpp:23-27`;
  `Qwen4ExpTarget.cpp:650-654`). The old kill licensed only gate/up ("down order fixed",
  `splash-overlap-expert-wait/implementation_notes.md:68`); down is an independent per-expert matvec whose
  result goes to a per-tile slot, so it is arrival-safe too — this roughly triples the hideable budget.
- exact because: gate/up and down are per-expert functions of (arrived weights, fixed row input); they write
  the identical scratch slots with identical arithmetic. Only *when* they run changes. The ordered combine
  (`MoE.hpp:498` "the ordered combine of every route's output, whose per-row order is addRouted's") still
  runs once, after all slots are filled, in the original order — greedy tokens and the sampling distribution
  are bit-identical. No expert skipped, no format/quant change.
- memory delta: 0 MB. Reuses existing scratch; completion descriptors are bounded by the number of in-flight
  pieces (already allocated for `finish()`). No Cached Files / wired / arena change.
- gain arithmetic (DERIVED from cited measurements): MoE GPU bucket 16.7 ms/cycle at τ≈1.882
  (`60-decode-speed-freebuff/ideas.md:24`, MEASURED). Scale linearly to τ=2.055: 16.7×(2.055/1.882)=18.23 ms
  (GUESS scaling). Missing share =1−0.520=0.480 (`FACTS.md:14`) → hideable =18.23×0.48=8.75 ms/cycle.
  BASE cycle 168.2 ms, τ 2.055 (`FACTS.md:15`) → 159.45 ms, tok/s = 2.055/0.15945×1000 = **12.89 (+5.7%)**.
  Gate/up-only variant (⅔): 5.83 ms → 162.37 ms → 12.66 (+3.8%). With the old 3.5 ms host-step tax: net
  5.25 ms → 12.61 (+3.4%) / 2.33 ms → 12.39 (+1.6%). Honest ceiling: ~+4–6% stackable, NOT a 2× path.
  Composes additively with byte reducers because SSD term ≈135 ms >> 8.75 ms hidden (no competition for
  the hiding window at these numbers).
- dead-list check: killed as `splash-overlap-expert-wait` D2 — "Headroom ≤3.2 ms (~2.7%). Each extra host
  step costs pickup+signal (rc29 1.8+1.7 ms/cycle). Below gate: do not build"
  (`implementation_notes.md:68-69`; echoed `70-sixteen-at-10gb/ideas/LOG.md:17`, `F8c-b:12`). Changed
  condition with numbers: that headroom was 18.6% missing × 17.35 ms at 15 GB; at 10.7 GB it is 48.0% ×
  ~18.2 ms = 8.75 ms (2.7×), and the host-step tax is separately removed by Idea B. Also killed in 67 as
  part of a 30.7 tok/s combined claim whose "another 20 ms hidden" exceeds the whole 16.7 ms MoE bucket
  (`67-decode-2x/discussion/01-codex-answer.md:21`); this idea claims only 8.75 ms, not 20.
- cheapest offline test: replay `69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (592 cycles × 48 layers)
  with saved per-piece read timestamps (if absent, use `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events,
  `ExpertStore.cpp:100`, from a saved trace only) and the 16.7 ms MoE bucket split gate/up:down:combine;
  compute the per-layer last-arrival time minus the time the last gate/up+down could have finished if started
  at each arrival. Kill if hideable < 5.0 ms/cycle or if second-half-round capacity < hideable time.
- confidence: med — arithmetic flips the 15 GB kill with measured 10.7 GB numbers, but the 2.7× τ scaling and
  the down-per-arrival slot mapping are unverified against `MoE.cpp` kernels; needs the offline replay.

### IDEA B — GPU-side arrival signals remove the 3.5 ms tax (L18 × L22, the multiplying pair)
- lens / stance: L18 / integrator — pairs with L22 (GPU-side event waits, command-buffer structure). This is
  the pair that multiplies rather than adds: it does not add a second gain, it removes the per-arrival cost
  that scales with the number of arrivals and would otherwise eat most of Idea A.
- mechanism: The SSD reader threads signal a `metal::SharedEvent` on each piece completion
  (`MetalBackend::SharedEvent::signal`, `runtime/metal/MetalBackend.mm:1960`). The existing `CommandGraph`
  carries `signal`/`wait` steps and `hostDeferred`/`resume` plus `HostStepGpu::Awake`
  (`runtime/metal/CommandGraph.hpp:86-90,97-113`) and already encodes waits into command buffers
  (`MetalBackend.mm:1243-1307,1685-1699`). Enqueue one command graph that waits on the arrival events and
  dispatches the Idea A repack+gate/up+down for each landed piece; the CPU never round-trips per expert.
  Preserve a fixed number of events (one per second-half-round wave, ~2–4) rather than one per expert.
- exact because: events change only dispatch ordering, never operands or the combine order; all dispatches
  write the same slots and `moe_combine` still runs once at the end. Sampling/greedy output unchanged.
- memory delta: +0 MB (events are tiny; reuse graph-owned step storage). No footprint / Cached Files change.
- gain arithmetic (DERIVED): Idea A's net after the 3.5 ms tax is +3.4%; removing it gives +5.7% full-pass
  (8.75 ms vs 5.25 ms hidden). Event-listener notify cost ≈0.3 ms
  (`MetalBackend.mm:688`, MEASURED in-source comment); 2–4 events ⇒ 0.6–1.2 ms, leaving 7.6–8.2 ms →
  12.76–12.84 tok/s (+4.7–5.3%). Multiply, not add: without Idea A there is nothing to wait for; without
  Idea B, Idea A nets ≤+3.4%.
- dead-list check: the kill explicitly rests on "each extra host step costs ~3.5 ms/cycle"
  (`splash-overlap-expert-wait/implementation_notes.md:69`; `70/ideas/LOG.md:17`). Changed condition: the
  host step is replaced by a GPU-side event wait whose scaffolding is already in the shipped engine
  (`CommandGraph.hpp:86-90`; `MetalBackend.mm:1243-1307`) — no new host synchronization. Note L22-style
  GPU waits were flagged "PARTIAL — no result found" (`F8a-a.md:58`), so this is unverified, not dead.
  Rejected pairing recorded above: L18×L23 (direct-to-Metal) cannot remove the repack this way.
- cheapest offline test: a unit test on `CommandGraph` + a fake SharedEvent that counts host round-trips
  per cycle for N=2,4,8 arrival waves; kill if any CPU `wait()` appears in the wave path or if per-event
  notify cost >1 ms. Separately, replay arrival timestamps to confirm 2–4 waves capture ≥90% of the
  8.75 ms hideable budget.
- confidence: med-low — plumbing may work as scaffolded, but CPU→Metal event signalling from the read
  threads is new code and the 0.3 ms listener figure is a source comment, not a 10.7 GB measurement.
