# w1-L17-arch — L17 (SSD idle-gap anatomy) × archaeologist stance

Read: WORKER-RULES, LENSES, FACTS.md, spec.md, dead lists (README, SIXTY_SHORTLIST, 72 tasks, w0 F8 reports).
No model loaded, no build, no file edited except this report. Engine paths are `wt-59-t4i` = shipped binary tree.

## Archaeology verdict first: every gap-fill knob is already ON or already killed at 10.7 GB

The archaeologist question ("what is half-built / flag-gated off / tuned for 15 GB, and what would it do at
10.7 GB?") has a mostly-negative answer for L17. The shipped config (`~/.kaplumba/bin/splash-chat:25-45`)
already sets the entire overlap stack:

| Mechanism (flag) | Default in source | Shipped @10.7 GB | What it does | Dead-list verdict |
|---|---|---|---|---|
| `SPLASH_EXPERT_EXECUTION` | `full` (`ExpertExecution.hpp:36-53`) | **`overlap`** (`splash-chat:26`) | Deferred host step: resident gate/up runs while demand experts are read (`ExpertStore.cpp:4093-4100`) | KILLED overlap-vs-full flat 11.330 vs 11.331 (`w0-F8a-a.md:79`, `w0-F8e-b.md:32`) |
| 1-layer lookahead chain | off (`splash-lookahead-partial/spec.md:13`) | **ON** (`splash-chat:39`: `LOOKAHEAD_PARTIAL`, `REUSE_DOWN`) | Next layer's front half + router runs in the *same* deferred window (`Qwen4ExpTarget.cpp:649-656`, `ExpertStore.cpp:4101-4116`) | depth>1 KILLED: d1 13.37 → d2 12.25 tok/s (`wt-59-t4i/spec/splash-deep-lookahead-default/tasks.md:6`) |
| `SPLASH_EXPERT_EARLY_AHEAD` | off | **ON** (`splash-chat:30`) | Starts next block's predicted reads on the last decode round (`ExpertStore.cpp:3452-3463`) | prefetch family KILLED (05/09/11/14/36/38/39/46/72 D30, FACTS.md:114) |
| `SPLASH_EXPERT_DEFER_AHEAD_WAIT` | off | **ON** (`splash-chat:32`) | Starts demand reads first, waits for in-flight ahead pieces afterwards (`ExpertStore.cpp:1994-1997,2024-2030`) | early-spec-submit variant KILLED −0.5% (`w0-F8a-a.md:101`) |
| `SPLASH_EXPERT_DECODE_HOST_STEP_GPU` | `awake` (`ExpertExecution.hpp:18-21`) | **default awake** | GPU spin keeps clocks up across streamed loads: 75-80 µs cold vs 12-22 µs awake (`MetalBackend.mm:1216-1234`) | spin removal KILLED, ~0 ms/cycle (`w0-F8a-a.md:80`) |
| reader counts | 32 (`SsdReaders.hpp:58`) | **8 demand + 6 ahead** (`splash-chat:31`) | — | reader-count sweep KILLED (`w0-F8e-a.md:21`, `w0-F8e-c.md:74`) |
| `SPLASH_SPEC_PIECE_BYTES` / `DEMAND_PIECE_BYTES` | 0 = one piece / 1 MiB ahead (`ExpertStore.cpp:293,1766-1770`) | **not set** | 15 GB-era tuning knobs for read granularity | both KILLED: 14.55 → 13.83/13.49 and 14.3 → 14.0 (`w0-F8e-c.md:173-174`) |
| `SPLASH_EXPERT_SERVICE_TIMING`, `SPLASH_EXPERT_SLOT_TRACE` | **off** (`ExpertServiceTiming.hpp:15-17`, `ExpertStore.cpp:100-104`) | **never enabled at 10.7 GB** | Built per-batch read timing + wall read timelines | **NOT on any dead list** — see Idea 1 |

Structural fact: at 10.7 GB a decode load is **one round**. `roundPlaces()` stages all places for decode
(`ExpertStore.cpp:1036-1037`), `routable ≤ rows×top_k ≈ 8×10 = 80` (FACTS.md:66,74) is far below the
2362 slots (FACTS.md:53). So `round==0` (the only deferred round, `ExpertStore.cpp:4092-4124`) covers the
whole load: the overlap machinery is structurally maximal, not half-finished. This is why FACTS records
`o ≈ 0` (FACTS.md:133) even though `execution=overlap` is on: the *remaining* fixed work (dense kernels,
lm_head, host staging) is upstream of any read and has no read window to hide in. `SPLASH_EXPERT_EXECUTION`
is the archaeologist's main "half-built" candidate, and it is already spent.

---

### IDEA 1 — Spend the only unspent archaeological lever: enable the built-but-off SSD idle-gap instrumentation at 10.7 GB

- lens / stance: L17 × archaeologist (built, wired to `/status`, explicitly named by FACTS but never run at the target config).
- mechanism: Set `SPLASH_EXPERT_SERVICE_TIMING=1` and `SPLASH_EXPERT_SLOT_TRACE=<bounded path>` on the
  shipped 10.7 GB config. Both parsers are already in the binary (`ExpertServiceTiming.hpp:9-17`;
  `ExpertStore.cpp:100-104,206-219`): the trace emits `read_start`/`read_finish`/`read_ahead_start` with
  `timestamp_ns` (`ExpertStore.cpp:1882,1931,3003`) and is bounded by
  `SPLASH_EXPERT_SLOT_TRACE_LIMIT_BYTES`. `/status` already publishes `service_timing_enabled`,
  `reader_timing{elapsed_ns,queued_task_ns,service_task_ns}` per use and `last/total_host_spin_gpu_ms`
  (`Status.cpp:173,196-199,680-683`). Caveat: `queued/service_task_ns` are **worker-time sums, not wall
  wait** (`SsdReaders.hpp:87-90`) — the *wall* idle gap must come from the trace timestamps. This closes
  the one R1 fact still missing: "SSD busy % at 10.7 GB is NOT measured" (FACTS.md:148-149), and fixes the
  uncalibrated `h` in `model/frame.py` (FACTS.md:136-137).
- exact because: read-only diagnostics. No read destination, route, expert value, kernel order, q or verify
  rule changes. The trace file is off the engine's memory path and size-bounded; it cannot change tokens or
  the sampling distribution.
- memory delta: 0 MB steady (a few counters in existing `ExpertStoreStats::Use`; trace is a bounded file on
  disk, `ExpertStore.cpp:103`). Total stays ≤10.7 GB; Cached Files and wired memory unchanged.
- gain arithmetic: **0 direct** — this is an enabler, not a speed change. It gates the frame lever:
  `h=1 → 14.7 tok/s`, `h=1 + R=6.69 → 20.3` (FACTS.md:137-140); L17-alone cannot reach 24.4. Prior
  measurement says extra movable overlap has only 2.7-4.2% GPU headroom (`w0-F8e-b.md:32`), i.e. 4.5-7.1 ms
  of the 168.2 ms/cycle (FACTS.md:15) → cycle 161-164 ms → **12.5-12.8 tok/s** [DERIVED from FACTS τ=2.055].
  So expect the measurement to *bound* h, not to reveal a 24.4 path.
- dead-list check: closest kills are the read-granularity flags `SPLASH_DEMAND_PIECE_BYTES` /
  `SPLASH_SPEC_PIECE_BYTES` (`w0-F8e-c.md:173-174`) and "overlap vs full" (`w0-F8a-a.md:79`) — all are
  *speed* changes, not the diagnostic. The diagnostic flags appear in no kill report. Changed condition:
  FACTS.md:148-149 names `SPLASH_EXPERT_SLOT_TRACE` as the way to measure the 10.7 GB busy % **and says the
  number does not exist**; the only archived trace with these events is from a different (per-pool, Nov 4)
  config, so no 10.7 GB measurement can be cited yet.
- cheapest offline test: **already run here, no model.** Prototype on the saved trace
  `spec/splash-mtp-memory-lifetime/research-evidence/qfn-mtp-slot-trace.jsonl.gz` (streamed, 20,338
  `read_start`/20,338 `read_finish`, span 10.157 s): integrating active-readers over event timestamps gives
  **busy 5.188 s / idle 4.968 s = 51.1% busy** [MEASURED from file]; one 3641 ms idle run (between turns)
  dominates. Excluding gaps >100 ms: **busy 79.6%** (5.188 s busy, 1.327 s idle) [MEASURED]. This proves
  the trace timestamps are sufficient to compute a wall busy/gap histogram with a ~20-line streaming script;
  sabotage test for the eventual 10.7 GB script: shift `read_finish` by +1 ms and confirm the gap histogram
  moves. Note the archived trace is a **different config** (per-block pools, not the shared 2362-slot pool)
  — it validates the method, not the 10.7 GB number.
- confidence: **high** — flags, parsers, events and `/status` fields were all verified in source, and the
  offline prototype produced numbers from a saved trace without loading the model.

---

### IDEA 2 — Do not stage another overlap flag: the deferred window is full and the rest is dead (negative result)

- lens / stance: L17 × archaeologist (source audit of every deferral/overlap mechanism, with the 10.7 GB verdict).
- mechanism: No change proposed. The audit (ledger above) shows the only deferred interval
  (`graph.hostDeferred` → `graph.resume`, `ExpertStore.cpp:4093-4117`) already carries resident gate/up
  **and** the next layer's resident-only front half + router; deeper chains were measured slower
  (`wt-59-t4i/spec/splash-deep-lookahead-default/tasks.md:6`). Host read-plan work before the first read was
  measured at 0.18 ms/cycle (`w0-F8e-b.md:35`); per-arrival compute ≤3.2 ms (`w0-F8e-b.md:32`); finalize→submit
  is 2.28 ms and was withdrawn as a gain (`w0-F8e-b.md:38`); spin removal 0 ms (`w0-F8a-a.md:80`).
  `SPLASH_EXPERT_EXECUTION=full|serial` remain as built comparison modes but only as controls, not gains.
- exact because: n/a — no change. Any *new* reuse of the deferred window is exact only if it reads the same
  bytes into the same spans and keeps the fixed combine order; that is exactly why the shipped resident/lookahead
  work is safe and why the killed variants bought nothing.
- memory delta: 0 MB.
- gain arithmetic: 0 (all of this is already inside the measured 12.19 tok/s baseline, FACTS.md:12). Even a
  perfect `h=1` is 14.7 tok/s and `h=1 + R=6.69` is 20.3 (FACTS.md:138-140): flipping flags in this family
  cannot clear 24.4. The honest archaeologist bottom line is that L17 contributes a **diagnostic and a ceiling**,
  not a new speed stage.
- dead-list check: `w0-F8e-b.md:32` (headroom 2.7-4.2% < 5% gate), `w0-F8a-a.md:79` (overlap vs full flat),
  `w0-F8a-a.md:101` (early submit −0.5%), `w0-F8e-b.md:35` (D1 0.18 ms/cycle), `w0-F8a-a.md:80` (spin 0 ms),
  `w0-F8e-c.md:173-174` (piece sizes). No changed condition exists: these were measured at 15 GB/9.4 GB, but the
  10.7 GB cycle is *longer* (168.2 vs 123.4 ms, FACTS.md:15,40), which only shrinks the already-small h fraction.
- cheapest offline test: the static source audit above (all `path:line` cited) — no model, no script needed.
- confidence: **high** for the "already on / already killed" verdict; the only residual uncertainty is the
  unmeasured 10.7 GB wall busy% (Idea 1), which cannot create a new flag-level lever, only size the existing one.
