# L38 — Engine archaeology 1, stance = physicist (hy4 `w1-L38-phys`)

## 1. The bound before any idea

Target 24.4 tok/s = **41.0 ms/token**; today 81.85 ms/token (FACTS.md:32,14). Need **−40.85 ms/token**, i.e. −83.9 ms/cycle at τ=2.055 (FACTS.md:15). The calibrated frame is
`wall_cycle = G + B·(1−f)/R`, G=32.73 ms/cycle, R=4.84 GB/s, f=0.301, B=MB/token×τ, overlap o≈0 (FACTS.md:131-133). Every flag can only move one of G, R, f or B. Bound each:

| frame term | absolute ceiling from FACTS | what the off-default flag family can do |
|---|---|---|
| G (compute+host) | **G→0 gives 14.7 tok/s** (FACTS.md:138) → max **+2.51 tok/s**. This is the hard ceiling of *every* flag that touches fixed work. | `SPLASH_EXPERT_EXECUTION` default `full` (ExpertExecution.hpp:52), shipped `overlap` (splash-chat:26); the third mode `serial` is a control, measured over full/serial ≈0% (w1-L20-cont.md:18). `SPLASH_EXPERT_DECODE_HOST_STEP_GPU` default `awake` (ExpertExecution.hpp:18-21), its `idle` alternative is arithmetic ~0 ms and KILLED (w0-F8a-a.md:80). `SPLASH_MOE_TILE` variants ceiling +1.7% (w1-L38-cont.md:30-33). Realisable sum ≤+0.4 tok/s. |
| R (SSD rate) | physical 6.69 GB/s ceiling (FACTS.md:86,121) → 15.3 tok/s (FACTS.md:138), max +3.1 tok/s. | No flag changes hardware; reader-count sweeps are KILLED (w0-F8e-c.md:76-78). 0 tok/s from flags. |
| B (bytes) | remove **all** 12.4% unused prefetch → 13.2 tok/s (FACTS.md:141); perfect replacement/Belady 74.2% hit → 19.0–19.7 tok/s (FACTS.md:36-38,143). These are the ceilings of the whole prefetch/replacement flag families, realisable only with oracle knowledge. | `SPLASH_EXPERT_READ_AHEAD=bounded:N` (parser ExpertReadAhead.hpp:42-59, cap enforced ExpertStore.cpp:2953-2954): byte bound 58.7 MB/token → 13.6 tok/s, but 15 GB live screens are null/negative and the changed condition makes it *less* valuable at 10.7 GB (w1-L39-arch.md:56-72, w0-F8e-c.md:79-80). `SPLASH_PACKED_MERGE`, `SPLASH_SPEC_PIECE_BYTES`, `SPLASH_DEMAND_PIECE_BYTES` are KILLED (w0-F8e-c.md:173-175). |
| f (page-cache fraction) | already 0.301 from shipped flags, worth +1.72 tok/s at identical footprint (FACTS.md:88, splash-chat:35). No off-default flag raises it without growing Cached Files, which the user forbids (spec.md:31-32). | see IDEA below. |

Stacking the three best frame levers (h=1, R=6.69, −12.4% bytes) still gives only **23.1 tok/s** (FACTS.md:142) — 1.3 short of target. The flags that define the replacement ceiling (`SPLASH_EXPERT_ORACLE_ROUTES`, `SPLASH_EXPERT_ORACLE_EVICT`; ExpertStore.cpp:3778-3784, ExpertOracle.hpp:3-6) are explicitly **DIAGNOSTIC ONLY**, not deployable; they certify that no replacement flag can reach 24.4.

**Lens verdict: the absolute ceiling of L38 is ≤+2.5 tok/s (14.7 tok/s, from zeroing all fixed work). The realisable part is ≤+0.5 tok/s. Zero off-default flags clear the 2x bar.** The shipped config has already deployed every performance flag that touches a frame term: `EXPERT_EXECUTION=overlap` (splash-chat:26), `READ_AHEAD=baseline` (28), `PREFETCH_LIMIT=10` (30), `SSD_READERS=8`/`AHEAD_READERS=6` (31), `DEFER_AHEAD_WAIT=1` and `CACHE_POLICY=lrfu` (32), `READ_CACHE=1` + `SELECTIVE_CACHE=unbounded` (35), `LOOKAHEAD_PARTIAL`/`REUSE_DOWN` (39). "Off by default" here means "already superseded by a shipped setting" or "measured dead", not "unused lever". An independent audit reached the same conclusion (69-ten-gb-no-loss/research-agents/implementation_notes.md:11-14, cited by w1-L38-inte.md:4-7).

## 2. Idea records

### IDEA SPLASH_WEIGHT_NOCACHE=0 — the only alternate value that touches f; hard-killed
- lens / stance: L38 / physicist — bound first, then kill.
- mechanism: `WeightSource.cpp:82-97`: `nocache` defaults true and the shipped config sets `SPLASH_WEIGHT_NOCACHE=1` (splash-chat:26), putting `F_NOCACHE` on the model-weight fd. Setting `=0` removes F_NOCACHE and adds F_RDAHEAD (`:95-96`), making the one-time weight load cacheable. Expert reads already use a separate cacheable fd via `SPLASH_EXPERT_READ_CACHE=1` (ExpertStore.cpp:392-395; splash-chat:35).
- exact because: an `fcntl` cache policy changes only where the OS stores bytes; tensor values, repack, routing, expert order, candidate ranking and `u·q < p` acceptance are untouched.
- memory delta: **0 MB arena**; but Cached Files would rise, and spec.md:31-32 forbids any Cached Files growth (user declined twice). This alone disqualifies it.
- gain arithmetic: dense target weights are resident (FACTS.md:55), so post-load demand reads on this fd are ≈0 bytes/token (DERIVED). The flag cannot change B, τ, R or f: it only moves the *one-time* load's pages into the file cache, which is exactly what the shipped pairing prevents to avoid evicting expert pages (ExpertStore.cpp:386-391). Δwall = 0.142·0 = 0 ms/token → **12.19 tok/s, Δ=0** (DERIVED from FACTS.md:24). Even its most generous reading (f 0.301→0.45) does not reduce B, so the frame gives no gain.
- dead-list check: page-cache double-copy kill (FACTS.md:117-118; README.md:30) and the explicit shipped design note that `WEIGHT_NOCACHE=1` protects expert pages from the weight load (ExpertStore.cpp:390-391). No changed condition: same box, same memory gate.
- cheapest offline test: source inspection only (done above) plus `stat` of the model file to confirm dense weights are resident after load (FACTS.md:55); no model load, no build.
- confidence: **high** it is both zero-gain and gate-forbidden. Do not spend an A/B slot.

## 3. Off-default flags checked and bounded without a record (de-dup for the coordinator)

- `SPLASH_EXPERT_EXECUTION=serial` (ExpertExecution.hpp:36-53): third mode, never shipped; moves resident gate/up *after* the read wait, so it cannot exceed shipped `overlap` (w1-L20-cont.md:18). Bound ≤0.
- `SPLASH_EXPERT_DECODE_HOST_STEP_GPU=idle` (ExpertExecution.hpp:18-21): bound ≤0, already KILLED (w0-F8a-a.md:80; w1-L17-arch.md:18).
- `SPLASH_EXPERT_READ_AHEAD=bounded:N`: full byte bound and kill already written by w1-L39-arch.md:41-73; not re-proposed.
- `SPLASH_VERIFY_PRIOR` / `SPLASH_VERIFY_REFIT_CYCLES` (`VerifyBudget.cpp:85-112`): env-tunable, off by default, never tested at 10.7 GB, but they only retune the online row-cost model (FACTS.md:75-76). Bound by the τ/row economics (0.079 τ/row, FACTS.md:28) and the kSampledMaxRows=4 cap: ≤+2%, same row-count family as w1-L38-lite's sequential-rule idea and L14's explore/cap knobs. Not a new lever.
- `SPLASH_EXPERT_PREFETCH_DISABLE`, `SPLASH_EXPERT_TOKEN_TABLE_*`, `SPLASH_LOOKAHEAD_DEEP_*`, `SPLASH_EXPERT_COLD_SCORE_*`, `SPLASH_PREDICTOR_*`: dead families 05/09/11/14/36/38/39/46 (FACTS.md:114-115; w1-L37-arch.md:17-18); token table also live-rejected at 11.91 vs 12.19 tok/s (splash-chat:41).
- `SPLASH_DRAFT_*` shape knobs (`SPLASH_DRAFT_ATTENTION_SPLITS`, `_CONVOLUTION_STAGES`, `_SAMPLING_SHARDS`, `_SELECTOR_RANK`, …) are **compile-time `#define`s** (ExecutionGeometry.h:29,43,48; DraftAttention.h:33), not env flags; the whole drafter is a GUESS 7 ms/cycle (FACTS.md:48; w1-L26-phys.md:11), so even zeroing it caps at +4% and removing it collapses τ. Not flag archaeology.
- Remaining 182 off-shipped `SPLASH_*` names are trace/dump/test hooks, prefill-only knobs, or oracle/debug modes; a name-by-name sweep against the other w1 reports (script: regex over engine sources vs `splash-chat` vs `work/w1/w1-*.md`) found no unclaimed name that touches G, R, f or B.

**Realisable contribution of L38:** not a speed switch. It is the off-by-default *instrumentation* (`SPLASH_EXPERT_SLOT_TRACE`, `SPLASH_GPU_OP_TIMES`, `SPLASH_EXPERT_SERVICE_TIMING`) that can first measure SSD busy % and the overlap h at 10.7 GB, both NOT MEASURED (FACTS.md:48,149); that gate is already proposed by w1-L38-inte.md:14-42. Until it is measured, no flag-only plan should claim the h lever.
