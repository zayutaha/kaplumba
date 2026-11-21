# w1-L19-arch — Queue discipline, archaeologist stance

Read-only. No model loaded, no build, no files changed except this report. Every number below is MEASURED from a cited source on disk, DERIVED by my arithmetic on cited numbers, or labelled GUESS. Engine tree: `/Users/zayaantaha/.kaplumba/dev/wt-59-t4i` (= shipped binary's tree, FACTS.md:11).

## Bottom line

**0 idea records.** Every half-built, flag-gated, or 15 GB-era queue mechanism I could find in the read path is either already live at 10.7 GB or independently killed with a live measurement at this config. The only genuinely inert artifact (`ExpertReadSchedule`) is un-wired scaffolding whose policy is now inside `SsdReaders`. No changed condition invalidates any kill (WORKER-RULES §7 / spec.md:38-39). Disposition below is the archaeology deliverable; the three other L19 stances already cover the two surviving *ordering* sketches (LPT, EDF) — I do not duplicate them.

## Archaeology disposition — what is in the source and what it does at 10.7 GB

| mechanism | source / flag | default → shipped | tuned for | 10.7 GB consequence | verdict |
|---|---|---|---|---|---|
| Scheduled read queue: `Priority::{Demand,Speculative}`, demand-first → earliest-deadline → FIFO, per-task byte budget, demand reserve, cancel-on-route | `SsdReaders.hpp:63-71,184-221,251-270`; `SsdReaders.cpp:583-633`; `ExpertStore.cpp:2124-2125,2990-2996,2015-2018` | always on; demand submitted on all readers, ahead on `SPLASH_AHEAD_READERS`=6 (`splash-chat:31`; `ExpertStore.cpp:2989`) | engine default `kSsdReaders=32` (`SsdReaders.hpp:58`), budget 128 MiB / demand reserve 64 MiB "holds 32 expert reads at the 4 MiB piece size" (`RuntimeResources.mm:734-744`; `WeightImages.hpp:19`) | demand is ~8.3 MB/layer (DERIVED, `w1-L19-phys.md:26` from FACTS.md:13-15,65,70) — ~8× below the reserve; a demand wave is admitted in one shot, so there is no queue to reorder | **SHIPPED; no headroom** |
| Deadline metadata | `SsdReadRequests.hpp:17-32`: Demand 30 s watchdog, Speculative 100 ms; no env knob | compiled constants | 30 s is deliberately a watchdog, so EDF degenerates to FIFO inside a demand wave | at 10.7 GB a cycle is 168.2 ms (FACTS.md:15) > the 100 ms spec lifetime; whether the spec deadline actually drops useful reads is NOT MEASURED — no `deadlineMisses`/`expiredBeforeAdmission` counter saved at 10.7 GB (`SsdReaders.hpp:73-80`; only wiring noted at `splash-iq3-sustained-42-47tps/implementation_notes.md:1002-1016`) | **HALF-BUILT/INERT; gate only, not an idea** (L19-lite IDEA 2 already proposes real deadlines) |
| `ExpertReadSchedule` — CPU-only admission policy with priority, EDF, byte budget, cancel/finish | `ExpertReadSchedule.hpp:26-255`; only caller is `dev/tests/engine/expert_read_schedule_test.cpp`; source note: "a CPU-only policy queue, with no I/O or runtime call sites" (`splash-iq3-sustained-42-47tps/implementation_notes.read-scheduler.md:5-6`) | never wired | a "future read pipeline" | its policy now lives in `SsdReaders` (row 1); reviving it changes no bytes, no order | **DEAD SCAFFOLDING** |
| `SPLASH_DEMAND_PIECE_BYTES` / `SPLASH_SPEC_PIECE_BYTES` (split extents) | `ExpertStore.cpp:1762-1770`; `PackedMerge.hpp:23-42` | 0 (one piece) → unset in `splash-chat` | off | demand split A/B: exact but median 14.3→14.3/14.0 tok/s and read latency flat (`splash-sampled-tgs/evidence/demand-pieces-ab.md:42-45`); spec split: −5%/−7% (`spec-pieces-ab.md:2-5`) | **KILLED (MEASURED)** |
| `SPLASH_PACKED_MERGE` | `ExpertStore.cpp:1752-1753`; `PackedMerge.hpp:11-21` | Off → unset | off | single run looked promising (13.09) but ABAB×2 gave 11.95/11.52 vs control 12.09–12.34 (`69-ten-gb-no-loss/implementation_notes.md:328-338`; `w0-F8c-c.md:41`) | **KILLED (MEASURED)** |
| `SPLASH_SSD_READERS` / `SPLASH_AHEAD_READERS` | `SsdReaders.cpp:15-24`; `ExpertStore.cpp:294,2989` | 32/8 → **8/6** (`splash-chat:31`) | launcher value predates 10.7 GB work | 16/12 = 12.48 vs 12.09–12.54 noise (`69…/implementation_notes.md:336`, `w0-F8c-b.md:28`); AHEAD 8 = −4.6% (`w0-F8e-c.md:114`); AHEAD 4→2 raised demand GB/s but lost tok/s (`w0-F7-c.md:25`) | **KILLED (MEASURED)**; dead list `README.md:28` |
| `SPLASH_EXPERT_READ_AHEAD=bounded:N` (group cap) | `ExpertReadAhead.hpp:12-59`; enforced only in `Bounded` mode at `ExpertStore.cpp:2953-2955` | engine `baseline` → shipped `baseline` (`splash-chat:28`); `PREFETCH_LIMIT=10` at `:30` | 15 GB profiles used bounded:1/4 (`splash-iq3-expert-prefetch-50tps/handover.md:38-41`) | aggressive bounded:4/limit:4 = 5.90 tok/s (`w0-F8e-a.md:17`); bounded:8 cut group starts but not bytes (`w0-F8e-a.md:18`); limit sweep within noise (`prefetch-limit-ab.md:55-61`) | **KILLED (MEASURED)** |
| `SPLASH_EXPERT_DEFER_AHEAD_WAIT=1`, `SPLASH_EXPERT_EARLY_AHEAD=1` | `ExpertStore.cpp:1994-1997,2024-2031,3452-3463`; early path gated on `!predictorAdmissionEnabled` (`:3777`, unset in shipped env) | off → **both ON** (`splash-chat:28,32`); predictor gate is false so early path is active | shipped/tuned with the 8/6 reader config | `DEFER_AHEAD_WAIT=0` only tested at prefill, noise-level (`49-prefill-465-ttft-500/implementation_notes.md:86`); early-spec-submit variant −0.5% (`w0-F8a-a.md:101`) | **SHIPPED; no untested 10.7 GB decode lever** |
| `SPLASH_EXPERT_SLOT_TRACE` `read_start`/`read_finish` | `ExpertStore.cpp:100-104,1880-1887` | off → unset | instrumentation | the only way to measure SSD busy % at 10.7 GB, explicitly open (FACTS.md:148-149) | gate, already claimed by `w1-L32-arch.md`; **not duplicated here** |

**Archaeologist's observation.** The two constants that are genuinely "tuned for a different config" — the 128 MiB / 64 MiB byte budget (`RuntimeResources.mm:738-739`, comment says 32 reads × 4 MiB) and the 32-reader default (`SsdReaders.hpp:58`) — are both non-binding at 10.7 GB: the shipped launcher forces 8/6 readers (`splash-chat:31`) and a demand wave is ~8.3 MB against a 64 MiB reserve. Retuning them cannot change bytes/token, τ, or the fixed 32.73 ms/cycle (FACTS.md:131), i.e. cannot move the answer.

## Frame bound (re-derived, so the 0-idea verdict is auditable)

Using only FACTS.md numbers: τ = 1377/670 = 2.0552, B = 472.6 × τ = **971.3 MB/cycle**, physical bytes = B × (1 − 0.301) = **678.9 MB/cycle**, G = 32.73 ms, ceiling R = 6.69 GB/s (FACTS.md:13-15,86,131-133).

```
R = 6.69 : cycle = 32.73 + 678.9/6.69 = 134.22 ms → 2.0552/0.13422 = 15.31 tok/s   (FACTS.md:140 says 15.3)
24.4     : cycle = 2.0552/(24.4/1000) = 84.23 ms → SSD budget 51.50 ms
           required R = 678.9/51.50 = 13.18 GB/s = 1.97× the measured ceiling
```

Queue discipline can only move R toward its ceiling; it cannot change B, f, τ or G (FACTS.md:131-133). **Absolute ceiling of this lens = 15.3 tok/s**, 9.1 short of 24.4. (At R=4.84 the same formula gives 11.88 vs the measured 12.19 — the frame's documented ~3% in-sample error, FACTS.md:129; I quote FACTS' own 12.19/168.2 ms as the baseline.)

## IDEA RECORDS: 0

Why zero, stated explicitly:

1. All four sub-mechanisms named in L19 (demand priority, longest-first, reader counts, split reads) are checked above: demand priority is shipped and its proposed gain killed (`w0-F8a-a.md:16`); reader counts and split reads are killed with live numbers at this config; longest-first is already proposed by `w1-L19-lite.md` / `w1-L19-cont.md` and bounded to ≤+0.3 tok/s there.
2. The two un-wired/constant mechanisms I found (`ExpertReadSchedule`, the 30 s/100 ms deadlines) have no 10.7 GB measurement that could justify a changed condition, and one is scaffolding with no call site.
3. The frame bound (15.3 tok/s) is below 24.4 even with a perfect queue, so no L19 mechanism can be a headline lever; re-proposing a killed lever would violate spec.md:38-39 / WORKER-RULES §7.

## Cheapest offline test that could change the verdict (a gate, not a gain)

Replay `69…/t3/oracle/routes.jsonl` (592 cycles × 48 layers, FACTS.md:101-103) with per-format expert byte sizes (FACTS.md:68-69) and the coalescing rule (`ExpertStore.cpp:2104-2110`): compute demand pieces/layer and simulate 8-lane FIFO vs LPT. The archaeology prediction is **≤1 wave/layer** (~8.3 MB/layer, DERIVED above, against 8 readers and a 64 MiB reserve), hence LPT ≈ FIFO. Sabotage: multiply synthetic routes 8× so >64 pieces/layer queue — LPT/FIFO makespan must then diverge; if it does not, the simulator cannot discriminate and the test is void. Expected verdict: confirms 0 ideas; do not spend a model run on L19.
