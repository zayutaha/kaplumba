# w1-L22-cont — lens L22 (GPU-side event waits / command buffers / host sync), stance contrarian

## Frame attack (read this before the records)

**What must be true for L22 to contribute to 24.4.** Two things, neither true on disk:
(1) the 32.73 ms/cycle fixed GPU+host term `G` must be separable from the SSD wait and hideable under it
(`h≈1`, `model/frame.py:7-9` — explicitly "NOT calibrated", `frame.py:6`); and (2) even then the SSD term must
also shrink, because `FACTS.md:139-142` gives h=1 → 14.7, h=1+R6.69 → 20.3, h=1+R6.69−12.4% bytes → **23.1
tok/s, still below 24.4**. With the only measured value h=0 (`speed_model.py:27,77`, free fit pins o=0 at
`speed_model.py:30`), 24.4 needs ≤174 MB/token (`FACTS.md:144`) — a ×2.72 byte cut that Belady at 2362
(253.8 MB/tok, `FACTS.md:36`) cannot deliver (`FACTS.md:143`: 19.0 tok/s). L22 changes bytes not at all; it is
an optional stackable enabler, never a path to 2x.

**The FACTS number that makes it impossible.** `FACTS.md:15`: 168.2 ms/cycle today vs 84.3 ms/cycle required
(41.0 ms/token `FACTS.md:32` × τ 2.055). That is an 84 ms/cycle cut; L22's *entire* envelope `G` is 32.73 ms
(19.5% of the cycle, `frame.py:9`), and its realisable portion on disk is ≈1.5 ms/cycle (~1%, `w0-F8b-b.md:36`).
The 135.5 ms/cycle SSD term (DERIVED: 971 MB/cyc × 0.699 / 4.84 GB/s from `FACTS.md:14,20,131`) is the dominant
term and L22 does not touch it.

**The angle everyone missed (and it cuts against the lens).** `o=0` is justified by "gpu_ms/wall_ms = 99.8%"
(`speed_model.py:27`, F4-b:11). But on the shipped 10.7 GB BASE run the same counters are
`total_host_spin_gpu_ms` = 106.818 s and `total_gpu_ms` = 112.523 s over 4 turns (MEASURED,
`69…/t9/tenGB/BASE_1/result.json`, `status_delta[*]`), i.e. **94.93% of "GPU ms" is a 1-thread GPU spin kernel**
(DERIVED), = 159.4 ms/cycle out of 167.9 ms/cycle (DERIVED, 670 cycles `FACTS.md:13`). That kernel is encoded
on purpose (`runtime/metal/MetalBackend.mm:1332-1347`); an `MTLSharedEventListener` wake costs ~0.3 ms so the
runner spins instead (`MetalBackend.mm:677-688`). So "GPU busy" is a spin occupancy, not useful compute, and
`GPUEndTime−GPUStartTime` spans read-idle gaps — the 99.8% ratio **cannot** prove that SSD reads and fixed work
do not overlap. The coordinator should not write h=0 into the forecast as a physical law; it should measure SSD
busy %, which is still NOT MEASURED (`FACTS.md:149`). Note the free fit still pins o=0 (`speed_model.py:30`), so
this is a measurement critique, not a claim that h is large.

## IDEA 1 — Zero the uncalibrated h rows in the R6 stack forecast

- lens / stance: L22 / contrarian (frame kill, not an engine change).
- mechanism: `model/frame.py:7` defines h as an uncalibrated extension; `FACTS.md:137-145` nevertheless builds
  the most attractive stack rows on h=1 (14.7 / 20.3 / 23.1 tok/s, "only 392 MB/tok needed"). Set h=0 — the
  single fitted/measured value (`speed_model.py:27,30,77`) — in every R6 stack row and remove the h=1 rows from
  `PLAN-2X.md`. Keep L22 at 0 tok/s in the forecast until an offline trace measures h>0. No kernel, buffer,
  routing or sampling code is touched.
- exact because: pure analysis of existing numbers; no change to greedy tokens or the sampling distribution.
- memory delta: 0 MB; total stays ≤10.7 GB.
- gain arithmetic: h=0, R=4.84, f=0.301, τ=2.055 → wall = 32.73 + 971×0.699/4.84 = 172.9 ms/cycle → 11.9
  tok/s (DERIVED from `frame.py:9-16`, `FACTS.md:14-15,131`). 24.4 then needs x ≤174 MB/tok (`FACTS.md:144`);
  Belady's 253.8 MB/tok yields 19.0 tok/s (`FACTS.md:36,143`). What L22 can actually buy: 61's monolithic command
  buffer ≈1.5 ms/cycle (`w0-F8b-b.md:36`), 69's 48→1 host steps ≤+0.45 tok/s (`w0-F8c-a.md:63`), and the *whole*
  host-round-trip prize 3.48+2.28 = 5.76 ms/cycle (`FACTS.md:46-47`, `w0-F8e-c.md:154`) = 3.4% of 168.2 ms →
  12.6 tok/s (+0.4, DERIVED), inside the ±0.2–1.0 tok/s run spread (`FACTS.md:12`). None reaches 24.4.
- dead-list check: closest = 61 monolithic decode graph + GPU event waits, PARKED/KILL: 0 stale reads in
  100,032 boundaries but ~1.5 ms/cycle, T1's 5.73 ms estimate WITHDRAWN, reopen only at ≥4 ms/cycle
  (`w0-F8b-b.md:36`, `w0-F8c-b.md:21`); 70 persistent kernel + reader events +3–5% ceiling
  (`w0-F8c-a.md:93`); 39 early spec submit −0.5% (`w0-F8a-c.md:51`); D1 pre-read planning 0.18 ms/cycle
  (`w0-F8e-b.md:35`); GPU-side expert-wait headroom 2.7–4.2% and shipped overlap 11.330 vs 11.331
  (`w0-F8e-a.md:38`). Changed condition: NONE — the 10.7 GB cycle is *longer*, so 5.76 ms is a smaller share
  (3.4% vs 5.3% at 15 GB), which strengthens every kill.
- cheapest offline test: run `python3 model/frame.py` twice on the BASE inputs (`frame.py:9,37-41`), once with
  h=0 and once h=1, and tabulate the delta — that delta (≈23.1 vs ≈11.9 for the same other levers) IS this
  lens's entire unmeasured contribution. Sabotage: force `O=0.5` in `speed_model.py:77` and re-run `--sabotage`;
  if the forecast does not move >10 tok/s the script is not actually using the overlap term, so no stack row
  that depends on it may be trusted. Data: `FACTS.md:9-17` + the two scripts; no model.
- confidence: high — h is declared uncalibrated, and every on-disk attempt to realise overlap measured 0% gain.

## IDEA 2 — Treat "GPU 99.8% busy" as spin, and measure h from read/slot events before any go/no-go

- lens / stance: L22 / contrarian (measurement, not a speed mechanism).
- mechanism: extract, per 10.7 GB turn, `model_timing.decode.total_gpu_ms` and
  `total_host_spin_gpu_ms` from `BASE_1/result.json:status_delta` (already on disk), and replay
  `SPLASH_EXPERT_SLOT_TRACE` read_start/finish events (`runtime/model/ExpertStore.cpp:100`, named at
  `FACTS.md:149`) against the host-step spin windows encoded in `MetalBackend.mm:1251-1266,1332-1347`.
  Report the fraction of `G` during which at least one SSD read is in flight. That fraction bounds h; if reads
  never overlap the spin/host-step windows, h=1 is physically impossible and every h=1 stack row is deleted;
  if they do overlap already, the frame's `G` is mis-attributed and must be re-fitted before R7.
- exact because: read-only telemetry analysis; no engine change, no output change.
- memory delta: 0 MB.
- gain arithmetic: no gain claimed — this bounds the gain *others* assumed. MEASURED: spin/gpu = 94.93%,
  gpu/wall = 99.83% over 112.714 s (`BASE_1/result.json`, DERIVED). If h ≤0.2 (GUESS until the trace is
  replayed), the stack row h=1+6.69−12.4% = 23.1 tok/s (`FACTS.md:142`) falls toward ≈15–16 tok/s
  (DERIVED via `frame.py:12-16`); if h=1 were real it is still 23.1 <24.4. Either branch kills L22 as a 2x path.
- dead-list check: not a re-proposal of a killed speed idea; it fills the explicit "SSD busy % at 10.7 GB is
  NOT MEASURED" gap (`FACTS.md:149`) and re-reads a counter already used at `speed_model.py:27`. No new
  hardware, no mlock, no file-backed arena.
- cheapest offline test: the extraction above is the test — stdlib `json` over `BASE_1/result.json` plus an
  offline event replay; sabotage by deleting the spin counter from the input and confirming the script no
  longer reproduces the 94.93% figure, so the claim is tied to the field under test (AGENTS §3).
- confidence: high that the counter is spin-contaminated (MEASURED + `MetalBackend.mm:1332-1347`); med that an
  offline event replay can pin h without a live GPU run (`SPLASH_EXPERT_SLOT_TRACE` may not be captured in
  `BASE_1`; if absent, report NOT FOUND and keep h=0).
