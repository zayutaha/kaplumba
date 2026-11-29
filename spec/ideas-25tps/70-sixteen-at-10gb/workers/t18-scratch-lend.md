# Assignment T18 (I1) — lend prompt scratch to the expert cache during replies

User explicitly approved this experiment on 2026-11-20 AFTER being told resting memory rises from
~10.7 GB to ~11.5 GB. Measurement only — do NOT wire any change into splash-chat or make a flag default on.

## Read first
- Spec 70 spec.md "Additional ideas" I1/R12 and tasks.md T18/T21; plan.md "Additional ideas" I1.
- Existing code (verify in your worktree; no code change should be needed):
  Runtime.cpp:676-694 `lendSlots(need - plannedPrefillBaseline + kLendMargin, ...)`,
  Runtime.cpp:699-704 `restoreLentSlots()`, Runtime.cpp:3986-4015 release/restore on prefill completion,
  ExpertDecodeBudget.hpp:58-62 `SPLASH_EXPERT_DECODE_BYTES` (whole-process decode cap),
  RuntimeResources.mm:1328 reads the cap. The 10.7 GB launch config has EXPM=4950M and no decode override.

## Steps (work ONLY inside your worktree)
1. Copy spec 69's bench/run69.py into ./bench/ if needed. Baseline arm: EXPM=4950M, shared pool, no fixed
   slot table, page-cache flags retained, scenario tg4, installed binary ~/.kaplumba/bin/stack/splash (read-only).
2. Experiment arm: same env plus `SPLASH_EXPERT_DECODE_BYTES=<budget>` chosen to absorb roughly the 0.8 GB
   shared-prefill arena (read the code and state your chosen value and why; start around 5750M and check the
   reported footprint). Verify with `SPLASH_EXPERT_GROW_LOG=1` that the arena actually grows and stays grown
   through decode.
3. ABAB ≥3 pairs (A B A B A B) through gpujob.py, one model at a time, medians + spread. Report tok/s for
   scenario tg4 (and followup if time). Keep only if gain > spread.
4. Memory proof per arm: run69.py phys_footprint (steady + peak) AND system-wide `vm_stat` wired/cached
   (`Pages wired down`, `File-backed pages`) AND swap growth (`sysctl vm.swapusage`) — the run69 harness already
   samples these. Label MEASURED. State explicitly whether resting footprint moved from ~10.7 to ~11.5 GB.
5. Write ./out/I1-result.md: table, plain-language summary ("what got faster, by how much, what it costs in
   memory"), and a KEEP-ONLY-AS-EXPERIMENT / KILL verdict. Include a clear line: "NOT wired into splash-chat;
   needs a new user decision for default-on."

## Hard rules
- No engine code change unless strictly necessary; if added, default off behind a SPLASH_* flag.
- No installed binary/model changes; no quantisation/KV quantisation/quality loss; no new hardware ideas.
- Do not git add/commit. Finish with a short summary: chosen budget, tok/s table, memory table, verdict.

---

## RESULT (spec 72 T04, executed 2026-11-20) — KEEP-ONLY-AS-EXPERIMENT? → **KILL**

Chosen budget `SPLASH_EXPERT_DECODE_BYTES=5750M` (= 4950M + 800M, the released shared-prefill scratch); grow log on.
Installed binary used read-only (flags compiled in, no build/engine change). Guard PASS on all 11 server starts.
`~/.kaplumba/dev/wt-72-d23/out/{abab,ident,identAA,identLOG}/`.

**tok/s (tg4, sampled), per-run medians — ABAB×3:**
| rep | A (no override) | B (5750M+growlog) | B−A |
|-----|-----------------|-------------------|-----|
| 1 | 11.37 | 10.95 | −0.42 |
| 2 | 10.93 | 11.84 | +0.91 |
| 3 | 11.29 | 11.68 | +0.39 |
| **median** | **11.29** (spread 0.44) | **11.68** (spread 0.89) | **+0.39 (+3.5%)** |

Gain < spread, one negative pair → **not a result**.

**Memory (MEASURED, `/usr/bin/footprint` + `vm_stat` + `sysctl vm.swapusage`):**
| metric | A | B |
|--------|---|---|
| steady footprint | 10.70 GB | 11.54 GB (+0.84 GB) |
| peak footprint | 11.45–11.61 GB | 13.15–13.40 GB (+~1.8 GB) |
| wired peak | 14.19 GB | 15.66 GB |
| Cached Files | 3.7–5.0 GB | 2.5–5.0 GB |
| swap delta (session) | — | 1674→1650 MB (−24 MB, zero growth) |

Resting footprint **did move 10.7 → 11.5 GB** (as disclosed), and peak moved further to ~13.4 GB (not disclosed in the
original waiver). No pressure/KILLED events; compressor peak 4.84 GB.

**Grow-log evidence (B):** 3–4 `resident grow kept … capacity=6029312000` then `resident shrink kept … dropped=397
capacity=5190451200` per run; 3–17 `admission refused (host memory reserve protected)` retries. The grown cache is
shrunk back every turn — the lend does not persist through decode.

**Exactness:** fixed single prompt greedy md5 `03c7bde08c2da4bfbcd599e54ab254c4` identical in A, B and both controls
(A-vs-A deterministic). Multi-turn divergence was reproduced by the grow-log-only control, so it is not attributable to
the budget override. No quality-regression claim; fixed-prompt identity holds.

**Verdict: KILL** — gain inside spread with a negative pair; mechanism thrashes (grow→shrink each turn); peak footprint
+1.8 GB beyond the approved waiver. **NOT wired into splash-chat; needs a new user decision for default-on.**
