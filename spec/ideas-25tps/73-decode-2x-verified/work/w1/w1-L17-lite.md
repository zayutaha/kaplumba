# w1-L17-lite — L17 (SSD idle-gap anatomy), stance: literature

Read: WORKER-RULES, LENSES, FACTS, spec.md, README, SIXTY_SHORTLIST, 72/tasks, F8a/b/c/d/e reports,
`splash-ssd-fill-gaps/implementation_notes.md`, `splash-overlap-expert-wait/implementation_notes.md`,
`splash-overlap-audit/report.md`, `26-haiku-idea-sweep/out/h4-literature.md`, and the sibling
`w1-L17-phys.md`. No model run, no build, no edits outside this file.

## 1. The gap being filled (anatomy, from on-disk traces — complements w1-L17-phys)

There are two distinct idle windows, and literature "keep the SSD busy" advice only applies to one:

- **Inside a demand wait: no fillable gap.** Device idle 0.3% of wait, 4.26 GB/s ≈ the ~4.8 GB/s
  device ceiling; 32% of in-flight bytes are speculative; depth ≥4 for 94% of waits
  (`splash-ssd-fill-gaps/implementation_notes.md:21,47`; w0-F8e-a.md:23). Adding readers here was
  measured −4.6% (AHEAD_READERS=8, `ssd-fill-gaps:36`). This is a **bandwidth** limit, not idle time.
- **Between layers, during GPU compute: the real idle window.** Device depth 0 for ~22% of the decode
  window (~24 ms of a 109.6 ms cycle at that 15 GB-class config), ~0.5 ms of each 1.57 ms inter-wait gap
  per layer (`ssd-fill-gaps:23,48`). At 10.7 GB the calibrated equivalent is G = 32.73 ms/cycle of fixed
  GPU+host work that does **not** overlap reads (FACTS.md:131-133). Crucially, "no read is wanted":
  the next layer's predicted reads are *already issued and finished*, so more prefetch only adds waste
  (`ssd-fill-gaps:48`; PREFETCH_LIMIT 14 → +2% inside spread, AHEAD_READERS 8 → −4.6%, `ssd-fill-gaps:36`).
- **Root cause is causal dependency, not a scheduling defect.** Router(l+1) needs MoE(l), which needs
  l's SSD reads. 73% of demand loads are not predicted at all; 27% predicted but late
  (`splash-overlap-audit/report.md:36-39`). The queue drains *between* layers during GPU compute, not
  inside waits (`ssd-fill-gaps:25`). HDMI-style event waits and command-buffer structure (L22) are the
  host-side symptom, not the cause.

## 2. Literature → here status (stance deliverable)

Named methods from the 2023–2026 offloaded-MoE / speculative-decoding literature, all checked against
on-disk evidence. "Exact" = greedy-token-identical and distribution-identical if adopted as specified.

| Paper / engine (method) | Exact? | Status here (why it cannot fill the L17 gap) |
|---|---|---|
| **Fiddler** (ASPLOS'23) — CPU/GPU orchestration, compute arriving experts on CPU while GPU runs | yes if fixed-order combine | Shipped overlap already extracts ~0% (11.330 vs 11.331, w0-F8e-a.md:38); per-arrival gating ≤3.2 ms / 2.7%, shared slices ≤2 ms / 1.6% (`splash-overlap-expert-wait:54-56`). GPU-side headroom 2.7–4.2% < 5% gate. Fills GPU time, not SSD idle, and the gap is dependency-bound. |
| **MoE-Lightning** / **Klotski** (2024) — layer-wise / multi-batch expert pipeline | yes | Multi-batch is forbidden (single-user, spec.md:29). Layer pipeline = deeper lookahead, measured slower (+25 ms/cycle GPU before REUSE_DOWN, `overlap-audit:49`; depth-2 12.25 vs 13.37 tok/s, w0-F8b-a.md:14). Dead: "deeper lookahead chain" (FACTS.md:115; w0-F8a-c.md:53). |
| **Pre-gated MoE** (2024) — cheap pre-gate predicts expert IDs before the real router | prediction is approximate → not exact unless only used to prefetch | Same as shipped 1-layer lookahead via resident partial output (FACTS.md:80). Deeper chain and token-table/shadow-routing prediction all KILLED (FACTS.md:114; 05/09/11/46, w0-F8a-c.md:9-18). |
| **PowerInfer-2** (OSDI'24) / **LLM-in-a-flash** (Apple'23) — compute-on-arrival; windowing + row/column bundling | bundling exact; windowing over routed MoE changes routing → not exact | Bundling/co-location needs ≥98.4% co-routing but co-occurrence is only 4.8% (w0-F8e-a.md:45). Windowing over verify rows *is* the shipped multi-row union (FACTS.md:79), and wider unions grow bytes 2.09× (SIXTY D15, SIXTY_SHORTLIST.md:128). Co-activation layout (L30) is allowed only with offline proof (spec.md:21) and is already killed on these numbers. |
| **ExpertFlow** / **EdgeMoE** / **MoE-Infinity** (2023-24) — activation-aware prefetch/admission, meta-data prefetch | yes (cache policy) | Prefetch family dead: D30 prefetch hit +5pt, tok/s flat (72/tasks.md:30-33; FACTS.md:26); cold-score predictor −3.2% (w0-F8e-a.md:5). These cut bytes (other lenses), they do not fill the GPU-compute idle window. |
| **SP-MoE** (2510.10302) / **DraftExpert** (2607.24434) / **MoE-SpAc** (2603.09983) — draft-stage expert prefetch with cutoff-layer depth | only as prefetch | Directly assessed in `h4-literature.md:69-92`: "overlaps our lookahead; depth >1 is slower; expected gain ~0. Included so no one re-reads it as new." |
| **FlashMoE** (2601.17063), **MoE-SpeQ** (2511.14102) — ML cache policy / quantized drafter prediction | policy yes; drafter copy violates memory | +51% claim conflicts with our LRU/live results (h4-literature.md:18-20,91-92); quantized drafter = dead drafter family (FACTS.md:122), +residency violates ≤10.7 GB. |

**Literature bottom line:** every named method claiming to keep the SSD/GPU fully busy reduces, in our
stack, to (a) prediction/deeper lookahead, (b) extra readers/prefetch, (c) CPU compute of experts, or
(d) multi-request batching. (a) and (b) are the dead list (FACTS.md:114-120); (c) has ≤4.2% headroom
(w0-F8e-a.md:38-40) and belongs to L28; (d) is forbidden. There is no *new exact* literature gap-filler
for this stack.

## 3. Why the frame model's big `h=1` lever is not realisable here (cross-check with w1-L17-phys)

FACTS.md:138-145 advertises "hide all fixed time (h=1) → 14.7 tok/s; h=1 + 6.69 GB/s + −12.4% bytes
→ 23.1 tok/s". The literature survey explains *why* that upper bound is unreachable exactly: h=1
requires a steady supply of legitimate reads to run under the 33 ms GPU window, but the device is
already saturated whenever reads *are* wanted (0.3% idle inside waits), and the only reads available
during GPU compute are speculative ones whose widening is measured flat or negative (§1). The `h`
extension is explicitly uncalibrated and o was fitted at 0 (FACTS.md:133-134; w1-L17-phys.md:14-15).
The honest literature reading is the same as the physicist's: hard ceiling ≈15 tok/s, realisable
sliver ≈+3–4% from host scheduling — **never 24.4 from L17**.

## 4. Ideas: ZERO new

No idea record survives. Reasons, concrete:

1. The two *realisable* L17 items — (i) measure the 10.7 GB SSD busy/idle split with the shipped
   `SPLASH_EXPERT_SLOT_TRACE` (FACTS.md:148-149) and (ii) move the 5.8 ms host finalize→submit gap into
   the open read window — are already written up with full idea records in the sibling
   `w1-L17-phys.md` (IDEAS 1 and 2). Duplicating them here would create two owners for one idea; I
   explicitly defer to that report rather than re-propose them.
2. The only literature idea with a still-open offline gate — draft-lookahead expert set used for ARC
   admission/eviction (`26-haiku-idea-sweep/out/h4-literature.md:25-47`, rank 1) — targets **demand
   bytes / cache hit**, not the idle gap. It belongs to L01/L16, not L17; it is not new to this spec
   (it is in the W0 literature sweep) and I do not claim it.
3. Every other named gap-filler is on the dead list with a number (§2 table), and the user-forbidden
   levers (bigger arena, bigger Cached Files, second machine/cloud) are exactly the ones that would
   make h=1 real (spec.md:31-33; AGENTS §8). No changed condition invalidates those kills.

## 5. Dead-list check (per WORKER-RULES §7)

Closest dead ideas and why they still hold: "deeper lookahead chain" and "reader count" (FACTS.md:115,
w0-F8a-c.md:53, w0-F8e-a.md:21) — the device is at ceiling inside waits and predicted reads are already
done during GPU compute (`ssd-fill-gaps:21,48`), so neither mechanism has an idle window left to use;
"overlap GPU-side expert-wait" (w0-F8e-a.md:38) — shipped overlap ≈0% extra, headroom <5%; "speculative
read depth / early submit / PREFETCH_LIMIT" (`ssd-fill-gaps:35-36`) — +0.3/+0.5/+2% inside spread;
"depth-2 lookahead" (w0-F8b-a.md:14) −8%. No A/B or trace at the 10.7 GB config reverses these — the
one genuinely unmeasured quantity, SSD busy % at 10.7 GB, is already assigned to w1-L17-phys IDEA 1.

## Confidence

High on the zero-idea verdict: it is the intersection of (a) measured anatomy (`ssd-fill-gaps`,
`overlap-expert-wait` traces), (b) the consolidated dead list with numbers (FACTS.md:114-120,
w0-F8e-a.md:17-47), and (c) a prior literature sweep that already rejected the same papers
(`h4-literature.md:69-92`). The only uncertainty is the unmeasured 10.7 GB busy/idle split, which
cannot add an idea — it can only shrink the lens further.
