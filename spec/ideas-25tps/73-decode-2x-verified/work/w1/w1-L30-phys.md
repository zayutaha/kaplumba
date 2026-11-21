# L30 — Co-activation disk layout, physicist stance

## BOUND FIRST (what this lens can possibly give)

Base frame, from FACTS §Frame / §Baseline:
`wall_cycle = G + B(1−f)/R`, G = 32.73 ms, B = 971 MB/cycle, f = 0.301, R = 4.84 GB/s
→ 172.9 ms/cycle predicted vs 168.2 measured (FACTS:15,131-132); τ = 2.055 → 12.22 tok/s.
24.4 tok/s needs 41.0 ms/token = 84.3 ms/cycle (FACTS:32).

A disk-layout change touches at most three variables in that equation:

| lever | can layout move it? | hard ceiling |
|---|---|---|
| B (bytes/cycle) | **no** — same experts must be fetched; | B ≥ 971 MB/cycle |
| R (critical-path SSD rate) | only by making reads sequential/larger | 6.69 GB/s physical (FACTS:86) |
| G (fixed GPU+host) | only the per-read host slice of it, by fewer syscalls | ≤16.54 ms/cycle @15 GB (FACTS:45-47) |

Two hard physical facts kill the leverage:

1. **Random 2 MB reads already saturate the device.** 72 T05 `rand2m`: 6.47 (8 thr), 6.70 (16 thr), ceiling 6.69 GB/s (FACTS:86). BASE source reads already run at 692.02 GB / 112.7 s = 6.14 GB/s (FACTS:13,16) = 92% of ceiling. Co-locating into larger/sequential reads buys at most 6.69/6.14 = **+9%** on raw rate, and the model's low effective R=4.84 is *not* a seek limit — it reflects that only 4.04 GB/s of device traffic is critical-path demand bytes while the device is busy with prefetch (383.50 GB) and 80.78 GB unused prefetch (FACTS:13,17). Layout cannot fix that waste (that is lens C/L17).
2. **"One read fetches several" reads resident experts.** Hit = 52.0% (FACTS:14). A contiguous run covering k co-used experts contains ≈0.52k experts already in the arena. Reading the whole run therefore multiplies bytes by ≈1/0.48 = **2.08×**, directly opposing the ≤185 MB/token requirement (FACTS:33).

The absolute physics ceiling for the entire lens family is the frame's most generous combination, R=6.69 **and** h=1 (all fixed work hidden under SSD reads) = **20.3 tok/s** (FACTS:139). Layout alone cannot deliver h=1 (that is overlap, lens C) and cannot exceed R=6.69. **So L30 < 20.3 tok/s by construction, and realistically ≤13 tok/s. It cannot contribute to 24.4.**

## OFFLINE SIM on routes.jsonl (MEASURED / DERIVED)

Data: `spec/ideas-25tps/69-ten-gb-no-loss/evidence/t3/oracle/routes.jsonl` (81,850,844 B; 28,416 route blocks = 592 cycles × 48 layers; streamed, not loaded whole). `verify_rows[0]` is the active-row count; `selected` is 8×11 (10 routed experts + sentinel 512 per row). Caveat: this capture averages 2.965 active rows/cycle vs BASE ≈2.3 (FACTS:15), so absolute route counts are ~18% high; ratios are valid.

- Co-used (layer,expert) pairs per cycle: **990** (mean union/layer 20.63 × 48) — consistent with BASE B = 971 MB/cycle at 2.405 MB/read (FACTS:15,70).
- Consecutive-cycle overlap of a layer's co-used set: Jaccard 0.265, |∩|/|set| 0.418; 384 distinct experts/layer over 592 cycles. Co-used pairs recur (mean 4.93 observations, 92.4% of observations from pairs seen ≥2×) — persistent structure exists, so a static order is not pointless.
- Contiguous runs needed to cover a layer's co-used set: random order **19.66**, frequency order **16.55**, greedy co-activation chain **11.03** (MEASURED). Best static layout ≈1.8× fewer runs.
- Under a 48% miss assumption (FACTS:14), runs covering *only the missed* experts: **475 → 369 per cycle (−22.3%)** (DERIVED, 5 trials/cycle). This is the maximum iovec/syscall reduction a static co-activation order can buy.

Two regimes follow, and both fail:

- **Whole-run read (literal "one read fetches several"):** bytes = 990 × 2.405 MB = **2381 MB/cycle = 2.45× BASE** → wall = 32.73 + 2381×0.699/4.84 = **376.6 ms/cycle → 5.46 tok/s** (DERIVED). KILL.
- **Batched scatter / preadv of only missed experts:** bytes stay 971 MB/cycle, R unchanged (§1 above). Only saving is host overhead on ~106 fewer iovecs. Per-read overhead at 10.7 GB is **NOT FOUND**. Absolute (absurd) upper bound: if 100% of the @15 GB non-GPU host ledger 10.78+2.28+3.48 = 16.54 ms/cycle (FACTS:45-47) scaled with read count, 0.223×16.54 = 3.64 ms/cycle → wall 164.6 → **12.49 tok/s (+0.27)**. Realistic 10 µs/read × 106 = 1.1 ms → **12.36 (+0.14)**, inside BASE spread ±0.2–1.0 (FACTS:12).

---

### IDEA Batched co-activation iovecs (the only realisable fragment — below keep bar)
- lens / stance: E/L30 co-activation layout · physicist (bound + realisable part).
- mechanism: rebuild the existing packed expert file with each layer's experts ordered by a greedy co-activation chain (offline from routes.jsonl), then coalesce a layer's missed-expert reads into one `preadv` with sorted iovecs instead of one `pread` per expert. Only missed experts' byte ranges are in the iovecs — never the resident ones, so bytes read are unchanged. Requires replacing the packed file (no second mmap'd file: file-backed arena / mlock and Cached Files growth are banned, FACTS:118, spec.md:31-32). This is a host-side read-batching change, not a rate/layout bet.
- exact because: the weights returned per expert are byte-identical (only file order changes); staging still writes only selected experts into their arena slots in the same order, so routing, reduction order and sampled distribution are unchanged. Reading extra bytes would not change tokens either — it only breaks the speed/memory budget.
- memory delta: 0 MB steady (same 4.969 GB arena, 0.220 GB staging; FACTS:52-53). On-disk bytes identical; no new resident mapping.
- gain arithmetic: static order cuts missed-expert runs 475→369/cycle (−22.3%, MEASURED/DERIVED from routes + 48% miss). Bytes 971 MB/cycle and R=4.84 unchanged (random 2 MB ≈ 6.5 GB/s ceiling, FACTS:86). Saving = host overhead on 106 fewer iovecs: absolute upper bound 0.223×16.54 = 3.64 ms/cycle → 168.2→164.6 ms → 12.19→**12.49 tok/s (+0.27, DERIVED with GUESS host inputs)**; realistic ~**+0.14**, inside noise. Lens ceiling even with R=6.69 and h=1 is 20.3 tok/s (FACTS:139), so 24.4 is unreachable by this lens.
- dead-list check: closest is spec 08 `hot-core-layout` — "contiguous hot parts, fewer small reads, ~+15%, disk microbench gate ≥20% read-time gain" (`spec/ideas-25tps/08-hot-core-layout/spec.md:12`, `tasks.md:1-4`). It was **never tested** (tasks all unchecked, `implementation_notes.md` is a one-line stub). Changed condition: routes.jsonl at 10.7 GB now exists and I ran the sim it asked for — runs fall 19.66→11.03, but the ≥20% read-time gate cannot be met because random 2 MB is already at the 6.69 GB/s ceiling and bytes cannot fall; literal whole-run reads are +145% bytes → 5.46 tok/s. New kill with numbers. Also `67-decode-2x/spec.md:11,16` explicitly bans disk-layout/read-size bets for 2x; `67-decode-2x/discussion/04-answer.md:7` measures that "co-activation added little beyond decayed frequency, which production already uses"; `02-log.txt:188` measures adjacent-position routes share <1 expert.
- cheapest offline test: replay routes.jsonl with a 2362-slot LRFU arena sim to get the true miss set (the `inverse` field is a staged slot for *all* active routes, not a hit/miss flag — 100% non-null for active rows), then for candidate static orders count (a) runs covering misses and (b) bytes if whole runs were read. Predict (a) ≈369, (b) ≈2381 MB/cycle. **The physics bound already kills both regimes; this test is not worth a stage.**
- confidence: **high** that L30 cannot reach 24.4; **low** that any gain survives measurement. Do not fund a stage. Only revisit if a measured per-read host cost at 10.7 GB is found above ~30 µs/read (NOT FOUND today).
