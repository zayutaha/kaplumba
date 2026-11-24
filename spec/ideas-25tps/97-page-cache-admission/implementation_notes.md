# implementation notes
- Sim numbers: real2t.py over sc1/sc2 own traces (no fit). Caveat: OS page cache size is not fixed per layer in reality; real A/B decides.
- 2026-11-24 worker done, committed agent/97-admit 09a1110. LIVE A/B (MEASURED, tg4 quick, 3 reps ABC interleaved,
  same build-97, 4540M): OFF 12.82/13.42/13.36 (med 13.36); K=12 9.37/9.21/9.23 (−31%); K=6 10.54/10.52/10.53 (−21%).
  Footprint identical. [admit] cached share: K12 0.000, K6 0.106.
- VERDICT: KILLED. The real page cache is far bigger and more useful than the sim's 2–4 GB per-layer tier: it holds
  most experts (matches the earlier census), so every uncached read removes real future hits. The sim's "today =
  duplicates only" model was wrong for this box; any page-cache-shrinking policy loses. Lesson: the OS page cache
  is the dominant L2 here; only policies that ADD useful page-cache content (without SSD reads) could help.
