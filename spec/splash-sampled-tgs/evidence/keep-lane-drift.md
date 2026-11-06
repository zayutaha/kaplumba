# keep-lane drift + 6-turn fallback (cand10 80dd8eb, wt-packed)

Earlier text-only version (superseded): ON/OFF split at token ~9 with no logits; logprobs are rejected (400, frontend.py:1004), so top-k came from SPLASH_DUMP_TOPK.

**Part A: drift** (kl_drift.py, greedy, 2 turns, max_tokens 40; dumps: scratch/bogus0/kl_drift_lane{1,0}/topk.jsonl)
- Turn 1 control: 41/41 positions, same tokens, max |dlogit| 0.0 (exact).
- Turn 2: positions 93-103 match tokens. |dlogit| median 0.162, max 0.275 (pos 93 = first token of turn 2 already 0.27 apart).
- First divergence at pos 104: lane ON 7483, lane OFF 1532. OFF top1-top2 margin 0.0059 (a near-tie).
- Max |dlogit| over all turn-2 positions is 5.4, but only up to the split is meaningful (contexts differ after it).
- Verdict: the split is a near-tie, but the logits differ by ~0.16 before it, about 100x rounding. Per the 0.1 rule this is a state-level difference, not rounding. Caveat: one run pair, so kept-lane suffix prefill vs full prefill numerics are not separated yet.

**Part B: 6-turn fallback** (kl3_samp_on, KEEP_LANE=1, IDLE_REPLAY=1)
- SUMMARY tg/s [14.4, 14.2, 13.2, 12.5, 13.4, 13.5] | token-weighted 13.62 | TTFT ms [2500, 2800, 2200, 2400, 2600, 2800]
- Turn cached/TTFT: T1 0/2500, T2 420/2800, T3 851/2200, T4 900/2400, T5 1246/2600, T6 1674/2800.
- server.log: 5 "Kept lane: resuming" lines (requests 2-6). 0 "released" lines.
- Last status: cache.kept_lane_resumes 5, kept_lanes 6, kept_lane_released mismatch/pressure/other all 0.
- Peak: memory_actual.peak_bytes 15,517,007,872 (device peak allocated, not phys_footprint). Under 15.52e9 by about 3 MB.
- Pass: all follow-up turns resumed, TTFT under 3 s. Memory passes with almost no margin.

**Noise controls** (keep-lane OFF, greedy, SPLASH_DUMP_TOPK; scratch/bogus0/c1_*, c2_*)
- C1 decode verify rows: single Kyoto turn, max_tokens 60. fixed8 is invalid (parser accepts auto|all|fixed1|fixed2|fixed3), so fixed2 vs fixed3 was used. Passed via env SPLASH_VERIFY_ROWS, which the server does not forward as a flag; the binary's env parse was confirmed with an invalid value. 60 positions, same tokens, median and max |dlogit| 0.0000.
- C2 prefill arena rows: 2-turn probe, SPLASH_PREFILL_ARENA_ROWS 128 vs 64. Turn 2 (positions 93-133) and turn 1: same tokens, median and max |dlogit| 0.0000. Chunking change is not visible in server.log (logs differ only in timings), so it is assumed, not measured.
- Verdict: both controls are at 0.0, below the 0.01 line. The keep-lane 0.16 is not explained by batching or chunking noise, which points to a real keep-lane state error. Caveat: C1/C2 compare identical-token paths; if the control knobs do not alter numerics here, they bound nothing.

**Commit 2d7140f (cand10 restage, GDN aux fix): keep-lane arms, turn 2, vs OFF** (scratch/bogus0/armA, armB, armOFF)
- A (KEEP_LANE=1): pre-split n=35 (pos 93-127), median |dlogit| 0.111, max 0.354. First token split at pos 128 (A 93058, OFF 39, OFF margin 0.025).
- B (KEEP_LANE=1, AUX_COPY=0): pre-split n=11 (pos 93-103), median 0.162, max 0.275. First split at pos 104 (A 7483, OFF 1532, OFF margin 0.0059). Reproduces the earlier 0.16.
- OFF turn-1 control vs A: 41 positions, all 0.0000 (no drift in turn 1).
- Verdict: the restage moved A's first split from pos 104 to 128, but A's |dlogit| is still ~0.11 median. Not about 0, so the 6-turn kl4_samp_on run was not started.

**STATEPROBE, cand10 06ffc79, keep-lane ON, 2 turns + 90 s idle** (scratch/bogus0/stateprobe/server.log; one comparison at position 62: kept snapshot (request 2) vs hidden cold prefill (request 17293822569102704641))
- conv: max rel_l2 0.0342 at layer 23; next layer 9 (0.0305), 11 (0.0252). Layer 0 already 0.00066.
- recurrent: max 0.0239 at layer 23; next layer 11 (0.0208), 20 (0.0207).
- aux_section (aux_bytes 193536 / section_bytes 12096 = 16 sections; section 0 = PLE history, 1-15 = QSA keys per layer): max 0.0124 at section 15 (QSA layer 14); next section 9 (0.0038), 7 (0.0026).
- kv_data_part: max 0.135 at index 48000; next 56000 (0.105), 58000 (0.103). Label "layer=" in the probe is an element offset here.
- kv_scale_part: max 0.0041 at index 17000; next 53000 (0.0034).
- No component reaches the ~1e-6 match bar. Caveat: the kept state was built by decode and the cold state by prefill, so this compares two numeric paths, not two identical ones. The rel_l2 floor from that is not measured.
