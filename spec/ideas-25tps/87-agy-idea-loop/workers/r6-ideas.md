Read WORKER-RULES.md first. Spec folder /Users/zayaantaha/coding/kaplumba/spec/ideas-25tps/87-agy-idea-loop/ — read
implementation_notes.md fully (rounds 1–5 verdicts). Rules: no new or external hardware ever, exact output
(greedy bitwise / sampled distribution-exact), phys_footprint must not rise (shippable now: steady 10.42 GB,
peak 11.42 GB), no drafter retraining, no Python in engine code.

Round 6 — ideas only (no edits, no runs, no builds). Write out/r6/ideas.md.
Round 5 concluded no single idea reaches 18. Round 6 is a STACKING round: 18 = today's 12.8 x 1.41, so it can only
come from several independent exact gains multiplied. List every exact lever whose own gain is >= +3% and that is
outside the closed families (same CLOSED list as r5-ideas.md, plus: confidence-adaptive draft temperature —
offline alpha flat, <= +0.4%; prompt lookup — spec 02/23; MATCH_PENALTIES=2 — spec 84 T17 slower).

New measured facts for this round (coordinator, 2026-11-24):
- Memory→bytes slope (two-tier LRFU sim on the spec 73 trace): +0.5 GB arena −4.3%, +1 GB −7.9%, +3 GB −21% MB/cycle.
- Resident non-expert weights ≈ 4.42 GB (token_embd and PLE already stream). Of it: BF16 tensors 1.53 GB
  (hc_attn/ffn_up/down 1.26 GB, ffn_gate_inp 0.126, ple_key 0.052, indexer 0.039, ...) with exponent entropy
  2.6–3.1 bits (lossless ideal ≈ 67% size; 16 exponent codes cover 99.95–99.98%); Q8_0 tensors 0.89 GB (ssm_out 0.60,
  attn_output 0.20, ffn_down_shexp 0.08); Q4_K/Q5_K/Q6_K rest incl. lm_head 0.52 GB (Q6_K), attn_qkv 0.71 (Q5_K).
- SSD idle per cycle (spec 73 P0, older config): 10.6 ms at the cycle seam (draft/sample/accept), <= 0.9 ms per
  block elsewhere (~14.6 ms). A fresh trace at the shippable config is running now.
- SSD real ceiling 4.5–4.8 GB/s; live 4.25 while busy.

For each lever: own gain with arithmetic on tok/s = τ·1000/(MB_phys/4.25 + idle_ms) (τ 2.6, MB 684, idle 25–40),
why it is outside every closed family, exactness argument, how it composes with the others (independent or
overlapping), cheapest decisive test, files. Then give the best stack and its product. Be blunt if the best
stack is < 18. Stop when out/r6/ideas.md is written; 5-line summary.
