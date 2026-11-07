# gpu3 flags: SPLASH_MOE_COLUMN_TILE (COL) and SPLASH_APPLE9_REGISTER (REG)

Binary: `~/.kaplumba/bin/cand-gpu3/splash-engine` (4342984 B, built 6 Nov 21:32).
Harness: `~/.kaplumba/scratch/bogus0/` (samp_run.sh, mt_run.sh). Raw outputs are in that directory: `smoke_*`, `mt_greedy_*`, `speed_r*_*`, `gputime_*`.
Shipping config for smoke and speed: `SPLASH_DRAFT_MATCH_SAMPLER=1 SPLASH_VERIFY_SEQUENTIAL_SAMPLED=1 SPLASH_KEEP_LANE=1 SPLASH_IDLE_REPLAY=1 SPLASH_EXPERT_READ_AHEAD=bounded:4`.

## Verdicts

| Check | COL | REG | BOTH |
|---|---|---|---|
| Smoke (256 tok, sampled) | PASS | PASS | PASS |
| Greedy multi-turn identity vs BASE | **FAIL** | PASS (1 late flip) | **FAIL** |
| Logit drift (kl_drift.py) | **NOT RUN** (see below) | NOT RUN | not run |
| Speed median (tok/s) | 14.94 | 14.67 | 14.80 |

BASE is deterministic: two greedy BASE runs (`mt_greedy_base`, `mt_greedy_base2`) matched on all 6 turns. Any divergence from BASE is therefore caused by the flag, not by run-to-run noise.

## Step 2: greedy multi-turn identity (first differing character per turn, vs BASE)

| Turn | COL | REG | BOTH |
|---|---|---|---|
| 1 | char 774 | same | char 1002 |
| 2 | char 24 | same | char 68 |
| 3 | char 22 | same | **char 6** |
| 4 | char 216 | same | char 212 |
| 5 | char 481 | same | char 213 |
| 6 | char 21 | char 431 | char 13 |

Character offsets are used because no tokenizer is available to convert them to token positions. COL changes wording in every turn, starting early in turn 2. BOTH diverges early in every turn. REG matches turns 1 to 5 exactly and has one late flip in turn 6 at char 431, which the rule allows.

## Step 3: logit drift (kl_drift.py): NOT RUN

`kl_drift.py` starts the model server itself and does not go through `mt_run.sh` or `samp_run.sh`, so it takes no disk lock. The rules forbid model launches outside those wrappers, so I did not run it. It also has no max-logit-diff or KL output of its own, only texts and `topk.jsonl`, and its default `_BIN` is cand10, so `_BIN` must be passed explicitly. This step needs a decision to route it through a wrapper before it can run.

## Step 4: speed (sampled, shipping config, 1024 tokens, 3 interleaved rounds)

| Arm | r1 | r2 | r3 | median | min | max |
|---|---|---|---|---|---|---|
| BASE | 14.32 | 14.64 | 14.26 | 14.32 | 14.26 | 14.64 |
| COL | 15.14 | 14.81 | 14.94 | 14.94 | 14.81 | 15.14 |
| REG | 14.68 | 14.39 | 14.67 | 14.67 | 14.39 | 14.68 |
| BOTH | 14.82 | 14.69 | 14.80 | 14.80 | 14.69 | 14.82 |

The COL and BOTH ranges sit above BASE's range with no overlap. REG overlaps BASE and is within noise. Swap change in every run was 0 to -16 MB, and no peak-footprint measurement was taken.

## Step 5: GPU op timing (BASE vs BOTH, same shipping config)

Files: `~/.kaplumba/scratch/research/gpu3-base.txt` (544 verify cycles, 106.55 ms/cycle attributed) and `gpu3-both.txt` (588 cycles, 93.46 ms/cycle attributed). Compare ms per cycle, not totals, because the cycle counts differ.

Top 8 by total, ms/cycle (GB/s):

| # | BASE op | ms/cycle (GB/s) | BOTH op | ms/cycle (GB/s) |
|---|---|---|---|---|
| 1 | moe_expert_gguf_m8_gate_up_mixed | 20.10 (4.89) | moe_expert_gguf_m8_gate_up_mixed | 14.43 (4.47) |
| 2 | moe_expert_gguf_m8_a | 12.12 (4.82) | moe_expert_gguf_m8_a | 8.91 (4.41) |
| 3 | moe_expert_gguf_m8_gate_up | 10.13 (2.44) | moe_expert_gguf_m8_gate_up | 7.31 (2.24) |
| 4 | moe_expert_load | 7.50 (n/a) | gguf_decode_q6k_m8_a | 7.26 (3.13) |
| 5 | gguf_decode_q6k_m8_a | 7.44 (3.39) | gguf_decode_sg_fused_l1 | 7.09 (5.07) |
| 6 | gguf_decode_sg_fused_l1 | 7.11 (5.07) | moe_expert_load | 6.99 (n/a) |
| 7 | gguf_decode_q80_m8_a | 5.62 (1.71) | gguf_decode_q80_m8_a | 5.39 (1.59) |
| 8 | gguf_decode_sg_q80_l1_a | 4.54 (2.47) | gguf_decode_sg_q80_l1_a | 4.47 (2.47) |

MoE ops summed (gate_up_mixed, m8_a, gate_up, load): BASE 49.85 ms/cycle, BOTH 37.64 ms/cycle. The three MoE GEMM rows lose GB/s under BOTH (about 4.9 to 4.5, 4.8 to 4.4, 2.4 to 2.2). The MoE time drops anyway, so the gain is not from higher bandwidth.

## Commands

    cd ~/.kaplumba/scratch/bogus0
    ./samp_run.sh <tag> '<json pairs>' <ntok>      # smoke, speed, GPU timing
    ./mt_run.sh mt_greedy_<arm> '"_SAMPLING":"greedy","_BIN":"<bin>",<flags>'
    # compare: python over mt_greedy_*/transcript.json, assistant turns only

## Contamination and reruns

- Smoke REG and BOTH first attempts (`smoke_reg.CONTAMINATED1`, `smoke_both.CONTAMINATED1`): a `make` process (PID 4355) was running during the REG run's post-check and at BOTH's pre-check. Both were discarded and rerun clean.
- The first REG rerun failed with `Address already in use` (no process listening on the port when checked afterward). It was rerun clean.
- Every other run passed the pre- and post-run `make`/`clang` checks.
