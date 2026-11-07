# spec/splash-draft-finetune

## Goal
Raise accepted tokens per verify cycle by fine-tuning the existing DFlash2 draft (incoai/Qwen3.8-Flash-Next-DFlash2, 1.2 GB bf16, 5 layers, hidden 2560, block 8) on the target's own outputs, under the shipping sampled preset. The preset is temp 0.7, top_p 0.8, top_k 20, presence 1.5, nothink, multi-turn. Domains: general chat/Q&A, study/science, and long-form writing (user, 2026-11-07).

**Success bar (user):** keep the new draft only if it gives ≥ +30% sampled tok/s over the current shipping baseline, measured with interleaved A/B and medians. Output must stay distribution-exact.

## Non-goals / restrictions
- The target model, its weights and its kernels do not change. Verification stays exact rejection sampling, so output quality is unchanged by construction.
- Draft size and architecture stay identical: same tensor names, shapes and dtypes, as a drop-in safetensors. Runtime memory must not rise.
- No training from scratch.
- No Python in product/engine code. Training and collection tooling lives under ~/.kaplumba/scratch/draft-ft/ (not the repo). The engine side gets only an env-gated dump hook.
- The training dataset is ≤ 20 GB on disk and is deleted after training. Disk had 37 GB free on 2026-11-07.
- One heavy job at a time machine-wide (build, model run or training). Model runs go through the disk lock (samp_run.sh / mt_run.sh).
- No memory gates or checks (user directive). Rely on the lock.
- The Mac may be busy for hours to days, run in chunks (user: "run it anytime").

## Requirements
- **R1** — An engine dump hook, `SPLASH_DRAFT_DUMP=<dir>` (default off). For every target verify row that commits, it writes the 5 captured target-layer features (layers 5/15/25/35/45, exactly as fed to the draft) and the committed token ids. Optionally it also writes the target top-k (k=32) probabilities after the shipping sampler transforms. The format is compact (bf16, chunked files) and bit-faithful to what the draft consumes at runtime. Default-off runs must be hash-identical.
- **R2** — A prompt set of about 3,000 prompts across the 3 domains, plus a disjoint held-out set of 200 prompts. Sources must have licences that allow local use. Multi-turn conversations are included.
- **R3** — A collection run: the target generates answers with the shipping preset and R1 on, until the ≤20 GB budget is used. Collection must be resumable.
- **R4** — Training: fine-tune the draft (full or LoRA, decided in the plan) to maximise expected acceptance under the sampled verifier. The loss is block-position cross-entropy on target-committed tokens, plus KL to the target top-k distributions where they are available. Use MLX or PyTorch-MPS. Checkpoint periodically and keep the run resumable.
- **R5** — Offline evaluation on held-out data: expected accepted tokens per cycle, estimated from Σ min(p, q) chained over positions, for the baseline and fine-tuned drafts.
- **R6** — Export the fine-tuned draft as a drop-in safetensors that the engine loads unchanged.
- **R7** — Online evaluation:
  - greedy fixed-seed: identity of target output is not required (a different draft gives different cycles), but greedy output must equal plain non-speculative greedy target output;
  - sampled: interleaved A/B of 3+3 runs and multi-turn runs, measuring tok/s, tok/cycle and peak memory.
- **R8** — Ship only if R7 shows ≥ +30% median tok/s with no memory increase. The old draft is kept as a backup.

## Acceptance criteria
- The R1 dump-off hash matches the current binary.
- The R5 offline acceptance gain is reported.
- R7 interleaved medians show ≥ +30% tok/s, and peak footprint (/usr/bin/time -l) is ≤ baseline.
- Greedy output with the new draft equals target-only greedy output.

## Open questions
- **Q1** — Where the training code comes from. z-lab/dflash publishes DFlash training code (GitHub). Check its licence and whether it supports DFlash2's selector and conv; otherwise reimplement the forward pass from the safetensors + config.
- **Q2** — Full fine-tune or LoRA. Full FT with AdamW is about 10 GB of training state, which fits only when the model is not loaded. This will be decided after a memory/time microbench.
- **Q3** — Whether the selector (selector_rank 256, top_k 16) is trained jointly.
- **Q4** — The prompt sources, and their licences.
