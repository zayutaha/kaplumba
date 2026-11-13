# splash-drafter-ft4 — drafter fine-tune attempt #4
## Goal
Raise held-out sampled acceptance tau(R=4) by ≥+5% (stretch +10–15%) with output unchanged, using the corrected recipe in spec/splash-drafter-whatswrong/implementation_notes.md (commit da86ad5d).
## Requirements
R1 Baseline first: step-0 (original drafter, backup ~/.kaplumba/models/incoai/Qwen3.8-Flash-Next-DFlash2.orig) tau(R=4) offline on held-out (≥100 requests) AND online engine ABAB×3 on 60 held-out prompts (sampled nothink, splash-chat engine config). Record ONE baseline with standard error; gate = +5% keep, ≥+10% go-live candidate.
R2 Data: collect ~100k more decode tokens from long, multi-turn conversations (≥50 conversations of 3–6 turns, contexts >2k tokens), same dump format as spec/splash-drafter-data-200k (collect scripts in ~/.kaplumba/scratch/draft-ft/data200k/). Mark conversation/turn ids. Hold out ≥100 requests total (incl. some multi-turn) never trained on.
R3 Objective: acceptance surrogate on positions 1–3: loss = −Σ_k w_k Σ_{x∈top16} min(p_k,q_k), w chained by detached alpha; q processed exactly as the engine samples (T=0.7, top-k 20, top-p 0.8); +0.1·KL; no raw-logit CE. Zero-training check first: acceptance positions 1–3 with vs without penalty on q.
R4 Train LoRA r=32, lr 3e-5 cosine, eval held-out tau every 250 steps, stop at ~2k steps or early-stop; keep step-0/best/last.
R5 Kill: <+3% tau after 2k steps; offline ≥+10% but online <+5% → kill + fix evaluator; held-out loss rises while train falls.
R6 If keep: online ABAB×3 tg/s original vs new in splash-chat config; greedy identity on one prompt. Do NOT switch splash-chat's drafter without user approval.
## Restrictions
One model process at a time (engine lock; collection, engine eval and training never overlap with an engine run). Kill only own PIDs. Disk: abort if free <10 GB.
## Acceptance
evidence/result.md: baseline±SE, per-step held-out tau, final offline+online tau and tg/s, verdict, checkpoint paths.

## Open questions
- Q1 Turn range: the unused pool (spec/splash-drafter-whatswrong, prompts/train.jsonl) has conversations with only 3-4 user turns (no 5-6). Used 3-4; 5-6 needs the raw UltraChat parquet (pyarrow missing from splash-runtime venv). [Waived for this attempt unless the user objects.]
- Q2 Request = one user turn (one engine request in the dump). Held-out: 35 conversations = 111 requests (>=100).
- Q3 Does the dump hold pre-penalty target logits? Decided by the T3 zero-training check; if not, the penalty gap is reported, not fixed.
- Q4 Interview (AGENTS.md section 2) was not run interactively; this attempt runs under the user's explicit instruction to complete the spec and run the pipeline.
