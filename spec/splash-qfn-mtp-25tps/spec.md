# Splash QFN native MTP

## Goal
Run the normal Qwen3.8 Flash Next IQ3_S GGUF from Downloads with the downloaded Q8_0 MTP GGUF in Splash, reaching consistent decode throughput of at least 25 tokens/s.

## Restrictions
Preserve target output quality through exact speculative verification; preserve the existing DFlash path; respect the 18 GiB process memory limit and one-model GPU rule. Do not change the target checkpoint.

## Requirements
1. Load and validate the standalone Q8 MTP block against the target geometry and tokenizer.
2. Generate MTP proposals with correct state, rollback, and target verification in Splash.
3. Measure correctness, memory, acceptance and decode throughput on repeated representative prompts; optimize until repeated results sustain at least 25 tokens/s.

## Acceptance
Target-only and MTP greedy outputs match; sampled verification remains distribution-exact; boundary, rejection and state restore cases pass; repeated independent runs reach at least 25 tokens/s and meet the memory limit.

## Open questions
Which prompt suite and sampling settings best represent the user's workload? Until specified, report prompts and settings alongside measurements and use multiple representative prompts.
