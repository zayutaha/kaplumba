# Plan — splash-memory-trim-r9

Engine: repo ~/.kaplumba/dev/splash-exact. New worktree ~/.kaplumba/dev/wt-memtrim9, branch agent/memtrim9 from
agent/draft-dump HEAD (6c90fc3, which includes edb0407: memtrim −204 MB + token_embd streaming default on).
Separate build dir. Bench: spec/splash-sampled-tgs/bench/samp_run.sh, pointed at this worktree's binary.

## Touchpoints
- R1: model/GgufImage.cpp planImages/Builder (image_.copy/quantized/floatTensor/floatRows/quantizedOrQ8_0), loadedBytes()
  (GgufImage.cpp:694), model/DFlashDraft.cpp draftImageBytes, plus the backend allocation categories behind memory_audit.
  Add `SPLASH_MEMORY_BREAKDOWN=1`: one log line per image section, plus a JSON block in status.
- R2: model/DraftCheckpoint.cpp `stored` codebooks → a projection-like af8g64/af4g64 plane repack; the selector kernel
  (DFlashDraft.cpp:152 selector_.add; the DraftSelector kernel reading BF16 codebook rows) learns the quantized
  read. New env SPLASH_DRAFT_CODEBOOK_FORMAT=bf16|af8g64|af4g64 (default bf16 until gated).
  Offline gate FIRST: ~/.kaplumba/scratch/draft-ft/trainer eval (baseline 2.1232 tok/cycle, eval split) with codebooks
  fake-quantized to af8/af4 using the engine's rounding (draft_format_test reference). Engine work only after the gate passes.
- R3: model/ModelFactory.cpp:120-125, StreamedEmbedding.cpp. Verify with R1 output.
- R4: state staging (memory_plan.budget.state_staging_bytes; the kv_spill/state writer) — chunk the write through a
  smaller staging buffer.
- R5: driven by R1 output.
- R6: shared prefill arena sizing (memory_plan shared_prefill_bytes); run 2–3 sizes and record peak plus pp/s.

## Sequencing
T0 worktree+build → T1 R1 breakdown → T2 R2 offline gate → T3 R2 engine → T4 R3 → T5 R4 → T6 R5 → T7 R6 → T8 final A/B.
Every model run is one at a time. Every step commits separately.

## Risks
- Codebook quantization lowers acceptance → stop at af8, or drop R2.
- Staging chunking slows state saves → measure multi-turn TTFT.

## Requirement → task
R1 T1 · R2 T2,T3 · R3 T4 · R4 T5 · R5 T6 · R6 T7 · acceptance T8
