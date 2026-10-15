# Implementation Notes: Bit-Exact Quad-Shuffle Word Sharing for Decode GEMV Projections

Running log per `AGENTS.md §5`. Factual and dense.

## Baseline & Technical Context (2026-10-15)

- **Machine:** Apple M4 Pro (20 GPU cores, 273 GB/s peak, 24 GiB unified RAM).
- **Model:** `~/.kaplumba/models/Gxma-repacked` (EXL3 ~3.0 bpw weights, 6 bpw head, ~12.6 GiB resident memory).
- **Baseline Throughput:**
  - Interactive chat session average: ~14.3–14.5 tok/s.
  - Short decode (31 prompt tokens): ~14.9–15.0 tok/s (full 262,144 vocabulary).
- **Instruction Issue Pressure vs. Bandwidth:**
  - Ring size is 24 words (`WORDS = 24`). Both un-shuffled and quad-shuffled kernels read the same 24 unique words per ring from L1/L2 cache lines (128 bytes).
  - The performance benefit is **reduced memory instruction issue pressure** in the GPU pipeline (Apple WWDC 2016 session 606). Issuing 4 load instructions per lane per unroll step creates load/store unit dispatch stalls. With `quad_shuffle`, issued load instructions are halved (4 loads $\to$ 2 loads per lane in paired unroll).
- **Preservation of Scalar MCG Decoder:**
  - `linear_gemv_ishizuki_k3_fused3_sk2` must retain `extract_v_mcg_32_scalar`. Substituting vector helper `extract_v_mcg_32` previously caused 6,607/24,576 raw FP32 split partial discrepancies (`spec/alu-decode-tgs-audit/implementation_notes.md:343`).
- **Loop Dimension Invariants:**
  - In `_1col_sk2` ($SK=2$), $k\_per\_split = K / 32$. Paired unroll loop requires $tk + 16 < (k\_per\_split / 16) * 16$, which strictly requires $k\_per\_split \ge 32$ tiles ($K \ge 1024$).
  - Prior tests at $K=16, 256, 592$ executed 0 iterations of the paired unroll loop.
  - Valid verification dimensions: $K=1024$ (paired unroll trips only), $K=1056$ (paired unroll + trailing), $K=5376$ (`o_proj`/`qkv_proj`), $K=21504$ (`down_proj`).

## Task T1: `linear_gemv_ishizuki_k3_colmajor_1col_sk2` Quad-Shuffle Implementation (2026-10-15)

- Implemented 4-lane `load_indexed_quad_words` word sharing in `linear_gemv_ishizuki_k3_colmajor_1col_sk2` (`crates/kernels/src/linear_repacked.metal`).
  - `quad_lane = lane & 3u;`
  - `word = 3u * (lane >> 2u) + quad_lane + 23u; word = word >= WORDS ? word - WORDS : word;`
  - `target_lane = quad_lane == 3u ? 2u : quad_lane + 1u;`
  - `last_lane = quad_lane == 3u;`
- Applied across paired unroll loop, single unroll loop, and trailing loop.
- Test harness `crates/engine/tests/fused_down_quad_words.rs`:
  - Reconstructs frozen pre-change baseline pipeline via Metal runtime compiler.
  - Tests 4 dimensions: $K=1024$ (2 paired trips, 0 trailing), $K=1056$ (2 paired trips, 1 trailing), $K=5376$ (`o_proj`, 5 paired trips, 8 trailing), $K=21504$ (`down_proj`, 21 paired trips, 0 trailing).
  - Sabotage verification:
    1. Paired unroll sabotage (`w0_0` corrupted with `word ^ 1u`): Failed immediately at $K=1024$ with `assertion left == right failed: K=1024: 512/512 split partials differed`.
    2. Trailing loop sabotage (`a0` corrupted with `word ^ 1u`): Passed $K=1024$ (0 trailing tiles), failed immediately at $K=1056$ with `assertion left == right failed: K=1056: 512/512 split partials differed`.
    3. Revert sabotage: 100% bit-exact pass across all 4 shapes (0 differing split partials out of 2048 checked).
- Commit: `c2f4d2f`

## Task T2: `linear_gemv_ishizuki_k3_fused3_sk2` Quad-Shuffle Implementation (2026-10-15)

- Implemented 4-lane `load_indexed_quad_words` word sharing in `linear_gemv_ishizuki_k3_fused3_sk2` (`crates/kernels/src/linear_repacked.metal`).
  - Quad shuffle logic applied to unroll loop and trailing loop.
  - Invariant strictly preserved: calls `extract_v_mcg_32_scalar` directly, keeping exact scalar MCG decoding arithmetic without substituting vector helpers.
- Test harness `crates/engine/tests/fused_qkv_quad_words.rs`:
  - Reconstructs frozen pre-change baseline pipeline via Metal runtime compiler.
  - Tests 3 dimensions: $K=1024$ (pure unroll trips, 0 trailing), $K=1056$ (unroll trips + 2 trailing tiles on sk=1), $K=5376$ (production `qkv_proj` shape).
  - Checks raw split partial identity across all three projections $A$ (`q_proj`), $B$ (`k_proj`), $C$ (`v_proj`).
  - Sabotage verification:
    1. Unroll loop sabotage (`w0` corrupted with `word ^ 1u`): Failed immediately at $K=1024$ with `assertion left == right failed: K=1024 proj=A: 512/512 split partials differed`.
    2. Trailing loop sabotage (`a0` corrupted with `word ^ 1u`): Passed $K=1024$ (0 trailing tiles), failed immediately at $K=1056$ with `assertion left == right failed: K=1056 proj=A: 256/512 split partials differed` (the 256 partials of split 1 which enters the trailing loop).
    3. Revert sabotage: 100% bit-exact pass across all shapes and projections (0 differing split partials).
- Commit: `1df9548`

## Task T3: End-to-End Acceptance Benchmarking and Parity Audit (2026-10-15)

- Built production binary `./target/release/kaplumba`.
- Executed end-to-end decode on `~/.kaplumba/models/Gxma-repacked`:
  - Run 1 (32 new tokens):
    - `load_ms=2811.282`, `ttft_ms=454.517`, `prefill_tok_s=52.824`, `decode_tok_s=15.302`
    - Full text: "Silver dust on velvet night, / Ancient fires of distant light. / Silent watchers, cold and far, / Each a tiny, burning star."
  - Run 2 (128 new tokens):
    - `load_ms=846.802`, `ttft_ms=460.046`, `prefill_tok_s=52.181`, `decode_tok_s=14.992`
    - Flawless output coherence and full 262,144 vocabulary projection.
  - Zero Swap Growth Audit:
    - Pre-run: `used = 1692.81M`
    - Post-run: `used = 1692.81M` (0 bytes swap growth)
  - Unit test regression verification:
    - `fused_down_quad_words`: ok (8.21s)
    - `fused_qkv_quad_words`: ok (5.32s)


