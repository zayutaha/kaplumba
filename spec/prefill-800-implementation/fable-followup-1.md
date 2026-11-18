Good audit. You were right that the architecture was underspecified. Here is the missing data, read directly from the
model file's GGUF header. Redo sections A, B and F with it, then go deeper as asked below.

## Real model dimensions (GGUF metadata, MEASURED)

- Architecture `qwen4exp` ("Qwen3.8-Flash-Next", size label 512x56B). 48 blocks, hidden size d = 2560.
- Every 4th layer (3, 7, …, 47) is full attention: 12 layers. The other 36 are Gated-DeltaNet (SSM).
- **MoE in every layer:** 512 routed experts, top-10, expert FFN width m = 640 (gate, up, down), plus one shared
  expert of width 640.
  - Router: `ffn_gate_inp` [2560 → 512].
  - Shared-expert gate: [2560 → 1].
- **Attention layers:**
  - 24 query heads and 2 KV heads, head_dim 256 (key and value length 256).
  - `attn_q` [2560 → 12288]; the 12288 is 24×256×2, i.e. q plus a gate.
  - `attn_k` and `attn_v` [2560 → 512]; `attn_output` [6144 → 2560].
  - q/k RMSNorm. RoPE: dimension_count 64, sections [11, 11, 10, 0], base 1e7.
  - `attention.compress_ratios` = 4 on every attention layer.
- **Sparse indexer, attention layers only:** 4 heads, key length 128, top_k 2048.
  - `indexer.q_proj` [2560 → 512]; `indexer.k_proj` [2560 → 128].
- **GDN layers:**
  - `attn_qkv` [2560 → 10240]; `attn_gate` [2560 → 6144]; `ssm_out` [6144 → 2560].
  - `ssm_alpha` and `ssm_beta` [2560 → 48]; `ssm_conv1d` kernel 4 over 10240 channels.
  - ssm state_size 128, group_count 16, time_step_rank 48, inner_size 6144.
- **Hyper-connections:** count 4 (so the residual stream is 4×2560 = 10240 wide), low rank 320. Per layer, both the attn
  and ffn sides have:
  - `hc_*_down` [10240 → 320] and `hc_*_up` [320 → 10240];
  - `hc_*_inject` [10240 → 4] and an RMSNorm over 10240.
  - The output head also has an `output_hc_down`/`output_hc_up` pair.
- **Per-layer embeddings (PLE) on layer 1:** an n-gram hash embedding (ngram 3, 8 heads per n-gram, 16 hash tables of
  ~20M rows each), embedding_length_per_layer_input 160.
- **Output head:** [2560 → 248320], vocab 248,320. It runs only for the last token in prefill.
- **Quantization per tensor (examples, layer 0 / layer 3):**
  - Routed experts: gate/up IQ3_XXS or IQ2_S, down IQ4_NL.
  - Shared expert: mixed Q4_K/Q5_0/IQ4_XS.
  - attn_qkv: Q6_K. attn_q: IQ4_XS. attn_k/v: Q6_K. attn_output/ssm_out: Q8_0.
  - Hyper-connections, router, indexer, alpha/beta: BF16.
  - Model files total ≈ 83.9 GB on disk.
- **Token count:** the engine executes the full templated prompt. Use **4,788 executed tokens** for work accounting,
  in calls of 2048 + 2048 + 692. The 4,699 figure is the payload used for the tok/s headline; the earlier
  "2048+2048+603" was quoted from an older measurement. Report both tok/s conventions.
- **"Host expert loading ≈ 2.4 s":** this is cumulative host-side time inside the expert-load path from a profiler
  trace, not proven elapsed time, so treat its overlap as unknown. Experts not already in slots come from the SSD
  through the OS page cache (cold run = expert slots cold; the page cache is not guaranteed cold).

## What I want now

1. **Recompute the FLOP ledger** from these dimensions, per component (routed experts, shared expert, router, GDN
   projections, GDN recurrence, attention projections, attention scores with compress ratio 4 and the indexer top_k
   2048, indexer, hyper-connections, PLE, output head), for 4,788 tokens. Say whether 53.97 TFLOP is right, what
   "legal pruning" could plausibly have removed (e.g. layer-47 rows not needed for the last token's logits), and give
   the corrected floor under your three serialisation assumptions.

2. **Compute the bytes too:**
   - expert bytes per layer at these quant types;
   - the union of expert bytes touched over a 2048-token call (top-10 of 512 at 2048 tokens: estimate the expected
     number of distinct experts, assuming uniform routing and stating that assumption);
   - total expert bytes read from the SSD on a cold paste vs the ~7-9 GB arena.
   Does SSD/page-cache bandwidth set a floor above the compute floor? Use ~6-7 GB/s as a GUESS for internal-SSD reads
   and label it as such.

3. **Stop hedging the plan.** For each surviving idea, give your single best estimate of the saving, your probability
   it pans out, and the expected value (saving × probability). Rank by expected value per engineering day.

4. **Go deep on your one genuinely new idea**, the placement-sparse-buffer scratch mapped over the arena's plane-tail
   pages. Give:
   - the exact Metal API sequence (heap type, buffer creation flags, the mapping-update calls, which queue, and
     fences/events);
   - the OS/Metal version requirements;
   - what tile granularity the mapping needs vs our 84 MB plane tails;
   - how CPU-accessed panels are handled;
   - how decode keeps working while pages are lent;
   - the concrete failure modes;
   - a minimal standalone ObjC++ test, as code, that we can compile and run on this Mac in under an hour.

5. **Give the exact trace schema** for your Experiment 1 (fields, units, where each timestamp is taken), so we can add
   it to the engine and send you real numbers. Say which three numbers from that trace would most change your
   verdict.

6. **The question that matters most:** with the real dimensions, which single resource bounds us at 800: GPU matrix
   rate, SSD bytes, the serial GDN/attention chain, or dispatch gaps? If you had one week, what would you build?
