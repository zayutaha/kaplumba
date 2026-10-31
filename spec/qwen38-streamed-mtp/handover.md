# Qwen3.8 Flash Next: Implementation Handover

# Qwen3.8 Flash Next: Implementation Handover

Updated: 2026-10-25. This document is the authoritative handover for the Qwen3.8 streamed native MTP workstream on Apple Silicon M4 Pro.

---

## 1. Environment & Hardware Constraints

- **Host Hardware:** Apple M4 Pro, 20 GPU cores, 24 GiB unified memory, 273 GB/s bandwidth.
- **Model Checkpoint:** `~/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4`
  - Pinned revision: `65c895314393431c09050b2e04e250836b3a6eb4` (23 files, 62.8 GB total, verified).
- **Physical Memory Ceiling:** Complete process `phys_footprint` **$\le 18.00\text{ GiB}$** (`/usr/bin/time -l`) with **0 bytes OS swap growth**.
- **GPU Execution Discipline:** Single model instance on GPU at any time (`AGENTS.md` §10.2). Run binary directly; never wrap in `gpuq` or gate on host available-memory counters. Engine lock handles serialization (exit code 75 = busy).
- **Language / Runtime:** Pure Rust + raw Metal engine only (no Python in product code).
- **Worktree & Target Directories:**
  - Active Worktree: `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38`
  - Active Target Directory: `/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target`
  - Active Branch: `qwen38-implementation`

---

## 2. Pinned Performance & Quality Objectives

| Metric | Target Floor | Current Measured Status |
|---|---|---|
| **Prefill Throughput** | $\ge 500\text{ prompt tok/s}$ at 8k/16k | 47-token prefill GPU compute: 396.8 ms across 48 layers; warm prefill ~450–600 pp/s; 8k/16k matrix qualification open. |
| **Decode Throughput** | $\ge 35\text{ tok/s}$, 40 target | Serial decode: ~1.46 tok/s; Speculative MTP: 0.17 tok/s due to 122-retry restart storm (root cause diagnosed; resumption architecture designed). |
| **Physical Memory** | $\le 18.00\text{ GiB}$ peak | Measured 15.70 – 16.51 GiB across 110,880 dispatches (**1.49 – 2.30 GiB safe headroom**). |
| **Swap Growth** | **0 bytes** | **0 bytes** observed across all test runs. |
| **Cache Hit Rate** | High retention | **81.53% aggregate cache hit rate** across 4 domains (Coding, Creative, History, Logic). |
| **Sampling Profile** | Instruct non-thinking | `temperature = 0.7`, `top_p = 0.80`, `top_k = 20`, `presence_penalty = 1.5`, `repetition_penalty = 1.0` (with `--temperature 0` greedy control). |

---

## 3. Verified Native MTP Support

Native MTP support in the checkpoint was audited and verified:
1. `config.json` explicitly declares `"mtp": { "hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, ... }` and `"mtp_num_hidden_layers": 1`.
2. `model.safetensors.index.json` indexes **6,200 MTP tensors** including `mtp.pre_fc_norm_hidden.weight`, `mtp.pre_fc_norm_embedding.weight`, `mtp.fc_hidden.*`, `mtp.fc_embedding.*`, `mtp.layers.0.self_attn.*`, and all 512 `mtp.layers.0.mlp.experts.*`.
3. Companion file `mtp_hyper_connection_mixer_patch.safetensors` (13.1 MB) is present on disk and intact.

---

## 4. Completed Technical Milestones

### 4.1 Prefill Pipeline (T9i1 – T9i18)
- **Fused Epilogues:** Fused HyperConnection collapse direct-to-FP16 (`b155b733`), fused MoE gate+up+SiLU epilogue (`411801ca`), and fused MoE combine direct-to-BF16 (`324effc6`), removing intermediate FP32 device memory traffic.
- **Unified Command Buffer:** Consolidated Attention GDN and MoE forward passes into a single Metal command buffer per layer when `n_tokens <= slice_limit` (`09629ac7`).
- **Two-Phase Route-Then-Compute:** Decoupled routing from heavy GEMVs (`e2ea55c8`), eliminating duplicate GEMV dispatches on cold expert cache misses.
- **Empirical Saliency Cache Preloading:** Embedded 48-layer top-192 saliency manifest (`33bea3d0`), collapsing cold misses during prefill and achieving an **81.53% aggregate hit rate** across 110,880 dispatches.
- **Memory Footprint:** 15.70 – 16.51 GiB peak physical footprint with 0 OS swap growth.

### 4.2 Speculative MTP & Expert Bank Scaling (T9i19)
- **MTP Stem Token-ID Alignment:** Removed false assertion in `Qwen38MtpStemExecutor::encode` requiring `workspace.mtp_tap_token_id() == Some(input_token_id)`. MTP predicts token $p+1$ from hidden state $h_p$ and next token $x_{p+1}$.
- **Bank Physical Slot Expansion:** Added `plan_with_capacity(166)` in `crates/engine/src/qwen38/expert_bank.rs`, allocating spare physical slots up to `DEFAULT_BANK_CAP_BYTES = 225 MB` to prevent eviction thrashing.
- **Speculative Round Base Token:** Added `base_token: Option<u32>` to `QwenVerifiedRound` and wired target execution of `base_token` in `verify_step`, properly capturing MTP taps for downstream draft rounds.

---

## 5. Critical Finding: The 122-Retry Verifier Cascade Autopsy

In live runs (`task-12174`), `verify_step` hit `RouteMiss` retries up to retry 95–122, collapsing decode throughput to 0.17 tok/s.

### The Mechanism
1. In `crates/engine/src/qwen38/speculative.rs`, `verify_step` took `initial_checkpoint` once before `base_token`.
2. When an MTP proposal was rejected, `verify_step` drew a correction token (e.g. token 478 vs proposed 72).
3. Executing the correction token hit a `RouteMiss` in a downstream layer (e.g. Layer 1).
4. Because `verify_step` lacked layer resumption, any `RouteMiss` triggered a full rollback to `initial_checkpoint` via `target.state_mut().encode_restore_mutable_state(&initial_checkpoint)` and returned `Err(RouteMiss)` to `qwen.rs`.
5. This rollback completely threw away the execution of `base_token`!
6. The outer loop in `qwen.rs` loaded the missing expert and called `verify_step` from Layer 0 again.
7. `verify_step` re-executed `base_token` from Layer 0 to 48, re-evaluated proposal 72, rejected it, drew correction token 478, executed it from Layer 0 to Layer 1 (hit), and then hit another `RouteMiss` at Layer 2!
8. It rolled back to before `base_token` again and repeated this cycle up to 122 times!
9. Each token burned up to $122 \times 48 = 5,856$ layer passes ($>3.5\text{ seconds}$ per token).

### The Serial Decode Contrast
In serial decode (`crates/cli/src/qwen.rs:2623-2704`), route misses are handled with `execute_token_from_moe_layer(..., failing_layer)`:
- The GPU saves the layer's pre-MoE activation in `route.resume.activation`.
- When a miss occurs, `ensure_cached_experts` loads the missing expert into slot cache in ~0.5 ms.
- Execution resumes at `failing_layer` using the saved activation.
- Preceding layers are **never** re-executed, and the forward pass completes in a single run.

---

## 6. Next Steps for Implementation (T9k)

The solution is defined and ready for integration in task **T9k**:

1. **Decouple Token Execution in `verify_step`:**
   - In `crates/engine/src/qwen38/speculative.rs`, update `verify_step` to take an execution closure:
     ```rust
     mut execute_token: impl FnMut(&mut Qwen38ResidentTarget, &mut Qwen38DecodeWorkspace, u32) -> Result<(), Qwen38VerifierError>
     ```
   - In `verify_step`, execute `base_token`, accepted draft tokens, and correction tokens via `execute_token(target, workspace, tok)`.
   - Remove the `initial_checkpoint` rollback from the `RouteMiss` path. Restrict mutable-state checkpoint restoration strictly to unrecoverable errors and cancellations.

2. **Implement Resumed Token Execution in `crates/cli/src/qwen.rs`:**
   - Implement `execute_target_token_with_resume` wrapping `execute_token` and `execute_token_from_moe_layer`.
   - On `RouteMiss`, load the expert via `ensure_cached_experts`, call `target.unpoison()`, set `resume_layer = Some(failing_layer)`, and resume immediately.
   - Pass this closure into `ver.verify_step(...)`.
   - Remove the outer 128-retry `'verify` loop, as route misses are resolved transparently at the layer level during the forward pass.

3. **Benchmark Verification:**
   - Build:
     ```bash
     CARGO_TARGET_DIR=/Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target cargo build --release -p kaplumba-cli
     ```
   - Run:
     ```bash
     /usr/bin/time -l /Users/zayaantaha/coding/kaplumba/.worktrees/qwen38-target/release/kaplumba \
       --backend qwen \
       --model "$HOME/.kaplumba/models/turboderp/Qwen3.8-Flash-Next-exl3/2.05bpw_h4_ng4" \
       --prompt "What is 2+2?" \
       --max-new-tokens 20 \
       --temperature 0 \
       --mtp \
       --metrics
     ```
   - Verify zero multi-retry cascades, sustained decode acceleration, memory footprint $\le 18.00\text{ GiB}$, and 0 OS swap growth.
