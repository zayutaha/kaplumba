//! spec/mtp-40tps T6: drafter forward pass (single-token decode step).
//!
//! The drafter (`Gemma4AssistantForCausalLM`, text_config hidden 1024, 4
//! layers) reads the target's *shared* K/V per layer type and produces a
//! hidden state sized for the target. This module mirrors the MLX reference
//! (`mlx_vlm.speculative.drafters.gemma4_assistant`); the numerical contract
//! is pinned by `tests/drafter_forward.rs` against golden arrays dumped from
//! the reference.

use kaplumba_kernels::affine::AffineKernels;
use kaplumba_kernels::attention::{AttentionEncodeRequest, AttentionKernels, AttentionRequest};
use kaplumba_kernels::elements::{ElementKernels, RopeBufferRequest, RopeRequest};
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Buffer, CommandQueue, Device, MTLResourceOptions};

use crate::drafter::DrafterWeights;

pub struct DrafterSharedKv {
    pub sliding: KvSlice,
    pub full: KvSlice,
}

pub struct KvSlice {
    /// [position][kv_head * head_dim] layout, identical to the target's cache.
    pub keys: Vec<u16>,
    pub values: Vec<u16>,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub len: usize,
    /// key position array sent to the attention kernel; `0..len` suffices when
    /// the slice holds a real contiguous prefix.
    pub positions: Vec<u32>,
}

struct Layer {
    full: bool,
    n_q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    intermediate: usize,
}

pub struct DrafterModel {
    weights: DrafterWeights,
    affine: &'static AffineKernels,
    attention: AttentionKernels,
    elements: &'static ElementKernels,
    layers: [Layer; 4],
    queue: CommandQueue,
    scratch: DrafterScratch,
}

struct DrafterLayerScratch {
    q_raw: Buffer,
    q_norm: Buffer,
    q_rope: Buffer,
    attended: Buffer,
    o: Buffer,
    post_attention_norm: Buffer,
    residual: Buffer,
    ffn_norm: Buffer,
    gate: Buffer,
    up: Buffer,
    activated: Buffer,
    mlp: Buffer,
    post_ffn_norm: Buffer,
    scaled: Buffer,
}

struct DrafterScratch {
    input: Buffer,
    hidden: [Buffer; 2],
    norm: Buffer,
    query_position: Buffer,
    final_norm: Buffer,
    post_projection: Buffer,
    logits: Buffer,
    layers: [DrafterLayerScratch; 4],
}

fn u16_buffer(device: &Device, elements: usize) -> Buffer {
    device.new_buffer((elements * 2) as u64, MTLResourceOptions::StorageModeShared)
}

fn read_buffer(buffer: &Buffer, count: usize) -> Vec<u16> {
    let mut values = vec![0u16; count];
    unsafe {
        std::ptr::copy_nonoverlapping(buffer.contents() as *const u16, values.as_mut_ptr(), count);
    }
    values
}

fn layer_scratch(device: &Device) -> DrafterLayerScratch {
    DrafterLayerScratch {
        q_raw: u16_buffer(device, 32 * 512),
        q_norm: u16_buffer(device, 32 * 512),
        q_rope: u16_buffer(device, 32 * 512),
        attended: u16_buffer(device, 32 * 512),
        o: u16_buffer(device, 1024),
        post_attention_norm: u16_buffer(device, 1024),
        residual: u16_buffer(device, 1024),
        ffn_norm: u16_buffer(device, 1024),
        gate: u16_buffer(device, 8192),
        up: u16_buffer(device, 8192),
        activated: u16_buffer(device, 8192),
        mlp: u16_buffer(device, 1024),
        post_ffn_norm: u16_buffer(device, 1024),
        scaled: u16_buffer(device, 1024),
    }
}

impl DrafterScratch {
    fn new(device: &Device) -> Self {
        Self {
            input: u16_buffer(device, 2 * 5376),
            hidden: [u16_buffer(device, 1024), u16_buffer(device, 1024)],
            norm: u16_buffer(device, 1024),
            query_position: device.new_buffer(4, MTLResourceOptions::StorageModeShared),
            final_norm: u16_buffer(device, 1024),
            post_projection: u16_buffer(device, 5376),
            logits: u16_buffer(device, 262144),
            layers: std::array::from_fn(|_| layer_scratch(device)),
        }
    }

    fn bytes(&self) -> u64 {
        self.input.length()
            + self
                .hidden
                .iter()
                .map(|buffer| buffer.length())
                .sum::<u64>()
            + self.norm.length()
            + self.query_position.length()
            + self.final_norm.length()
            + self.post_projection.length()
            + self.logits.length()
            + self
                .layers
                .iter()
                .map(|layer| {
                    layer.q_raw.length()
                        + layer.q_norm.length()
                        + layer.q_rope.length()
                        + layer.attended.length()
                        + layer.o.length()
                        + layer.post_attention_norm.length()
                        + layer.residual.length()
                        + layer.ffn_norm.length()
                        + layer.gate.length()
                        + layer.up.length()
                        + layer.activated.length()
                        + layer.mlp.length()
                        + layer.post_ffn_norm.length()
                        + layer.scaled.length()
                })
                .sum::<u64>()
    }
}

impl DrafterModel {
    pub fn new(weights: DrafterWeights) -> Result<Self, DrafterError> {
        let device = Device::system_default().ok_or(DrafterError::Kernels(
            "Metal device unavailable".to_string(),
        ))?;
        let affine = AffineKernels::shared().map_err(|e| DrafterError::Kernels(e.to_string()))?;
        let attention =
            AttentionKernels::new().map_err(|e| DrafterError::Kernels(e.to_string()))?;
        let elements =
            ElementKernels::shared().map_err(|e| DrafterError::Kernels(e.to_string()))?;
        let layer_types = [false, false, false, true]; // sliding, sliding, sliding, full
        let mut layers = Vec::new();
        for i in 0..4usize {
            let full = layer_types[i];
            let head_shape = shape_of_qproj(&weights, i)?;
            let (n_q_heads, head_dim) = if full {
                (32usize, 512usize)
            } else {
                (32usize, 256usize)
            };
            debug_assert_eq!(n_q_heads * head_dim, head_shape);
            let kv_heads = if full { 4 } else { 16 };
            let intermediate = {
                let s = weights
                    .shape(&format!("model.layers.{i}.mlp.gate_proj.weight"))
                    .ok_or(DrafterError::MissingTensor)?;
                s[0] // [intermediate, hidden/8]
            };
            layers.push(Layer {
                full,
                n_q_heads,
                kv_heads,
                head_dim,
                sliding_window: if full { usize::MAX } else { 1024 },
                intermediate,
            });
        }
        let mut it = layers.into_iter();
        let layers = [
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
            it.next().unwrap(),
        ];
        Ok(Self {
            weights,
            affine,
            attention,
            elements,
            layers,
            queue: device.new_command_queue(),
            scratch: DrafterScratch::new(&device),
        })
    }

    /// Fixed device scratch owned by the assistant. It is independent of the
    /// target context and stays below the spec's 64 MiB bound.
    pub fn gpu_scratch_bytes(&self) -> u64 {
        self.scratch.bytes()
    }

    /// Encode one native assistant step against retained target KV buffers.
    /// The seven affine projections, norms, RoPE, attention and residual/MLP
    /// operations share one command buffer; only the final three output rows
    /// are read back for the current host-controlled proposal loop.
    pub fn forward_gpu(
        &self,
        inputs_embeds_row: &[u16],
        shared: &crate::gpu_cache::SharedKvViews,
        position: usize,
    ) -> Result<(DrafterStep, Vec<u16>), DrafterError> {
        if inputs_embeds_row.len() != 2 * 5376
            || shared.sliding.kv_heads != 16
            || shared.sliding.head_dim != 256
            || shared.full.kv_heads != 4
            || shared.full.head_dim != 512
            || shared.sliding.valid_end != shared.full.valid_end
            || position.checked_add(1) != Some(shared.sliding.valid_end)
        {
            return Err(DrafterError::BadShape);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                inputs_embeds_row.as_ptr(),
                self.scratch.input.contents() as *mut u16,
                inputs_embeds_row.len(),
            );
            *(self.scratch.query_position.contents() as *mut u32) = position as u32;
        }

        let mut encoder = MetalEncoder::new(&self.queue)
            .map_err(|error| DrafterError::Kernels(error.to_string()))?;
        let result = self.encode_forward_gpu(&mut encoder, shared, position);
        if let Err(error) = result {
            encoder.abandon();
            return Err(error);
        }
        encoder
            .commit_and_wait()
            .map_err(|error| DrafterError::Kernels(error.to_string()))?;

        let hidden = read_buffer(&self.scratch.final_norm, 1024);
        let last_hidden = read_buffer(&self.scratch.post_projection, 5376);
        let logits = read_buffer(&self.scratch.logits, 262144);
        Ok((
            DrafterStep {
                last_hidden,
                hidden,
            },
            logits,
        ))
    }

    fn encode_forward_gpu(
        &self,
        encoder: &mut MetalEncoder<'_>,
        shared: &crate::gpu_cache::SharedKvViews,
        position: usize,
    ) -> Result<(), DrafterError> {
        self.encode_gemv(
            encoder,
            &self.scratch.input,
            &self.scratch.hidden[0],
            "pre_projection",
            1024,
            10752,
        )?;
        let mut current = 0usize;
        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{index}");
            let scratch = &self.scratch.layers[index];
            self.elements.encode_rms_norm(
                encoder,
                &self.scratch.hidden[current],
                self.tensor_buffer(&format!("{prefix}.input_layernorm.weight"))?,
                &self.scratch.norm,
                1,
                1024,
                1e-6,
            )?;
            let q_width = layer.n_q_heads * layer.head_dim;
            self.encode_gemv(
                encoder,
                &self.scratch.norm,
                &scratch.q_raw,
                &format!("{prefix}.self_attn.q_proj"),
                q_width,
                1024,
            )?;
            self.elements.encode_rms_norm(
                encoder,
                &scratch.q_raw,
                self.tensor_buffer(&format!("{prefix}.self_attn.q_norm.weight"))?,
                &scratch.q_norm,
                layer.n_q_heads,
                layer.head_dim,
                1e-6,
            )?;
            self.elements.encode_rope(
                encoder,
                &scratch.q_norm,
                &scratch.q_rope,
                RopeBufferRequest {
                    tokens: 1,
                    heads: layer.n_q_heads,
                    head_dim: layer.head_dim,
                    offset: position,
                    theta: if layer.full { 1_000_000.0 } else { 10_000.0 },
                    partial_factor: if layer.full { 0.25 } else { 1.0 },
                    proportional: layer.full,
                },
            )?;
            let kv = if layer.full {
                &shared.full
            } else {
                &shared.sliding
            };
            self.attention.encode_online_attention(
                encoder,
                AttentionEncodeRequest {
                    queries: &scratch.q_rope,
                    keys: &kv.keys,
                    values: &kv.values,
                    query_positions: &self.scratch.query_position,
                    key_positions: &kv.positions,
                    output: &scratch.attended,
                    queries_count: 1,
                    q_heads: layer.n_q_heads,
                    kv_heads: kv.kv_heads,
                    head_dim: kv.head_dim,
                    key_count: kv.key_count,
                    scale: 1.0,
                    window: if layer.full {
                        0
                    } else {
                        assistant_window(position, layer.sliding_window)
                    },
                },
            )?;
            self.encode_gemv(
                encoder,
                &scratch.attended,
                &scratch.o,
                &format!("{prefix}.self_attn.o_proj"),
                1024,
                q_width,
            )?;
            self.elements.encode_rms_norm(
                encoder,
                &scratch.o,
                self.tensor_buffer(&format!("{prefix}.post_attention_layernorm.weight"))?,
                &scratch.post_attention_norm,
                1,
                1024,
                1e-6,
            )?;
            self.elements.encode_residual_add(
                encoder,
                &self.scratch.hidden[current],
                &scratch.post_attention_norm,
                &scratch.residual,
                1024,
            )?;
            self.elements.encode_rms_norm(
                encoder,
                &scratch.residual,
                self.tensor_buffer(&format!("{prefix}.pre_feedforward_layernorm.weight"))?,
                &scratch.ffn_norm,
                1,
                1024,
                1e-6,
            )?;
            self.encode_gemv(
                encoder,
                &scratch.ffn_norm,
                &scratch.gate,
                &format!("{prefix}.mlp.gate_proj"),
                layer.intermediate,
                1024,
            )?;
            self.encode_gemv(
                encoder,
                &scratch.ffn_norm,
                &scratch.up,
                &format!("{prefix}.mlp.up_proj"),
                layer.intermediate,
                1024,
            )?;
            self.elements.encode_gated_gelu(
                encoder,
                &scratch.gate,
                &scratch.up,
                &scratch.activated,
                layer.intermediate,
            )?;
            self.encode_gemv(
                encoder,
                &scratch.activated,
                &scratch.mlp,
                &format!("{prefix}.mlp.down_proj"),
                1024,
                layer.intermediate,
            )?;
            self.elements.encode_rms_norm(
                encoder,
                &scratch.mlp,
                self.tensor_buffer(&format!("{prefix}.post_feedforward_layernorm.weight"))?,
                &scratch.post_ffn_norm,
                1,
                1024,
                1e-6,
            )?;
            self.elements.encode_residual_add(
                encoder,
                &scratch.residual,
                &scratch.post_ffn_norm,
                &scratch.scaled,
                1024,
            )?;
            let scalar = layer_scalar_of(&self.weights, index)?;
            let next = 1 - current;
            self.elements.encode_layer_scale(
                encoder,
                &scratch.scaled,
                &self.scratch.hidden[next],
                1024,
                scalar,
            )?;
            current = next;
        }
        self.elements.encode_rms_norm(
            encoder,
            &self.scratch.hidden[current],
            self.tensor_buffer("model.norm.weight")?,
            &self.scratch.final_norm,
            1,
            1024,
            1e-6,
        )?;
        self.encode_gemv(
            encoder,
            &self.scratch.final_norm,
            &self.scratch.post_projection,
            "post_projection",
            5376,
            1024,
        )?;
        self.encode_gemv(
            encoder,
            &self.scratch.final_norm,
            &self.scratch.logits,
            "model.embed_tokens",
            262144,
            1024,
        )?;
        Ok(())
    }

    fn tensor_buffer(&self, name: &str) -> Result<&Buffer, DrafterError> {
        self.weights.buffer(name).ok_or(DrafterError::MissingTensor)
    }

    fn encode_gemv(
        &self,
        encoder: &mut MetalEncoder<'_>,
        input: &Buffer,
        output: &Buffer,
        base: &str,
        rows: usize,
        columns: usize,
    ) -> Result<(), DrafterError> {
        self.affine.gemv_buffers_encoded(
            encoder,
            input,
            self.tensor_buffer(&format!("{base}.weight"))?,
            self.tensor_buffer(&format!("{base}.scales"))?,
            self.tensor_buffer(&format!("{base}.biases"))?,
            output,
            rows,
            columns,
            64,
        )?;
        Ok(())
    }

    /// Single-token decode step: inputs_embeds_row is the concat
    /// `[target_embed(last_token), previous_target_hidden]` of width 10752.
    /// Returns last_hidden (width 5376) and post-projection-hidden (width 1024).
    pub fn forward(
        &self,
        inputs_embeds_row: &[u16],
        shared: &DrafterSharedKv,
        position: usize,
    ) -> Result<DrafterStep, DrafterError> {
        if inputs_embeds_row.len() != 2 * 5376 {
            return Err(DrafterError::BadShape);
        }
        let mut h: Vec<u16> = self.gemv_named(
            inputs_embeds_row,
            "pre_projection",
            1024,
            inputs_embeds_row.len(),
        )?;
        trace_stage("pre_projection", &h);

        for (i, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{i}");
            let hn = self.elements.rms_norm(
                &h,
                self.tensor_as_f16(&format!("{prefix}.input_layernorm.weight"))?,
                1,
                1024,
                1e-6,
            )?;
            trace_stage(&format!("layer{i}.input_layernorm"), &hn);
            let q = self.gemv_named(
                &hn,
                &format!("model.layers.{i}.self_attn.q_proj"),
                layer.n_q_heads * layer.head_dim,
                1024,
            )?;
            let q = self.elements.rms_norm(
                &q,
                self.tensor_as_f16(&format!("{prefix}.self_attn.q_norm.weight"))?,
                layer.n_q_heads,
                layer.head_dim,
                1e-6,
            )?;
            let q = self.elements.rope(RopeRequest {
                input: &q,
                tokens: 1,
                heads: layer.n_q_heads,
                head_dim: layer.head_dim,
                offset: position,
                theta: if layer.full { 1_000_000.0 } else { 10_000.0 },
                partial_factor: if layer.full { 0.25 } else { 1.0 },
                proportional: layer.full,
            })?;
            trace_stage(&format!("layer{i}.q_rope"), &q);
            let kv = if layer.full {
                &shared.full
            } else {
                &shared.sliding
            };
            if kv.kv_heads * kv.head_dim != kv.keys.len() / kv.len.max(1) {
                return Err(DrafterError::BadShape);
            }
            let attn = self.attention.online_attention(AttentionRequest {
                queries: &q,
                keys: &kv.keys,
                values: &kv.values,
                query_positions: &[position as u32],
                key_positions: &kv.positions,
                q_heads: layer.n_q_heads,
                kv_heads: kv.kv_heads,
                head_dim: kv.head_dim,
                scale: 1.0,
                window: if layer.full {
                    0
                } else {
                    assistant_window(position, layer.sliding_window)
                },
            })?;
            trace_stage(&format!("layer{i}.attn"), &attn);
            let o = self.gemv_named(
                &attn,
                &format!("model.layers.{i}.self_attn.o_proj"),
                1024,
                layer.n_q_heads * layer.head_dim,
            )?;
            let o = self.elements.rms_norm(
                &o,
                self.tensor_as_f16(&format!("{prefix}.post_attention_layernorm.weight"))?,
                1,
                1024,
                1e-6,
            )?;
            let mut out = self.elements.residual_add(&h, &o)?;
            trace_stage(&format!("layer{i}.post_attn_residual"), &out);

            let resid = out.clone();
            let hn = self.elements.rms_norm(
                &out,
                self.tensor_as_f16(&format!("{prefix}.pre_feedforward_layernorm.weight"))?,
                1,
                1024,
                1e-6,
            )?;
            let gate = self.gemv_named(
                &hn,
                &format!("model.layers.{i}.mlp.gate_proj"),
                layer.intermediate,
                1024,
            )?;
            let up = self.gemv_named(
                &hn,
                &format!("model.layers.{i}.mlp.up_proj"),
                layer.intermediate,
                1024,
            )?;
            let act = self.elements.gated_gelu(&gate, &up)?;
            let mlp = self.gemv_named(
                &act,
                &format!("model.layers.{i}.mlp.down_proj"),
                1024,
                layer.intermediate,
            )?;
            let mlp = self.elements.rms_norm(
                &mlp,
                self.tensor_as_f16(&format!("{prefix}.post_feedforward_layernorm.weight"))?,
                1,
                1024,
                1e-6,
            )?;
            out = self.elements.residual_add(&resid, &mlp)?;
            let scalar = layer_scalar_of(&self.weights, i)?;
            h = self.elements.layer_scale(&out, scalar)?;
            trace_stage(&format!("layer{i}.out"), &h);
        }

        let h_normed =
            self.elements
                .rms_norm(&h, self.tensor_as_f16("model.norm.weight")?, 1, 1024, 1e-6)?;
        trace_stage("final_norm", &h_normed);
        let last_hidden = self.gemv_named(&h_normed, "post_projection", 5376, 1024)?;
        trace_stage("post_projection", &last_hidden);
        Ok(DrafterStep {
            last_hidden,
            hidden: h_normed,
        })
    }

    /// Project the post-projection hidden through the tied `embed_tokens`
    /// (`lm_head`), returning a `vocab`-wide f16 row. The drafter ties its
    /// lm_head to `model.embed_tokens`, which is itself affine-quantized, so this
    /// is the same GEMV with a different base name.
    pub fn logits(&self, hidden: &[u16]) -> Result<Vec<u16>, DrafterError> {
        let vocab = self
            .weights
            .shape("model.embed_tokens.weight")
            .ok_or(DrafterError::MissingTensor)?[0];
        self.gemv_named(hidden, "model.embed_tokens", vocab, hidden.len())
    }

    fn gemv_named(
        &self,
        x: &[u16],
        base: &str,
        n: usize,
        k: usize,
    ) -> Result<Vec<u16>, DrafterError> {
        let w = self
            .weights
            .buffer(&format!("{base}.weight"))
            .ok_or(DrafterError::MissingTensor)?;
        let s = self
            .weights
            .buffer(&format!("{base}.scales"))
            .ok_or(DrafterError::MissingTensor)?;
        let b = self
            .weights
            .buffer(&format!("{base}.biases"))
            .ok_or(DrafterError::MissingTensor)?;
        let y = self
            .affine
            .alloc_u16(n)
            .map_err(|e| DrafterError::Kernels(e.to_string()))?;
        let xb = {
            let xb = self
                .affine
                .alloc_u16(x.len())
                .map_err(|e| DrafterError::Kernels(e.to_string()))?;
            unsafe {
                std::ptr::copy_nonoverlapping(x.as_ptr(), xb.contents() as *mut u16, x.len());
            }
            xb
        };
        self.affine
            .gemv_buffers(&xb, w, s, b, &y, n, k, 64)
            .map_err(|e| DrafterError::Kernels(e.to_string()))?;
        let src = y.contents() as *const u16;
        let mut out = vec![0u16; n];
        unsafe {
            std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), n);
        }
        Ok(out)
    }

    fn tensor_as_f16(&self, name: &str) -> Result<&[u16], DrafterError> {
        // DrafterWeights converted bf16->f16 at load; peek at the buffer's contents.
        let buf = self
            .weights
            .buffer(name)
            .ok_or(DrafterError::MissingTensor)?;
        let n = self
            .weights
            .shape(name)
            .ok_or(DrafterError::MissingTensor)?
            .iter()
            .product::<usize>();
        let ptr = buf.contents() as *const u16;
        Ok(unsafe { std::slice::from_raw_parts(ptr, n) })
    }
}

/// NaN/infinity probe used by the MTP acceptance harness to localise a bad
/// stage. Off unless `KAPLUMBA_DRAFTER_TRACE` is set; the check is O(n) over
/// rows that are at most 5376 wide, so it is not free but never runs in
/// production.
fn trace_stage(name: &str, values: &[u16]) {
    if std::env::var_os("KAPLUMBA_DRAFTER_TRACE").is_none() {
        return;
    }
    let bad = values
        .iter()
        .filter(|v| {
            let f = half::f16::from_bits(**v).to_f32();
            f.is_nan() || f.is_infinite()
        })
        .count();
    let head: Vec<String> = values
        .iter()
        .take(4)
        .map(|v| format!("{:.4}", half::f16::from_bits(*v).to_f32()))
        .collect();
    eprintln!(
        "[drafter] {name}: len={} bad={bad} head=[{}]",
        values.len(),
        head.join(", ")
    );
}

fn shape_of_qproj(weights: &DrafterWeights, i: usize) -> Result<usize, DrafterError> {
    let s = weights
        .shape(&format!("model.layers.{i}.self_attn.q_proj.weight"))
        .ok_or(DrafterError::MissingTensor)?;
    Ok(s[0])
}

fn layer_scalar_of(weights: &DrafterWeights, i: usize) -> Result<f32, DrafterError> {
    let buf = weights
        .buffer(&format!("model.layers.{i}.layer_scalar"))
        .ok_or(DrafterError::MissingTensor)?;
    let ptr = buf.contents() as *const u16;
    Ok(half::f16::from_bits(unsafe { *ptr }).to_f32())
}

/// MLX maps a full sliding cache's next-position mask onto local offset
/// `window`, which excludes its oldest key. Express that lower edge using the
/// absolute last-valid query position without making `valid_end` causal-live:
/// a rejected stale key at exactly `valid_end` must remain masked.
fn assistant_window(position: usize, window: usize) -> usize {
    if window > 0 && position >= window {
        window - 1
    } else {
        window
    }
}

pub struct DrafterStep {
    pub last_hidden: Vec<u16>,
    pub hidden: Vec<u16>,
}

#[derive(Debug, thiserror::Error)]
pub enum DrafterError {
    #[error("kernels: {0}")]
    Kernels(String),
    #[error("missing tensor")]
    MissingTensor,
    #[error("bad shape")]
    BadShape,
}

impl From<kaplumba_kernels::exl3::KernelError> for DrafterError {
    fn from(e: kaplumba_kernels::exl3::KernelError) -> Self {
        DrafterError::Kernels(e.to_string())
    }
}
