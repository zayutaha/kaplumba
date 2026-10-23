use serde::Deserialize;
use thiserror::Error;

const EXPECTED_MODEL_TYPE: &str = "qwen4_exp";
const EXPECTED_TEXT_MODEL_TYPE: &str = "qwen4_exp_text";
const EXPECTED_ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";

#[derive(Debug, Error)]
pub enum Qwen38ConfigError {
    #[error("invalid Qwen config JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("unsupported model type {0}; expected {EXPECTED_MODEL_TYPE}")]
    UnsupportedModelType(String),
    #[error("unsupported Qwen architecture {0}")]
    UnsupportedArchitecture(String),
    #[error("invalid Qwen config: {0}")]
    Invalid(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenLayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenActivationDType {
    Float16,
    BFloat16,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Qwen38Config {
    pub activation_dtype: QwenActivationDType,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<QwenLayerType>,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub vocab_size: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub ngram_vocab_size_base: usize,
    pub max_position_embeddings: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Model-wide average metadata only; per-tensor rates come from EXL3 headers.
    pub quantization_average_bits: f32,
    pub quantization_head_bits: u8,
    pub quantization_codebook: String,
    pub mtp_num_hidden_layers: usize,
    pub mtp_layer_types: Vec<QwenLayerType>,
    pub mtp_hybrid: bool,
    pub mtp_bits: u8,
}

impl Qwen38Config {
    pub fn from_json(bytes: &[u8]) -> Result<Self, Qwen38ConfigError> {
        let value: serde_json::Value = serde_json::from_slice(bytes)?;
        let model_type = value
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| Qwen38ConfigError::Invalid("missing root model_type".into()))?;
        if model_type != EXPECTED_MODEL_TYPE {
            return Err(Qwen38ConfigError::UnsupportedModelType(
                model_type.to_string(),
            ));
        }
        let architectures = value
            .get("architectures")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| Qwen38ConfigError::Invalid("missing architectures list".into()))?;
        if !architectures
            .iter()
            .filter_map(serde_json::Value::as_str)
            .any(|architecture| architecture == EXPECTED_ARCHITECTURE)
        {
            return Err(Qwen38ConfigError::UnsupportedArchitecture(
                architectures
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", "),
            ));
        }
        let raw: RawConfig = serde_json::from_value(value)?;
        if raw.text_config.model_type != EXPECTED_TEXT_MODEL_TYPE {
            return invalid(format!(
                "text model_type must be {EXPECTED_TEXT_MODEL_TYPE}, got {}",
                raw.text_config.model_type
            ));
        }

        let text = raw.text_config;
        let activation_dtype = match text.dtype.as_str() {
            "float16" => QwenActivationDType::Float16,
            "bfloat16" => QwenActivationDType::BFloat16,
            other => return invalid(format!("unsupported activation dtype {other}")),
        };
        let layer_types = parse_layer_types(&text.layer_types)?;
        let mtp_layer_types = parse_layer_types(&text.mtp.layer_types)?;
        if text.num_hidden_layers != 48
            || layer_types.len() != text.num_hidden_layers
            || text.full_attention_interval != 4
            || layer_types.iter().enumerate().any(|(index, kind)| {
                let expected = if index % 4 == 3 {
                    QwenLayerType::FullAttention
                } else {
                    QwenLayerType::LinearAttention
                };
                *kind != expected
            })
        {
            return invalid(
                "expected 48 layers with three linear-attention layers per full-attention layer"
                    .into(),
            );
        }
        if text.hidden_size != 2560 || text.hc_count != 4 || text.hc_lowrank != 320 {
            return invalid(format!(
                "unsupported hyper-connection geometry: hidden={}, hc_count={}, hc_lowrank={}",
                text.hidden_size, text.hc_count, text.hc_lowrank
            ));
        }
        if text.head_dim != 256
            || text.num_attention_heads != 24
            || text.num_key_value_heads != 2
            || text.vocab_size != 248_320
        {
            return invalid("unsupported QSA or vocabulary geometry".into());
        }
        if text.linear_num_key_heads != 16
            || text.linear_num_value_heads != 48
            || text.linear_key_head_dim != 128
            || text.linear_value_head_dim != 128
            || text.linear_conv_kernel_dim != 4
        {
            return invalid("unsupported GDN head or convolution geometry".into());
        }
        if text.num_experts != 512
            || text.num_experts_per_tok != 10
            || text.moe_intermediate_size != 640
            || text.shared_expert_intermediate_size != 640
        {
            return invalid("unsupported MoE geometry".into());
        }
        if text.ple_layer_ids != [2]
            || text.ple_embed_dim != text.hidden_size
            || text.ple_conv_kernel_size != 4
        {
            return invalid("unsupported PLE layer or embedding geometry".into());
        }
        if text.ngram_size != 3 || text.ngram_vocab_size_base != 20_000_000 {
            return invalid("unsupported PLE n-gram metadata".into());
        }
        if text.bos_token_id != 248_044
            || text.eos_token_id != 248_044
            || text.bos_token_id as usize >= text.vocab_size
        {
            return invalid("unsupported BOS/EOS token IDs".into());
        }
        if text.mtp.num_hidden_layers != 1
            || mtp_layer_types != [QwenLayerType::FullAttention]
            || !text.mtp.hybrid
            || text.mtp_use_dedicated_embeddings
            || text.tie_word_embeddings
            || raw.tie_word_embeddings
        {
            return invalid("unsupported native MTP or tied-embedding layout".into());
        }
        if text.max_position_embeddings != 262_144
            || (text.partial_rotary_factor - 0.25).abs() > f32::EPSILON
            || (text.rope_parameters.rope_theta - 10_000_000.0).abs() > 1.0
            || !text.rms_norm_eps.is_finite()
            || text.rms_norm_eps <= 0.0
        {
            return invalid("unsupported RoPE, context, or normalization metadata".into());
        }

        let quant = raw.quantization_config;
        if quant.quant_method != "exl3"
            || quant.codebook != "mul1"
            || (quant.bits - 2.05).abs() > 0.001
            || quant.head_bits != 4
            || quant.mtp_bits != 2
        {
            return invalid("unsupported EXL3 model summary metadata".into());
        }

        Ok(Self {
            activation_dtype,
            hidden_size: text.hidden_size,
            num_hidden_layers: text.num_hidden_layers,
            layer_types,
            hc_count: text.hc_count,
            hc_lowrank: text.hc_lowrank,
            head_dim: text.head_dim,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_key_value_heads,
            vocab_size: text.vocab_size,
            bos_token_id: text.bos_token_id,
            eos_token_id: text.eos_token_id,
            linear_num_key_heads: text.linear_num_key_heads,
            linear_num_value_heads: text.linear_num_value_heads,
            linear_key_head_dim: text.linear_key_head_dim,
            linear_value_head_dim: text.linear_value_head_dim,
            linear_conv_kernel_dim: text.linear_conv_kernel_dim,
            num_experts: text.num_experts,
            num_experts_per_tok: text.num_experts_per_tok,
            moe_intermediate_size: text.moe_intermediate_size,
            shared_expert_intermediate_size: text.shared_expert_intermediate_size,
            ple_layer_ids: text.ple_layer_ids,
            ple_embed_dim: text.ple_embed_dim,
            ple_conv_kernel_size: text.ple_conv_kernel_size,
            ngram_size: text.ngram_size,
            ngram_vocab_size_base: text.ngram_vocab_size_base,
            max_position_embeddings: text.max_position_embeddings,
            partial_rotary_factor: text.partial_rotary_factor,
            rope_theta: text.rope_parameters.rope_theta,
            rms_norm_eps: text.rms_norm_eps,
            quantization_average_bits: quant.bits,
            quantization_head_bits: quant.head_bits,
            quantization_codebook: quant.codebook,
            mtp_num_hidden_layers: text.mtp.num_hidden_layers,
            mtp_layer_types,
            mtp_hybrid: text.mtp.hybrid,
            mtp_bits: quant.mtp_bits,
        })
    }
}

fn invalid<T>(message: String) -> Result<T, Qwen38ConfigError> {
    Err(Qwen38ConfigError::Invalid(message))
}

fn parse_layer_types(raw: &[String]) -> Result<Vec<QwenLayerType>, Qwen38ConfigError> {
    raw.iter()
        .map(|kind| match kind.as_str() {
            "linear_attention" => Ok(QwenLayerType::LinearAttention),
            "full_attention" => Ok(QwenLayerType::FullAttention),
            other => invalid(format!("unsupported layer type {other}")),
        })
        .collect()
}

#[derive(Deserialize)]
struct RawConfig {
    tie_word_embeddings: bool,
    text_config: RawTextConfig,
    quantization_config: RawQuantizationConfig,
}

#[derive(Deserialize)]
struct RawTextConfig {
    model_type: String,
    dtype: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    full_attention_interval: usize,
    hc_count: usize,
    hc_lowrank: usize,
    head_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    vocab_size: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    ngram_vocab_size_base: usize,
    max_position_embeddings: usize,
    partial_rotary_factor: f32,
    rms_norm_eps: f32,
    rope_parameters: RawRopeParameters,
    mtp: RawMtpConfig,
    mtp_use_dedicated_embeddings: bool,
    tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct RawRopeParameters {
    rope_theta: f32,
}

#[derive(Deserialize)]
struct RawMtpConfig {
    hybrid: bool,
    layer_types: Vec<String>,
    num_hidden_layers: usize,
}

#[derive(Deserialize)]
struct RawQuantizationConfig {
    quant_method: String,
    bits: f32,
    head_bits: u8,
    codebook: String,
    mtp_bits: u8,
}
