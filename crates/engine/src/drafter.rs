//! spec/mtp-40tps T5c: loader for the MTP drafter checkpoint.
//!
//! The drafter (`Gemma4AssistantForCausalLM`) is stored in MLX affine-4bit
//! (`group_size 64, mode affine`), one `model.safetensors` shard. The engine
//! normally converts the target checkpoint's BF16 tensors to FP16 at load
//! (`weights.rs::copy_tensor`); we mirror that here so the affine GEMV kernel
//! always sees FP16 scales/biases and FP16 activations.

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use metal::{Buffer, MTLResourceOptions};

use crate::safetensors::{DType, read_shard_header};

pub struct DrafterTensor {
    pub buffer: Buffer,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

pub struct DrafterWeights {
    pub dir: PathBuf,
    pub tensors: BTreeMap<String, DrafterTensor>,
}

impl DrafterWeights {
    pub fn load(dir: &Path, device: &metal::Device) -> Result<Self, DraftLoadError> {
        DrafterConfig::load(dir)?;
        let shard = read_shard_header(&dir.join("model.safetensors"))
            .map_err(|e| DraftLoadError::Shard(e.to_string()))?;
        let mut f = std::fs::File::open(dir.join("model.safetensors"))
            .map_err(|e| DraftLoadError::Io(e.to_string()))?;
        let mut tensors = BTreeMap::new();
        for (name, info) in &shard.tensors {
            let (start, end) = shard
                .absolute_range(name)
                .ok_or_else(|| DraftLoadError::Range(name.clone()))?;
            let mut bytes = vec![0u8; (end - start) as usize];
            f.seek(SeekFrom::Start(start))
                .map_err(|e| DraftLoadError::Io(e.to_string()))?;
            f.read_exact(&mut bytes)
                .map_err(|e| DraftLoadError::Io(e.to_string()))?;

            let convert = info.dtype == DType::BF16;
            if convert {
                if bytes.len() % 2 != 0 {
                    return Err(DraftLoadError::Range(name.clone()));
                }
                for pair in bytes.chunks_exact_mut(2) {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    let value = half::f16::from_f32(f32::from_bits(u32::from(bits) << 16));
                    pair.copy_from_slice(&value.to_bits().to_le_bytes());
                }
            }

            let buffer = device.new_buffer(
                bytes.len().max(1) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buffer.contents() as *mut u8,
                    bytes.len(),
                );
            }
            tensors.insert(
                name.clone(),
                DrafterTensor {
                    buffer,
                    dtype: if convert { DType::F16 } else { info.dtype },
                    shape: info.shape.clone(),
                },
            );
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            tensors,
        })
    }

    pub fn buffer(&self, name: &str) -> Option<&Buffer> {
        self.tensors.get(name).map(|t| &t.buffer)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }
}

/// The native Gemma 4 assistant contract supported by [`crate::drafter_model`].
///
/// `DrafterModel` currently has fixed layer/head geometry and affine-4bit
/// kernels. Validate the checkpoint config before reading its 264 MB shard or
/// allocating Metal buffers; otherwise a superficially similar assistant can
/// be interpreted with the wrong RoPE, KV layout, or projection dimensions.
#[derive(Clone, Debug, PartialEq)]
pub struct DrafterConfig {
    pub backbone_hidden_size: usize,
    pub hidden_size: usize,
    pub vocabulary_size: usize,
    pub group_size: usize,
}

impl DrafterConfig {
    pub fn load(dir: &Path) -> Result<Self, DraftLoadError> {
        let path = dir.join("config.json");
        let bytes = std::fs::read(&path).map_err(|e| DraftLoadError::Io(e.to_string()))?;
        let value: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| DraftLoadError::Config(e.to_string()))?;
        Self::parse_and_validate(&value)
    }

    fn parse_and_validate(value: &serde_json::Value) -> Result<Self, DraftLoadError> {
        fn check(
            value: &serde_json::Value,
            path: &str,
            expected: serde_json::Value,
        ) -> Result<(), DraftLoadError> {
            if value.pointer(path) == Some(&expected) {
                Ok(())
            } else {
                Err(DraftLoadError::Config(format!(
                    "unsupported native assistant config at {path}: expected {expected}, got {}",
                    value.pointer(path).unwrap_or(&serde_json::Value::Null)
                )))
            }
        }

        for (path, expected) in [
            ("/model_type", serde_json::json!("gemma4_assistant")),
            (
                "/architectures/0",
                serde_json::json!("Gemma4AssistantForCausalLM"),
            ),
            ("/backbone_hidden_size", serde_json::json!(5376)),
            ("/tie_word_embeddings", serde_json::json!(true)),
            ("/use_ordered_embeddings", serde_json::json!(false)),
            ("/text_config/model_type", serde_json::json!("gemma4_text")),
            ("/text_config/hidden_size", serde_json::json!(1024)),
            ("/text_config/vocab_size", serde_json::json!(262144)),
            ("/text_config/num_hidden_layers", serde_json::json!(4)),
            ("/text_config/num_attention_heads", serde_json::json!(32)),
            ("/text_config/num_key_value_heads", serde_json::json!(16)),
            (
                "/text_config/num_global_key_value_heads",
                serde_json::json!(4),
            ),
            ("/text_config/num_kv_shared_layers", serde_json::json!(4)),
            ("/text_config/head_dim", serde_json::json!(256)),
            ("/text_config/global_head_dim", serde_json::json!(512)),
            (
                "/text_config/layer_types",
                serde_json::json!([
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention"
                ]),
            ),
            ("/text_config/sliding_window", serde_json::json!(1024)),
            (
                "/text_config/hidden_activation",
                serde_json::json!("gelu_pytorch_tanh"),
            ),
            ("/text_config/intermediate_size", serde_json::json!(8192)),
            ("/text_config/rms_norm_eps", serde_json::json!(1e-6)),
            ("/text_config/tie_word_embeddings", serde_json::json!(true)),
            (
                "/text_config/rope_parameters/sliding_attention/rope_theta",
                serde_json::json!(10000.0),
            ),
            (
                "/text_config/rope_parameters/full_attention/rope_theta",
                serde_json::json!(1000000.0),
            ),
            (
                "/text_config/rope_parameters/full_attention/partial_rotary_factor",
                serde_json::json!(0.25),
            ),
            (
                "/text_config/rope_parameters/full_attention/rope_type",
                serde_json::json!("proportional"),
            ),
        ] {
            check(value, path, expected)?;
        }

        for path in ["/quantization", "/quantization_config"] {
            for (field, expected) in [
                ("bits", serde_json::json!(4)),
                ("group_size", serde_json::json!(64)),
                ("mode", serde_json::json!("affine")),
            ] {
                check(value, &format!("{path}/{field}"), expected)?;
            }
        }

        Ok(Self {
            backbone_hidden_size: 5376,
            hidden_size: 1024,
            vocabulary_size: 262144,
            group_size: 64,
        })
    }
}

#[derive(Debug, thiserror::Error)]
pub enum DraftLoadError {
    #[error("shard header: {0}")]
    Shard(String),
    #[error("io: {0}")]
    Io(String),
    #[error("tensor range: {0}")]
    Range(String),
    #[error("assistant config: {0}")]
    Config(String),
}

#[cfg(test)]
mod config_tests {
    use super::DrafterConfig;
    use serde_json::{Value, json};
    use std::path::PathBuf;

    fn supported_config() -> Value {
        json!({
            "architectures": ["Gemma4AssistantForCausalLM"],
            "model_type": "gemma4_assistant",
            "backbone_hidden_size": 5376,
            "tie_word_embeddings": true,
            "use_ordered_embeddings": false,
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
            "text_config": {
                "model_type": "gemma4_text",
                "hidden_size": 1024,
                "vocab_size": 262144,
                "num_hidden_layers": 4,
                "num_attention_heads": 32,
                "num_key_value_heads": 16,
                "num_global_key_value_heads": 4,
                "num_kv_shared_layers": 4,
                "head_dim": 256,
                "global_head_dim": 512,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "sliding_window": 1024,
                "hidden_activation": "gelu_pytorch_tanh",
                "intermediate_size": 8192,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": true,
                "rope_parameters": {
                    "sliding_attention": {"rope_theta": 10000.0},
                    "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}
                }
            }
        })
    }

    #[test]
    fn accepts_the_native_gemma4_assistant_contract() {
        let config = DrafterConfig::parse_and_validate(&supported_config()).unwrap();
        assert_eq!(config.backbone_hidden_size, 5376);
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.vocabulary_size, 262144);
        assert_eq!(config.group_size, 64);
    }

    #[test]
    fn rejects_each_unsupported_architecture_boundary() {
        let mutations = [
            ("/model_type", json!("other_assistant")),
            ("/architectures/0", json!("OtherForCausalLM")),
            ("/backbone_hidden_size", json!(4096)),
            ("/tie_word_embeddings", json!(false)),
            ("/use_ordered_embeddings", json!(true)),
            ("/text_config/hidden_size", json!(2048)),
            ("/text_config/vocab_size", json!(32000)),
            ("/text_config/num_hidden_layers", json!(3)),
            ("/text_config/num_attention_heads", json!(16)),
            ("/text_config/num_key_value_heads", json!(8)),
            ("/text_config/num_global_key_value_heads", json!(2)),
            ("/text_config/num_kv_shared_layers", json!(0)),
            ("/text_config/head_dim", json!(128)),
            ("/text_config/global_head_dim", json!(256)),
            (
                "/text_config/layer_types",
                json!([
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "sliding_attention"
                ]),
            ),
            ("/text_config/sliding_window", json!(2048)),
            ("/text_config/hidden_activation", json!("silu")),
            ("/text_config/intermediate_size", json!(4096)),
            ("/text_config/rms_norm_eps", json!(1e-5)),
            ("/text_config/tie_word_embeddings", json!(false)),
            (
                "/text_config/rope_parameters/full_attention/partial_rotary_factor",
                json!(1.0),
            ),
            ("/quantization/bits", json!(8)),
            ("/quantization/group_size", json!(128)),
            ("/quantization/mode", json!("symmetric")),
            ("/quantization_config/bits", json!(8)),
            ("/quantization_config/group_size", json!(128)),
            ("/quantization_config/mode", json!("symmetric")),
        ];

        for (path, replacement) in mutations {
            let mut config = supported_config();
            *config.pointer_mut(path).expect("mutation pointer") = replacement;
            let error = DrafterConfig::parse_and_validate(&config).unwrap_err();
            assert!(error.to_string().contains(path), "{path}: {error}");
        }
    }

    #[test]
    fn rejects_missing_native_fields() {
        let mut config = supported_config();
        config.as_object_mut().unwrap().remove("quantization");
        assert!(
            DrafterConfig::parse_and_validate(&config)
                .unwrap_err()
                .to_string()
                .contains("/quantization/bits")
        );
    }

    #[test]
    #[ignore = "requires the installed Gemma 4 assistant config"]
    fn installed_assistant_config_matches_native_contract() {
        let dir = std::env::var_os("KAPLUMBA_DRAFTER_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(
                    "/Users/zayaantaha/.omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit",
                )
            });
        let config = DrafterConfig::load(&dir).expect("required native assistant config");
        assert_eq!(config.backbone_hidden_size, 5376);
        assert_eq!(config.hidden_size, 1024);
        assert_eq!(config.vocabulary_size, 262144);
        assert_eq!(config.group_size, 64);
    }
}
