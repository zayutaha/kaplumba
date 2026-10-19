//! Pre-load memory admission for model checkpoints.
//!
//! The estimate treats every mapped packed trellis page as physically needed
//! because the loader pins that hot set. It adds exact KV allocation geometry,
//! a fixed driver/scratch allowance, and a system reserve before allowing any
//! model payload to be mapped.

use std::process::Command;

use thiserror::Error;

use crate::config::{Gemma4Config, LayerKind};
use crate::generate::DEFAULT_CONTEXT_LIMIT;
use crate::gpu_cache::{
    GpuCacheError, MAX_POLICY_CAPACITY, planned_capacity, sliding_capacity_needed,
};
use crate::safetensors::TextTensorSelection;
use crate::weights::page_size;

const INITIAL_SLIDING_CACHE: usize = 2;
const DRIVER_AND_SCRATCH_RESERVE_BYTES: u64 = 1 * 1024 * 1024 * 1024;
const SYSTEM_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum AdmissionError {
    #[error("failed to read host memory state: {0}")]
    Host(String),
    #[error("memory estimate overflow")]
    Overflow,
    #[error("KV cache geometry is invalid: {0}")]
    Cache(#[from] GpuCacheError),
    #[error(
        "model load rejected before payload mapping: requested context {requested_context}; estimated peak {estimated_peak_bytes} bytes; available reclaimable supply {available_bytes} bytes; reserves {reserve_bytes} bytes; largest admitted context is {safe_context_limit} tokens"
    )]
    Insufficient {
        requested_context: usize,
        estimated_peak_bytes: u64,
        available_bytes: u64,
        reserve_bytes: u64,
        safe_context_limit: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemorySnapshot {
    pub available_bytes: u64,
    pub swap_used_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionPlan {
    pub requested_context: usize,
    pub estimated_weight_bytes: u64,
    pub estimated_kv_bytes: u64,
    pub reserve_bytes: u64,
    pub estimated_peak_bytes: u64,
    pub available_bytes: u64,
    pub safe_context_limit: usize,
}

impl AdmissionPlan {
    pub fn check(self) -> Result<Self, AdmissionError> {
        if self.estimated_peak_bytes > self.available_bytes {
            return Err(AdmissionError::Insufficient {
                requested_context: self.requested_context,
                estimated_peak_bytes: self.estimated_peak_bytes,
                available_bytes: self.available_bytes,
                reserve_bytes: self.reserve_bytes,
                safe_context_limit: self.safe_context_limit,
            });
        }
        Ok(self)
    }
}

/// Read available clean/reclaimable supply and current swap from macOS tools.
/// Active, wired, and compressor pages are excluded from available supply.
pub fn host_memory_snapshot() -> Result<HostMemorySnapshot, AdmissionError> {
    let vm_stat = output("vm_stat")?;
    let page_size_bytes = parse_vm_page_size(&vm_stat)?;
    let available_pages = ["Pages free:", "Pages inactive:", "Pages purgeable:"]
        .into_iter()
        .try_fold(0_u64, |sum, label| {
            sum.checked_add(parse_vm_pages(&vm_stat, label)?)
                .ok_or(AdmissionError::Overflow)
        })?;
    let available_bytes = available_pages
        .checked_mul(page_size_bytes)
        .ok_or(AdmissionError::Overflow)?;
    let swap = output("sysctl -n vm.swapusage")?;
    let swap_used_bytes = parse_swap_used(&swap)?;
    Ok(HostMemorySnapshot {
        available_bytes,
        swap_used_bytes,
    })
}

/// Build an admission estimate from validated headers without opening any
/// safetensors payload mapping or allocating Metal resources.
pub fn estimate(
    config: &Gemma4Config,
    selection: &TextTensorSelection,
    requested_context: usize,
    available_bytes: u64,
) -> Result<AdmissionPlan, AdmissionError> {
    if crate::model::prefill_chunk() != crate::model::PREFILL_CHUNK {
        return Err(AdmissionError::Host(format!(
            "memory admission requires the production prefill chunk {}; KAPLUMBA_PREFILL_CHUNK overrides are measurement-only",
            crate::model::PREFILL_CHUNK
        )));
    }
    let estimated_weight_bytes = estimate_weight_bytes(selection)?;
    let reserve_bytes = DRIVER_AND_SCRATCH_RESERVE_BYTES
        .checked_add(SYSTEM_RESERVE_BYTES)
        .ok_or(AdmissionError::Overflow)?;
    let kv_bytes = kv_bytes_for_context(config, requested_context)?;
    let estimated_peak_bytes = estimated_weight_bytes
        .checked_add(kv_bytes)
        .and_then(|value| value.checked_add(reserve_bytes))
        .ok_or(AdmissionError::Overflow)?;
    let safe_context_limit = safe_context_limit(
        config,
        estimated_weight_bytes,
        reserve_bytes,
        available_bytes,
    )?;
    Ok(AdmissionPlan {
        requested_context,
        estimated_weight_bytes,
        estimated_kv_bytes: kv_bytes,
        reserve_bytes,
        estimated_peak_bytes,
        available_bytes,
        safe_context_limit,
    })
}

fn estimate_weight_bytes(selection: &TextTensorSelection) -> Result<u64, AdmissionError> {
    let mut trellis_payload = 0_u64;
    let mut trellis_count = 0_u64;
    let mut arena_payload = 0_u64;
    let mut arena_count = 0_u64;
    for tensor in selection.tensors.values() {
        if tensor.name == "model.language_model.embed_tokens.weight" {
            continue;
        }
        if tensor.name.ends_with(".trellis") {
            trellis_payload = trellis_payload
                .checked_add(tensor.byte_len())
                .ok_or(AdmissionError::Overflow)?;
            trellis_count = trellis_count
                .checked_add(1)
                .ok_or(AdmissionError::Overflow)?;
        } else {
            arena_payload = arena_payload
                .checked_add(tensor.byte_len())
                .ok_or(AdmissionError::Overflow)?;
            arena_count = arena_count.checked_add(1).ok_or(AdmissionError::Overflow)?;
        }
    }
    // One extra page per trellis is a conservative upper bound both for mmap
    // outward rounding and for Metal resource page granularity if
    // KAPLUMBA_RESIDENT_WEIGHTS copies those tensors instead. The arena adds one
    // 64-byte alignment gap per copied non-trellis tensor.
    let page_allowance = trellis_count
        .checked_mul(page_size() as u64)
        .ok_or(AdmissionError::Overflow)?;
    let alignment_allowance = arena_count
        .checked_mul(64)
        .ok_or(AdmissionError::Overflow)?;
    trellis_payload
        .checked_add(page_allowance)
        .and_then(|bytes| bytes.checked_add(arena_payload))
        .and_then(|bytes| bytes.checked_add(alignment_allowance))
        .ok_or(AdmissionError::Overflow)
}

pub fn kv_bytes_for_context(config: &Gemma4Config, context: usize) -> Result<u64, AdmissionError> {
    if context < 64
        || context > DEFAULT_CONTEXT_LIMIT
        || context > MAX_POLICY_CAPACITY
        || context > config.max_position_embeddings
    {
        return Err(AdmissionError::Host(format!(
            "context must be in 64..={DEFAULT_CONTEXT_LIMIT}, got {context}"
        )));
    }
    let initial_full_cache = match std::env::var("KAPLUMBA_KV_INITIAL") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(value) if value >= 64 => value,
            Ok(value) => {
                return Err(AdmissionError::Host(format!(
                    "KAPLUMBA_KV_INITIAL is {value}; minimum is 64"
                )));
            }
            Err(_) => {
                return Err(AdmissionError::Host(format!(
                    "KAPLUMBA_KV_INITIAL is {raw:?}, which is not a position count"
                )));
            }
        },
        Err(_) => 512,
    };
    let full_capacity = planned_capacity(context.min(initial_full_cache), context, context)?;
    let mut sliding_capacity = INITIAL_SLIDING_CACHE;
    let window = config.sliding_window;
    let mut position = 0;
    while position < context {
        let tokens = crate::model::PREFILL_CHUNK.min(context - position);
        let needed = sliding_capacity_needed(position, tokens, window)?;
        sliding_capacity = planned_capacity(sliding_capacity, needed, context)?;
        position += tokens;
    }
    config.layer_types.iter().try_fold(0_u64, |total, kind| {
        let (capacity, heads, head_dim) = match kind {
            LayerKind::Full => (
                full_capacity,
                config.num_global_key_value_heads,
                config.global_head_dim,
            ),
            LayerKind::Sliding => (
                sliding_capacity,
                config.num_key_value_heads,
                config.head_dim,
            ),
        };
        let stream_len = heads
            .checked_mul(head_dim)
            .ok_or(AdmissionError::Overflow)?;
        let bytes_per_slot = stream_len
            .checked_mul(4)
            .and_then(|bytes| bytes.checked_add(4))
            .ok_or(AdmissionError::Overflow)?;
        let bytes = capacity
            .checked_mul(bytes_per_slot)
            .and_then(|value| u64::try_from(value).ok())
            .ok_or(AdmissionError::Overflow)?;
        total
            .checked_add(bytes as u64)
            .ok_or(AdmissionError::Overflow)
    })
}

/// Peak KV bytes while replacing the allocation associated with one context
/// state by another. Reset and growth both temporarily retain old and new
/// buffers until the command queue is drained and replacement completes.
pub fn kv_transition_peak_for_contexts(
    config: &Gemma4Config,
    old_context: usize,
    new_context: usize,
) -> Result<u64, AdmissionError> {
    kv_bytes_for_context(config, old_context)?
        .checked_add(kv_bytes_for_context(config, new_context)?)
        .ok_or(AdmissionError::Overflow)
}

fn safe_context_limit(
    config: &Gemma4Config,
    weight_bytes: u64,
    reserve_bytes: u64,
    available_bytes: u64,
) -> Result<usize, AdmissionError> {
    let budget = available_bytes.saturating_sub(weight_bytes.saturating_add(reserve_bytes));
    if kv_bytes_for_context(config, 64)? > budget {
        return Ok(0);
    }
    let mut low = 64;
    let mut high = DEFAULT_CONTEXT_LIMIT;
    while low < high {
        let middle = low + (high - low + 1) / 2;
        let fits = kv_bytes_for_context(config, middle)
            .map(|bytes| bytes <= budget)
            .unwrap_or(false);
        if fits {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}

fn output(command: &str) -> Result<String, AdmissionError> {
    let mut parts = command.split_whitespace();
    let program = parts.next().expect("non-empty command");
    let output = Command::new(program)
        .args(parts)
        .output()
        .map_err(|error| AdmissionError::Host(format!("{command}: {error}")))?;
    if !output.status.success() {
        return Err(AdmissionError::Host(format!(
            "{command}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn parse_vm_page_size(text: &str) -> Result<u64, AdmissionError> {
    let raw: u64 = text
        .lines()
        .next()
        .and_then(|line| line.split_once("page size of "))
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| AdmissionError::Host("vm_stat did not report a page size".into()))?;
    if raw == 0 || !raw.is_power_of_two() {
        return Err(AdmissionError::Host(format!("invalid page size {raw}")));
    }
    Ok(raw)
}

fn parse_vm_pages(text: &str, label: &str) -> Result<u64, AdmissionError> {
    text.lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix(label)
                .map(|value| value.trim().trim_end_matches('.'))
        })
        .and_then(|value| value.parse().ok())
        .ok_or_else(|| AdmissionError::Host(format!("vm_stat is missing {label}")))
}

fn parse_swap_used(text: &str) -> Result<u64, AdmissionError> {
    let mib = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .windows(3)
        .find(|items| items[0] == "used" && items[1] == "=")
        .and_then(|items| parse_scaled_bytes(items[2]))
        .ok_or_else(|| AdmissionError::Host("sysctl did not report used swap".into()))?;
    Ok(mib)
}

fn parse_scaled_bytes(value: &str) -> Option<u64> {
    let (number, unit) = value.split_at(value.len().checked_sub(1)?);
    let multiplier = match unit.to_ascii_uppercase().as_str() {
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        "G" => 1024.0 * 1024.0 * 1024.0,
        "T" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => return None,
    };
    let amount: f64 = number.parse().ok()?;
    if !amount.is_finite() || amount < 0.0 {
        return None;
    }
    let bytes = amount * multiplier;
    (bytes <= u64::MAX as f64).then_some(bytes.round() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::safetensors::{DType, SafeTensorsIndex, ShardHeader, TensorInfo};

    #[test]
    fn parses_vm_statistics_and_swap_with_units() {
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 10.\nPages inactive: 20.\nPages purgeable: 3.\n";
        let page = parse_vm_page_size(vm).unwrap();
        let supply = ["Pages free:", "Pages inactive:", "Pages purgeable:"]
            .into_iter()
            .map(|label| parse_vm_pages(vm, label).unwrap())
            .sum::<u64>()
            * page;
        assert_eq!(supply, 33 * 16384);
        assert_eq!(
            parse_swap_used("total = 6144.00M used = 42.50M free = 1M").unwrap(),
            44_564_480
        );
        assert_eq!(
            parse_swap_used("total = 1G used = 512K free = 0G").unwrap(),
            524_288
        );
    }

    #[test]
    fn rejects_missing_or_invalid_memory_fields() {
        assert!(parse_vm_page_size("page size missing").is_err());
        assert!(parse_vm_pages("Pages free: invalid", "Pages free:").is_err());
        assert!(parse_swap_used("swap unknown").is_err());
        assert_eq!(parse_scaled_bytes("1P"), None);
    }

    #[test]
    fn context_kv_estimate_is_monotonic_and_overflow_checked() {
        let config = fixture_config();
        let a = kv_bytes_for_context(&config, 2048).unwrap();
        let b = kv_bytes_for_context(&config, 4096).unwrap();
        let c = kv_bytes_for_context(&config, 8192).unwrap();
        assert_eq!((a, b, c), (50_348_032, 69_116_388, 102_687_204));
        assert!(a <= b && b <= c);
        assert!(kv_bytes_for_context(&config, DEFAULT_CONTEXT_LIMIT + 1).is_err());
        let mut huge = config;
        huge.num_global_key_value_heads = usize::MAX;
        assert!(matches!(
            kv_bytes_for_context(&huge, 1024),
            Err(AdmissionError::Overflow)
        ));
    }

    #[test]
    fn cache_transition_peak_charges_both_buffer_generations() {
        let config = fixture_config();
        let old = kv_bytes_for_context(&config, 2048).unwrap();
        let new = kv_bytes_for_context(&config, 4096).unwrap();
        assert_eq!(
            kv_transition_peak_for_contexts(&config, 2048, 4096).unwrap(),
            old + new
        );
        assert_eq!(
            kv_transition_peak_for_contexts(&config, 4096, 2048).unwrap(),
            old + new,
            "reset must charge the grown buffers until the baseline replacement lands"
        );
        assert!(kv_transition_peak_for_contexts(&config, 32, 4096).is_err());
    }

    #[test]
    fn admission_reports_largest_context_and_rejects_before_load() {
        let plan = AdmissionPlan {
            requested_context: 8192,
            estimated_weight_bytes: 100,
            estimated_kv_bytes: 200,
            reserve_bytes: 50,
            estimated_peak_bytes: 350,
            available_bytes: 300,
            safe_context_limit: 4096,
        };
        assert!(matches!(
            plan.check(),
            Err(AdmissionError::Insufficient {
                safe_context_limit: 4096,
                ..
            })
        ));
        assert!(matches!(
            AdmissionPlan {
                available_bytes: 350,
                ..plan
            }
            .check(),
            Ok(_)
        ));
    }

    #[test]
    fn estimate_counts_pinned_trellis_and_arena_but_skips_embedding() {
        let config = fixture_config();
        let trellis_bytes = 1024 * 1024 * 1024;
        let mut tensors = BTreeMap::new();
        for (name, start, end) in [
            ("model.language_model.embed_tokens.weight", 0, 4096),
            ("model.layers.0.q_proj.trellis", 4096, 4096 + trellis_bytes),
            (
                "model.layers.0.q_proj.suh",
                4096 + trellis_bytes,
                4096 + trellis_bytes + 1024,
            ),
        ] {
            tensors.insert(
                name.to_string(),
                TensorInfo {
                    name: name.to_string(),
                    dtype: DType::U8,
                    shape: vec![(end - start) as usize],
                    start,
                    end,
                },
            );
        }
        let selection = TextTensorSelection {
            index: SafeTensorsIndex {
                metadata: BTreeMap::new(),
                weight_map: BTreeMap::new(),
            },
            shards: BTreeMap::from([(
                "model.safetensors".to_string(),
                ShardHeader {
                    path: "model.safetensors".into(),
                    file_size: trellis_bytes + 8192,
                    header_len: 0,
                    tensors: tensors.clone(),
                },
            )]),
            tensors,
            tensor_shards: BTreeMap::new(),
            excluded_vision: Vec::new(),
            all_bytes: trellis_bytes + 5120,
            text_bytes: trellis_bytes + 5120,
        };
        let plan = estimate(&config, &selection, 4096, 20 * 1024 * 1024 * 1024).unwrap();
        assert_eq!(
            plan.estimated_weight_bytes,
            trellis_bytes as u64 + page_size() as u64 + 1024 + 64
        );
        assert_eq!(plan.reserve_bytes, 3 * 1024 * 1024 * 1024);
        assert!(plan.safe_context_limit >= 4096);
        let denied = estimate(&config, &selection, 4096, 2 * 1024 * 1024 * 1024).unwrap();
        assert_eq!(denied.safe_context_limit, 0);
        assert!(denied.check().is_err());
    }

    #[test]
    #[ignore = "requires KAPLUMBA_TEST_MODEL; header inspection only"]
    fn reports_installed_checkpoint_admission_estimate() {
        let model_dir = std::path::PathBuf::from(
            std::env::var("KAPLUMBA_TEST_MODEL").expect("set KAPLUMBA_TEST_MODEL"),
        );
        let metadata = crate::safetensors::inspect_model_dir(&model_dir).unwrap();
        let host = host_memory_snapshot().unwrap();
        let context = std::env::var("KAPLUMBA_TEST_CONTEXT_LIMIT")
            .ok()
            .map(|raw| raw.parse::<usize>().unwrap())
            .unwrap_or(DEFAULT_CONTEXT_LIMIT);
        let plan = estimate(
            &metadata.config,
            &metadata.selection,
            context,
            host.available_bytes,
        )
        .unwrap();
        eprintln!("host={host:?} plan={plan:?}");
        assert!(plan.estimated_weight_bytes > 10_000_000_000);
    }

    fn fixture_config() -> Gemma4Config {
        Gemma4Config {
            model_type: "gemma4".into(),
            text_model_type: "gemma4_text".into(),
            dtype: "bfloat16".into(),
            hidden_size: 5376,
            intermediate_size: 21504,
            vocab_size: 262144,
            num_hidden_layers: 2,
            num_attention_heads: 32,
            num_key_value_heads: 16,
            num_global_key_value_heads: 4,
            head_dim: 256,
            global_head_dim: 512,
            sliding_window: 1024,
            max_position_embeddings: DEFAULT_CONTEXT_LIMIT,
            rms_norm_eps: 1e-6,
            final_logit_softcapping: 30.0,
            hidden_activation: "gelu_pytorch_tanh".into(),
            attention_bias: false,
            attention_k_eq_v: true,
            enable_moe_block: false,
            use_cache: true,
            tie_word_embeddings: false,
            hidden_size_per_layer_input: 5376,
            vocab_size_per_layer_input: 262144,
            layer_types: vec![LayerKind::Full, LayerKind::Sliding],
            rope: crate::config::RopeConfig {
                sliding: crate::config::RopeLayerConfig {
                    rope_type: "default".into(),
                    theta: 1_000_000.0,
                    partial_rotary_factor: None,
                },
                full: crate::config::RopeLayerConfig {
                    rope_type: "proportional".into(),
                    theta: 1_000_000.0,
                    partial_rotary_factor: Some(1.0),
                },
            },
            bos_token_id: Some(2),
            eos_token_id: Some(1),
            pad_token_id: None,
            image_token_id: None,
            audio_token_id: None,
            video_token_id: None,
            quantization: Default::default(),
        }
    }
}
