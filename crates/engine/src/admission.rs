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
    GpuCacheError, INITIAL_FULL_CACHE_CAPACITY, INITIAL_SLIDING_CACHE_CAPACITY,
    MAX_POLICY_CAPACITY, cache_allocation_bytes, planned_capacity, sliding_capacity_needed,
};
use crate::safetensors::TextTensorSelection;
use crate::weights::{WeightError, WeightResidencyPlan, page_size};

const DRIVER_AND_SCRATCH_RESERVE_BYTES: u64 = 1 * 1024 * 1024 * 1024;
const PHYSICAL_HEADROOM_PERCENT: u64 = 20;

#[derive(Debug, Error)]
pub enum AdmissionError {
    #[error("failed to read host memory state: {0}")]
    Host(String),
    #[error("memory estimate overflow")]
    Overflow,
    #[error("KV cache geometry is invalid: {0}")]
    Cache(#[from] GpuCacheError),
    #[error(transparent)]
    Weight(#[from] WeightError),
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
    /// `top`'s OS-reported `unused` amount, used as the primary admission supply.
    /// This is an estimate, not a guarantee about future reclaimability.
    pub available_bytes: u64,
    /// vm_stat's displayed Pages free counter, a free-only supply floor.
    /// Speculative pages have already been subtracted and must not be subtracted
    /// again.
    pub free_bytes: u64,
    pub speculative_bytes: u64,
    pub inactive_bytes: u64,
    pub purgeable_bytes: u64,
    pub file_backed_bytes: u64,
    pub anonymous_bytes: u64,
    pub compressor_bytes: u64,
    pub swap_used_bytes: u64,
    pub physical_memory_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionPlan {
    pub requested_context: usize,
    /// Expected startup demand: packed/copy weight backing, initial KV, and
    /// fixed reserve. This excludes future context-cache growth.
    pub startup_demand_bytes: u64,
    pub estimated_weight_bytes: u64,
    pub selected_layer_pin_bytes: u64,
    pub selected_head_pin_bytes: u64,
    pub pin_layer_trellises: bool,
    pub pin_vocabulary_head: bool,
    pub estimated_kv_bytes: u64,
    pub kv_transition_peak_bytes: u64,
    pub reserve_bytes: u64,
    pub physical_headroom_bytes: u64,
    pub estimated_peak_bytes: u64,
    pub available_bytes: u64,
    pub safe_context_limit: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSnapshotDecision {
    pub snapshot: Option<HostMemorySnapshot>,
    pub warning: Option<String>,
}

pub fn force_load_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

pub fn force_load_enabled_for(value: Option<&str>, requested_by_caller: bool) -> bool {
    requested_by_caller || force_load_enabled(value)
}

/// A forced interactive request can proceed with a warning if OS supply
/// counters cannot be read. Non-forced loading still fails closed.
pub fn host_snapshot_for_load(
    force_load: bool,
    snapshot: Result<HostMemorySnapshot, AdmissionError>,
) -> Result<HostSnapshotDecision, AdmissionError> {
    match snapshot {
        Ok(snapshot) => Ok(HostSnapshotDecision {
            snapshot: Some(snapshot),
            warning: None,
        }),
        Err(error) if force_load => Ok(HostSnapshotDecision {
            snapshot: None,
            warning: Some(error.to_string()),
        }),
        Err(error) => Err(error),
    }
}

pub fn safe_retry_command(context: usize, executable: &str, model_dir: &str) -> Option<String> {
    (context > 0).then(|| {
        format!(
            "KAPLUMBA_CONTEXT_LIMIT={context} {} --model {}",
            shell_quote(executable),
            shell_quote(model_dir)
        )
    })
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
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

/// Apply the admission estimate only when the caller has not explicitly
/// requested a forced interactive load. The estimate remains observable to the
/// caller for warnings even when it cannot reject the load.
pub fn admission_check_for_load(
    force_load: bool,
    plan: &AdmissionPlan,
) -> Result<(), AdmissionError> {
    if force_load {
        Ok(())
    } else {
        plan.check().map(|_| ())
    }
}

/// Read the OS unused estimate plus independent vm_stat page classes and swap.
/// The page classes are diagnostic and deliberately not summed: active and
/// inactive pages may be anonymous, purgeable can overlap other views, and
/// vm_stat's textual free count already excludes speculative pages.
pub fn host_memory_snapshot() -> Result<HostMemorySnapshot, AdmissionError> {
    let vm_stat = output("vm_stat")?;
    let page_size_bytes = parse_vm_page_size(&vm_stat)?;
    let pages = parse_vm_stat_pages(&vm_stat)?;
    let top = output("top -l 1 -n 0")?;
    let available_bytes = parse_top_unused(&top)?;
    let swap = output("sysctl -n vm.swapusage")?;
    let swap_used_bytes = parse_swap_used(&swap)?;
    let physical_memory = output("sysctl -n hw.memsize")?;
    let physical_memory_bytes = parse_physical_memory_bytes(&physical_memory)?;
    if physical_memory_bytes == 0 {
        return Err(AdmissionError::Host("physical memory is zero".into()));
    }
    Ok(HostMemorySnapshot {
        available_bytes,
        free_bytes: pages_bytes(pages.free, page_size_bytes)?,
        speculative_bytes: pages_bytes(pages.speculative, page_size_bytes)?,
        inactive_bytes: pages_bytes(pages.inactive, page_size_bytes)?,
        purgeable_bytes: pages_bytes(pages.purgeable, page_size_bytes)?,
        file_backed_bytes: pages_bytes(pages.file_backed, page_size_bytes)?,
        anonymous_bytes: pages_bytes(pages.anonymous, page_size_bytes)?,
        compressor_bytes: pages_bytes(pages.compressor, page_size_bytes)?,
        swap_used_bytes,
        physical_memory_bytes,
    })
}

/// Build an admission estimate from validated headers without opening any
/// safetensors payload mapping or allocating Metal resources.
pub fn estimate(
    config: &Gemma4Config,
    selection: &TextTensorSelection,
    requested_context: usize,
    available_bytes: u64,
    physical_memory_bytes: u64,
    residency_plan: WeightResidencyPlan,
) -> Result<AdmissionPlan, AdmissionError> {
    if crate::model::prefill_chunk() != crate::model::PREFILL_CHUNK {
        return Err(AdmissionError::Host(format!(
            "memory admission requires the production prefill chunk {}; KAPLUMBA_PREFILL_CHUNK overrides are measurement-only",
            crate::model::PREFILL_CHUNK
        )));
    }
    if physical_memory_bytes == 0 {
        return Err(AdmissionError::Host(
            "physical memory must be greater than zero".into(),
        ));
    }
    let estimated_weight_bytes = estimate_weight_bytes(selection)?;
    let (selected_layer_pin_bytes, selected_head_pin_bytes) =
        estimate_selected_pin_bytes(selection, residency_plan)?;
    let physical_headroom_bytes = physical_memory_bytes
        .checked_mul(PHYSICAL_HEADROOM_PERCENT)
        .and_then(|value| value.checked_add(99))
        .map(|value| value / 100)
        .ok_or(AdmissionError::Overflow)?;
    let reserve_bytes = DRIVER_AND_SCRATCH_RESERVE_BYTES
        .checked_add(physical_headroom_bytes)
        .ok_or(AdmissionError::Overflow)?;
    let kv_bytes = kv_bytes_for_context(config, requested_context)?;
    let initial_kv_bytes = kv_initial_bytes(config, requested_context)?;
    let startup_demand_bytes = estimated_weight_bytes
        .checked_add(initial_kv_bytes)
        .and_then(|bytes| bytes.checked_add(reserve_bytes))
        .ok_or(AdmissionError::Overflow)?;
    let kv_transition_peak_bytes = kv_load_transition_peak(config, requested_context)?;
    let estimated_peak_bytes = estimated_weight_bytes
        .checked_add(kv_transition_peak_bytes)
        .and_then(|value| value.checked_add(reserve_bytes))
        .ok_or(AdmissionError::Overflow)?;
    let safe_context_limit = safe_context_limit(
        config,
        estimated_weight_bytes,
        reserve_bytes,
        available_bytes,
        requested_context,
    )?;
    Ok(AdmissionPlan {
        requested_context,
        startup_demand_bytes,
        estimated_weight_bytes,
        selected_layer_pin_bytes,
        selected_head_pin_bytes,
        pin_layer_trellises: residency_plan.pin_layer_trellises,
        pin_vocabulary_head: residency_plan.pin_vocabulary_head,
        estimated_kv_bytes: kv_bytes,
        kv_transition_peak_bytes,
        reserve_bytes,
        physical_headroom_bytes,
        estimated_peak_bytes,
        available_bytes,
        safe_context_limit,
    })
}

fn estimate_selected_pin_bytes(
    selection: &TextTensorSelection,
    plan: WeightResidencyPlan,
) -> Result<(u64, u64), AdmissionError> {
    crate::weights::selected_pin_page_bytes_by_class(selection, plan).map_err(Into::into)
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
    kv_bytes_for_context_with_sliding_history(config, context, configured_sliding_history(config))
}

fn configured_sliding_history(config: &Gemma4Config) -> bool {
    sliding_history_for_config(config, crate::model::sliding_history_enabled())
}

fn sliding_history_for_config(config: &Gemma4Config, requested: bool) -> bool {
    requested
        && crate::model::sliding_history_shape_supported(
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
}

/// Plan steady KV allocation for an explicit sliding-cache layout. The public
/// context estimator uses the process-selected model mode; this form keeps both
/// layouts directly testable without mutating process environment variables.
pub fn kv_bytes_for_context_with_sliding_history(
    config: &Gemma4Config,
    context: usize,
    sliding_history: bool,
) -> Result<u64, AdmissionError> {
    if context < 64
        || context > DEFAULT_CONTEXT_LIMIT
        || context > MAX_POLICY_CAPACITY
        || context > config.max_position_embeddings
    {
        return Err(AdmissionError::Host(format!(
            "context must be in 64..={DEFAULT_CONTEXT_LIMIT}, got {context}"
        )));
    }
    let initial_full_cache = configured_initial_full_cache()?;
    // Runtime cache growth receives the effective model sequence limit, which
    // is already clamped to the request. A growth rung must not exceed it.
    let max_capacity = config
        .max_position_embeddings
        .min(MAX_POLICY_CAPACITY)
        .min(context);
    let full_capacity =
        planned_capacity(initial_full_cache.min(max_capacity), context, max_capacity)?;
    let mut sliding_capacity = INITIAL_SLIDING_CACHE_CAPACITY.min(max_capacity);
    let window = config.sliding_window;
    // Model::forward grows the ring only up to one window plus one prefill
    // chunk. Keep the steady-state estimate on that same ladder; using the
    // model's larger full-context limit can reserve an unreachable rung.
    let max_sliding_capacity = if sliding_history {
        window.min(max_capacity)
    } else {
        window
            .checked_add(crate::model::PREFILL_CHUNK)
            .ok_or(AdmissionError::Overflow)?
            .min(max_capacity)
    };
    let mut position = 0;
    while position < context {
        let tokens = crate::model::PREFILL_CHUNK.min(context - position);
        let needed = if sliding_history {
            position
                .checked_add(tokens)
                .ok_or(AdmissionError::Overflow)?
                .min(window)
                .max(1)
        } else {
            sliding_capacity_needed(position, tokens, window)?
        };
        sliding_capacity = planned_capacity(sliding_capacity, needed, max_sliding_capacity)?;
        position += tokens;
    }
    kv_bytes_for_capacities(config, full_capacity, sliding_capacity)
}

fn configured_initial_full_cache() -> Result<usize, AdmissionError> {
    Ok(match std::env::var("KAPLUMBA_KV_INITIAL") {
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
        Err(_) => INITIAL_FULL_CACHE_CAPACITY,
    })
}

fn kv_initial_bytes(config: &Gemma4Config, context: usize) -> Result<u64, AdmissionError> {
    let max_capacity = config
        .max_position_embeddings
        .min(MAX_POLICY_CAPACITY)
        .min(context);
    kv_bytes_for_capacities(
        config,
        configured_initial_full_cache()?.min(max_capacity),
        INITIAL_SLIDING_CACHE_CAPACITY.min(max_capacity),
    )
}

fn kv_bytes_for_capacities(
    config: &Gemma4Config,
    full_capacity: usize,
    sliding_capacity: usize,
) -> Result<u64, AdmissionError> {
    config.layer_types.iter().try_fold(0_u64, |total, kind| {
        let capacity = match kind {
            LayerKind::Full => full_capacity,
            LayerKind::Sliding => sliding_capacity,
        };
        let bytes = kv_layer_bytes(config, *kind, capacity)?;
        total
            .checked_add(bytes as u64)
            .ok_or(AdmissionError::Overflow)
    })
}

fn kv_layer_bytes(
    config: &Gemma4Config,
    kind: LayerKind,
    capacity: usize,
) -> Result<u64, AdmissionError> {
    let (heads, head_dim) = match kind {
        LayerKind::Full => (config.num_global_key_value_heads, config.global_head_dim),
        LayerKind::Sliding => (config.num_key_value_heads, config.head_dim),
    };
    let stream_len = heads
        .checked_mul(head_dim)
        .ok_or(AdmissionError::Overflow)?;
    u64::try_from(cache_allocation_bytes(capacity, stream_len)?)
        .map_err(|_| AdmissionError::Overflow)
}

/// Simulate the actual cache replacement order during chunked prefill. Sliding
/// caches grow together at the forward boundary; full caches grow in layer
/// order as each layer executes. At each replacement, the old buffers coexist
/// with the newly allocated generation until migration completes.
fn kv_growth_transition_peak(
    config: &Gemma4Config,
    context: usize,
    sliding_history: bool,
) -> Result<u64, AdmissionError> {
    kv_bytes_for_context_with_sliding_history(config, context, sliding_history)?;
    // Validate context and exact final geometry.
    let max_capacity = config
        .max_position_embeddings
        .min(MAX_POLICY_CAPACITY)
        .min(context);
    let initial_full = configured_initial_full_cache()?.min(max_capacity);
    let max_sliding_capacity = if sliding_history {
        config.sliding_window.min(max_capacity)
    } else {
        config
            .sliding_window
            .checked_add(crate::model::PREFILL_CHUNK)
            .ok_or(AdmissionError::Overflow)?
            .min(max_capacity)
    };
    let mut capacities = Vec::with_capacity(config.layer_types.len());
    let mut live_bytes = 0_u64;
    for kind in &config.layer_types {
        let capacity = match kind {
            LayerKind::Full => initial_full,
            LayerKind::Sliding => INITIAL_SLIDING_CACHE_CAPACITY.min(max_capacity),
        };
        live_bytes = live_bytes
            .checked_add(kv_layer_bytes(config, *kind, capacity)?)
            .ok_or(AdmissionError::Overflow)?;
        capacities.push(capacity);
    }
    let mut peak = live_bytes;
    let mut position = 0;
    while position < context {
        let tokens = crate::model::PREFILL_CHUNK.min(context - position);
        let sliding_needed = if sliding_history {
            position
                .checked_add(tokens)
                .ok_or(AdmissionError::Overflow)?
                .min(config.sliding_window)
                .max(1)
        } else {
            sliding_capacity_needed(position, tokens, config.sliding_window)?
        };
        let current_sliding = capacities
            .iter()
            .zip(&config.layer_types)
            .find_map(|(capacity, kind)| (*kind == LayerKind::Sliding).then_some(*capacity));
        if let Some(current) = current_sliding {
            let target = planned_capacity(current, sliding_needed, max_sliding_capacity)?;
            for (index, kind) in config.layer_types.iter().enumerate() {
                if *kind != LayerKind::Sliding || target == capacities[index] {
                    continue;
                }
                let new_bytes = kv_layer_bytes(config, *kind, target)?;
                peak = peak.max(
                    live_bytes
                        .checked_add(new_bytes)
                        .ok_or(AdmissionError::Overflow)?,
                );
                live_bytes = live_bytes
                    .checked_sub(kv_layer_bytes(config, *kind, capacities[index])?)
                    .and_then(|bytes| bytes.checked_add(new_bytes))
                    .ok_or(AdmissionError::Overflow)?;
                capacities[index] = target;
            }
        }
        for (index, kind) in config.layer_types.iter().enumerate() {
            if *kind != LayerKind::Full {
                continue;
            }
            let needed = position
                .checked_add(tokens)
                .ok_or(AdmissionError::Overflow)?;
            let target = planned_capacity(capacities[index], needed, max_capacity)?;
            if target == capacities[index] {
                continue;
            }
            let new_bytes = kv_layer_bytes(config, *kind, target)?;
            peak = peak.max(
                live_bytes
                    .checked_add(new_bytes)
                    .ok_or(AdmissionError::Overflow)?,
            );
            live_bytes = live_bytes
                .checked_sub(kv_layer_bytes(config, *kind, capacities[index])?)
                .and_then(|bytes| bytes.checked_add(new_bytes))
                .ok_or(AdmissionError::Overflow)?;
            capacities[index] = target;
        }
        position += tokens;
    }
    debug_assert_eq!(
        live_bytes,
        kv_bytes_for_context_with_sliding_history(config, context, sliding_history)?,
        "growth simulation must land on steady KV allocation for context {context}; capacities={capacities:?}"
    );
    Ok(peak)
}

/// Peak KV bytes while replacing the allocation associated with one context
/// state by another. Reset and growth both temporarily retain old and new
/// buffers until the command queue is drained and replacement completes.
pub fn kv_transition_peak_for_contexts(
    config: &Gemma4Config,
    old_context: usize,
    new_context: usize,
) -> Result<u64, AdmissionError> {
    let sliding_history = configured_sliding_history(config);
    kv_bytes_for_context_with_sliding_history(config, old_context, sliding_history)?
        .checked_add(kv_bytes_for_context_with_sliding_history(
            config,
            new_context,
            sliding_history,
        )?)
        .ok_or(AdmissionError::Overflow)
}

fn kv_load_transition_peak(
    config: &Gemma4Config,
    requested_context: usize,
) -> Result<u64, AdmissionError> {
    let sliding_history = configured_sliding_history(config);
    let growth = kv_growth_transition_peak(config, requested_context, sliding_history)?;
    let reset = kv_initial_bytes(config, requested_context)?
        .checked_add(kv_bytes_for_context_with_sliding_history(
            config,
            requested_context,
            sliding_history,
        )?)
        .ok_or(AdmissionError::Overflow)?;
    Ok(growth.max(reset))
}

fn safe_context_limit(
    config: &Gemma4Config,
    weight_bytes: u64,
    reserve_bytes: u64,
    available_bytes: u64,
    max_context: usize,
) -> Result<usize, AdmissionError> {
    let budget = available_bytes.saturating_sub(weight_bytes.saturating_add(reserve_bytes));
    if kv_load_transition_peak(config, 64)? > budget {
        return Ok(0);
    }
    let mut low = 64;
    let mut high = max_context.min(DEFAULT_CONTEXT_LIMIT);
    while low < high {
        let middle = low + (high - low + 1) / 2;
        let fits = kv_load_transition_peak(config, middle)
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

fn parse_physical_memory_bytes(text: &str) -> Result<u64, AdmissionError> {
    let bytes = text
        .trim()
        .parse::<u64>()
        .map_err(|_| AdmissionError::Host("sysctl did not report physical memory".into()))?;
    if bytes == 0 {
        return Err(AdmissionError::Host("physical memory is zero".into()));
    }
    Ok(bytes)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct VmStatPages {
    free: u64,
    speculative: u64,
    inactive: u64,
    purgeable: u64,
    file_backed: u64,
    anonymous: u64,
    compressor: u64,
}

fn parse_vm_stat_pages(text: &str) -> Result<VmStatPages, AdmissionError> {
    Ok(VmStatPages {
        free: parse_vm_pages(text, "Pages free:")?,
        speculative: parse_vm_pages(text, "Pages speculative:")?,
        inactive: parse_vm_pages(text, "Pages inactive:")?,
        purgeable: parse_vm_pages(text, "Pages purgeable:")?,
        file_backed: parse_vm_pages(text, "File-backed pages:")?,
        anonymous: parse_vm_pages(text, "Anonymous pages:")?,
        compressor: parse_vm_pages(text, "Pages occupied by compressor:")?,
    })
}

fn pages_bytes(pages: u64, page_size: u64) -> Result<u64, AdmissionError> {
    pages.checked_mul(page_size).ok_or(AdmissionError::Overflow)
}

fn parse_top_unused(text: &str) -> Result<u64, AdmissionError> {
    let token = text
        .lines()
        .find_map(|line| {
            let (_, memory) = line.split_once("PhysMem:")?;
            let unused = memory.split(',').next_back()?.trim();
            unused
                .strip_suffix('.')
                .unwrap_or(unused)
                .strip_suffix("unused")
                .map(str::trim)
                .and_then(|field| field.split_whitespace().next())
        })
        .ok_or_else(|| AdmissionError::Host("top did not report PhysMem unused".into()))?;
    parse_scaled_bytes(token)
        .ok_or_else(|| AdmissionError::Host("top reported malformed unused memory".into()))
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
    let unit = value.chars().last()?.to_ascii_uppercase();
    let number = &value[..value.len().checked_sub(unit.len_utf8())?];
    let multiplier = match unit {
        'K' => 1024_u128,
        'M' => 1024_u128.pow(2),
        'G' => 1024_u128.pow(3),
        'T' => 1024_u128.pow(4),
        _ => return None,
    };
    let (whole, fraction, scale) = match number.split_once('.') {
        Some((whole, fraction)) if !fraction.is_empty() => {
            let scale = 10_u128.checked_pow(u32::try_from(fraction.len()).ok()?)?;
            (
                whole.parse::<u128>().ok()?,
                fraction.parse::<u128>().ok()?,
                scale,
            )
        }
        Some(_) => return None,
        None => (number.parse::<u128>().ok()?, 0, 1),
    };
    if number.is_empty() || number.starts_with('+') || number.starts_with('-') {
        return None;
    }
    let numerator = whole.checked_mul(scale)?.checked_add(fraction)?;
    let scaled = numerator.checked_mul(multiplier)?;
    let rounded = scaled.checked_add(scale / 2)?.checked_div(scale)?;
    u64::try_from(rounded).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use crate::safetensors::{DType, SafeTensorsIndex, ShardHeader, TensorInfo};

    #[test]
    fn parses_vm_statistics_and_swap_with_units() {
        let vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 10.\nPages inactive: 20.\nPages speculative: 3.\nPages purgeable: 3.\nFile-backed pages: 8.\nAnonymous pages: 12.\nPages occupied by compressor: 4.\n";
        let page = parse_vm_page_size(vm).unwrap();
        let pages = parse_vm_stat_pages(vm).unwrap();
        assert_eq!(pages.free, 10, "vm_stat already removed speculative pages");
        assert_eq!(pages.speculative, 3, "do not subtract this a second time");
        assert_eq!(pages.inactive, 20, "inactive may include anonymous pages");
        assert_eq!(pages.purgeable, 3, "report separately; do not add overlaps");
        assert_eq!(pages.file_backed, 8);
        assert_eq!(pages.anonymous, 12);
        assert_eq!(pages.compressor, 4);
        assert_eq!(pages_bytes(pages.free, page).unwrap(), 10 * 16384);
        assert_eq!(
            parse_top_unused("PhysMem: 20G used (8G wired, 2G compressor), 1.5G unused.\n")
                .unwrap(),
            1_610_612_736,
            "admission supply comes from top's unused field, not a sum of page classes"
        );
        assert_eq!(
            parse_swap_used("total = 6144.00M used = 42.50M free = 1M").unwrap(),
            44_564_480
        );
        assert_eq!(
            parse_swap_used("total = 1G used = 512K free = 0G").unwrap(),
            524_288
        );
        assert_eq!(
            parse_physical_memory_bytes("25769803776\n").unwrap(),
            25_769_803_776
        );
        assert!(parse_physical_memory_bytes("0").is_err());
        assert!(parse_physical_memory_bytes("unknown").is_err());
    }

    #[test]
    fn parses_top_units_exactly_and_rejects_malformed_or_overflowing_values() {
        assert_eq!(parse_scaled_bytes("554M"), Some(580_911_104));
        assert_eq!(parse_scaled_bytes("1.5G"), Some(1_610_612_736));
        assert_eq!(parse_scaled_bytes("2T"), Some(2_199_023_255_552));
        assert_eq!(parse_scaled_bytes("0.5K"), Some(512));
        assert_eq!(parse_scaled_bytes("18446744073709551615T"), None);
        for bad in ["", "1P", "-1G", "+1G", "1.G", ".5G", "1GG", "nanG"] {
            assert_eq!(parse_scaled_bytes(bad), None, "input {bad:?}");
        }
        assert!(parse_top_unused("PhysMem: 20G used, unused.").is_err());
        assert!(parse_top_unused("PhysMem: 20G used, ??? unused.").is_err());
    }

    #[test]
    fn host_counter_failures_only_become_advisory_for_forced_loads() {
        let missing = Err(AdmissionError::Host(
            "vm_stat is missing Pages free:".into(),
        ));
        assert!(host_snapshot_for_load(false, missing).is_err());
        let malformed = Err(AdmissionError::Host(
            "top reported malformed unused memory".into(),
        ));
        let decision = host_snapshot_for_load(true, malformed).unwrap();
        assert!(decision.snapshot.is_none());
        assert_eq!(
            decision.warning.as_deref(),
            Some("failed to read host memory state: top reported malformed unused memory")
        );
    }

    #[test]
    fn diagnostic_force_and_safe_retry_command_are_exact() {
        assert!(force_load_enabled(Some("1")));
        for value in [None, Some("0"), Some("true"), Some("01"), Some("")] {
            assert!(!force_load_enabled(value));
        }
        assert_eq!(
            safe_retry_command(16_384, "/Applications/Kaplumba CLI", "/models/O'Brien model"),
            Some("KAPLUMBA_CONTEXT_LIMIT=16384 '/Applications/Kaplumba CLI' --model '/models/O'\\''Brien model'".into())
        );
        assert_eq!(safe_retry_command(0, "/bin/kaplumba", "/model"), None);
    }

    #[test]
    fn caller_force_load_is_independent_of_environment_value() {
        assert!(force_load_enabled_for(None, true));
        assert!(force_load_enabled_for(Some("0"), true));
        assert!(force_load_enabled_for(Some("1"), false));
        assert!(!force_load_enabled_for(None, false));
        assert!(!force_load_enabled_for(Some("true"), false));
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
        let a = kv_bytes_for_context_with_sliding_history(&config, 2048, false).unwrap();
        let b = kv_bytes_for_context_with_sliding_history(&config, 4096, false).unwrap();
        let c = kv_bytes_for_context_with_sliding_history(&config, 8192, false).unwrap();
        assert_eq!((a, b, c), (50_348_032, 67_133_440, 100_704_256));
        assert!(a <= b && b <= c);
        assert!(
            kv_bytes_for_context_with_sliding_history(&config, DEFAULT_CONTEXT_LIMIT + 1, false)
                .is_err()
        );
        let mut huge = config;
        huge.num_global_key_value_heads = usize::MAX;
        assert!(matches!(
            kv_bytes_for_context_with_sliding_history(&huge, 1024, false),
            Err(AdmissionError::Overflow)
        ));
    }

    #[test]
    fn admission_caps_initial_and_growth_cache_capacity_to_request_context() {
        let mut config = fixture_config();
        let full_stream_len = config.num_global_key_value_heads * config.global_head_dim;
        let sliding_stream_len = config.num_key_value_heads * config.head_dim;

        let small_context = 64;
        let initial_geometry = cache_allocation_bytes(small_context, full_stream_len).unwrap()
            + cache_allocation_bytes(INITIAL_SLIDING_CACHE_CAPACITY, sliding_stream_len).unwrap();
        assert_eq!(
            kv_initial_bytes(&config, small_context).unwrap(),
            initial_geometry as u64,
            "initial allocations cannot exceed the effective sequence bound"
        );
        assert_eq!(
            kv_bytes_for_context_with_sliding_history(&config, small_context, false).unwrap(),
            (cache_allocation_bytes(small_context, full_stream_len).unwrap()
                + cache_allocation_bytes(small_context, sliding_stream_len).unwrap())
                as u64,
            "a short request must not reserve the default 512/1024-position cache rungs"
        );

        config.layer_types = vec![LayerKind::Full];
        let requested_context = DEFAULT_CONTEXT_LIMIT;
        let steady = cache_allocation_bytes(requested_context, full_stream_len).unwrap() as u64;
        assert_eq!(
            kv_bytes_for_context_with_sliding_history(&config, requested_context, false).unwrap(),
            steady,
            "the 1.25x ladder's final rung must clamp at requested_context"
        );
        let sliding_history = configured_sliding_history(&config);
        let growth =
            kv_growth_transition_peak(&config, requested_context, sliding_history).unwrap();
        assert!(
            growth >= steady,
            "replacement overlap must include steady state"
        );
        assert_eq!(
            kv_load_transition_peak(&config, requested_context).unwrap(),
            growth.max(kv_initial_bytes(&config, requested_context).unwrap() + steady),
            "load peak must use the same context-clamped geometry for reset"
        );
        assert!(kv_bytes_for_context(&config, 32).is_err());
    }

    #[test]
    fn admission_selects_history_only_when_requested_and_route_is_supported() {
        let config = fixture_config();
        assert!(sliding_history_for_config(&config, true));
        assert!(!sliding_history_for_config(&config, false));
        let mut unsupported = config;
        unsupported.head_dim = 128;
        assert!(!sliding_history_for_config(&unsupported, true));
    }

    #[test]
    fn sliding_history_admission_matches_the_bounded_physical_ring() {
        let config = fixture_config();
        for context in [64, 1024, 2048, 4096, 8192] {
            let steady = kv_bytes_for_context_with_sliding_history(&config, context, true).unwrap();
            let growth = kv_growth_transition_peak(&config, context, true).unwrap();
            assert!(growth >= steady);
        }
        let baseline = kv_bytes_for_context_with_sliding_history(&config, 8192, false).unwrap();
        let history = kv_bytes_for_context_with_sliding_history(&config, 8192, true).unwrap();
        assert_eq!(baseline - history, 16_781_312);
        assert!(
            kv_growth_transition_peak(&config, 8192, true).unwrap()
                < kv_growth_transition_peak(&config, 8192, false).unwrap()
        );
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
    fn load_transition_simulates_growth_order_and_reset_overlap() {
        let base = fixture_config();
        for layer_types in [
            base.layer_types.clone(),
            vec![LayerKind::Sliding, LayerKind::Full, LayerKind::Sliding],
            vec![LayerKind::Full, LayerKind::Full],
            vec![LayerKind::Sliding, LayerKind::Sliding],
        ] {
            let mut config = base.clone();
            config.layer_types = layer_types;
            let mut prior = 0;
            let sliding_history = configured_sliding_history(&config);
            for context in [64, 1024, 2048, 4096, 8192] {
                let steady = kv_bytes_for_context(&config, context).unwrap();
                let growth = kv_growth_transition_peak(&config, context, sliding_history).unwrap();
                let reset = kv_initial_bytes(&config, context).unwrap() + steady;
                let expected_peak = growth.max(reset);
                assert!(growth >= steady, "growth transient below steady state");
                assert!(reset >= steady, "reset overlap below steady state");
                assert_eq!(
                    kv_load_transition_peak(&config, context).unwrap(),
                    expected_peak
                );
                assert!(expected_peak >= prior, "peak fell at context {context}");
                prior = expected_peak;
            }
        }
    }

    #[test]
    fn admission_reports_largest_context_and_rejects_before_load() {
        let plan = AdmissionPlan {
            requested_context: 8192,
            startup_demand_bytes: 250,
            estimated_weight_bytes: 100,
            selected_layer_pin_bytes: 0,
            selected_head_pin_bytes: 0,
            pin_layer_trellises: true,
            pin_vocabulary_head: true,
            estimated_kv_bytes: 200,
            kv_transition_peak_bytes: 200,
            reserve_bytes: 50,
            physical_headroom_bytes: 25,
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
    fn forced_load_ignores_an_insufficient_estimate_but_normal_load_rejects() {
        let plan = AdmissionPlan {
            requested_context: 20_000,
            startup_demand_bytes: 250,
            estimated_weight_bytes: 100,
            selected_layer_pin_bytes: 0,
            selected_head_pin_bytes: 0,
            pin_layer_trellises: true,
            pin_vocabulary_head: true,
            estimated_kv_bytes: 200,
            kv_transition_peak_bytes: 200,
            reserve_bytes: 50,
            physical_headroom_bytes: 25,
            estimated_peak_bytes: 350,
            available_bytes: 300,
            safe_context_limit: 0,
        };

        assert!(matches!(
            admission_check_for_load(false, &plan),
            Err(AdmissionError::Insufficient {
                requested_context: 20_000,
                ..
            })
        ));
        assert!(admission_check_for_load(true, &plan).is_ok());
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
        let tensor_shards = tensors
            .keys()
            .map(|name| (name.clone(), "model.safetensors".to_string()))
            .collect();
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
            tensor_shards,
            excluded_vision: Vec::new(),
            all_bytes: trellis_bytes + 5120,
            text_bytes: trellis_bytes + 5120,
        };
        let plan = estimate(
            &config,
            &selection,
            DEFAULT_CONTEXT_LIMIT,
            20 * 1024 * 1024 * 1024,
            20 * 1024 * 1024 * 1024,
            WeightResidencyPlan {
                pin_layer_trellises: true,
                pin_vocabulary_head: true,
            },
        )
        .unwrap();
        assert_eq!(plan.requested_context, DEFAULT_CONTEXT_LIMIT);
        assert_eq!(
            plan.startup_demand_bytes,
            plan.estimated_weight_bytes
                + kv_initial_bytes(&config, DEFAULT_CONTEXT_LIMIT).unwrap()
                + plan.reserve_bytes
        );
        assert!(plan.estimated_peak_bytes >= plan.startup_demand_bytes);
        assert_eq!(
            plan.estimated_weight_bytes,
            trellis_bytes as u64 + page_size() as u64 + 1024 + 64
        );
        assert_eq!(
            plan.selected_layer_pin_bytes,
            trellis_bytes as u64 + page_size() as u64
        );
        assert_eq!(plan.selected_head_pin_bytes, 0);
        assert_eq!(
            estimate_selected_pin_bytes(
                &selection,
                WeightResidencyPlan {
                    pin_layer_trellises: false,
                    pin_vocabulary_head: false,
                }
            )
            .unwrap(),
            (0, 0)
        );
        assert_eq!(plan.physical_headroom_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(plan.reserve_bytes, 5 * 1024 * 1024 * 1024);
        assert!(plan.kv_transition_peak_bytes >= plan.estimated_kv_bytes);
        assert!(plan.safe_context_limit >= 4096);
        let denied = estimate(
            &config,
            &selection,
            DEFAULT_CONTEXT_LIMIT,
            2 * 1024 * 1024 * 1024,
            20 * 1024 * 1024 * 1024,
            WeightResidencyPlan {
                pin_layer_trellises: true,
                pin_vocabulary_head: true,
            },
        )
        .unwrap();
        assert_eq!(denied.safe_context_limit, 0);
        assert!(denied.check().is_err());
        assert!(matches!(
            estimate(
                &config,
                &selection,
                DEFAULT_CONTEXT_LIMIT,
                20 * 1024 * 1024 * 1024,
                u64::MAX,
                WeightResidencyPlan {
                    pin_layer_trellises: true,
                    pin_vocabulary_head: true,
                },
            ),
            Err(AdmissionError::Overflow)
        ));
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
            host.physical_memory_bytes,
            WeightResidencyPlan::measured_safe_default(),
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
