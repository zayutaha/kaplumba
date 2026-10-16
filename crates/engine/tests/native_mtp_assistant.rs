//! Native Gemma assistant forward against frozen MLX oracle fixtures.
//!
//! This test deliberately keeps the fixture's raw `[position][kv_head][dim]`
//! layout. Run explicitly through `scripts/gpuq try --` after the assistant
//! model is available and the GPU memory gate permits a Metal load.

use std::ffi::c_void;
use std::mem::size_of_val;
use std::path::{Path, PathBuf};

use kaplumba_engine::drafter::DrafterWeights;
use kaplumba_engine::drafter_model::{DrafterModel, DrafterSharedKv, KvSlice};
use kaplumba_engine::gpu_cache::{GpuKvView, SharedKvViews};
use metal::{Buffer, Device, MTLResourceOptions};
use serde_json::Value;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../spec/native-mtp-decode-30pct/evidence/native-assistant")
}

fn read_u16(dir: &Path, name: &str) -> Vec<u16> {
    let bytes = std::fs::read(dir.join(name)).expect("required native assistant fixture");
    assert_eq!(bytes.len() % 2, 0, "odd f16 fixture size: {name}");
    bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

fn buffer<T>(device: &Device, values: &[T]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr() as *const c_void,
        size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn positions(case: &Value, key: &str) -> Vec<u32> {
    case[key]
        .as_array()
        .expect("position list")
        .iter()
        .map(|value| value.as_u64().expect("u32 position") as u32)
        .collect()
}

fn make_view(
    device: &Device,
    keys: Vec<u16>,
    values: Vec<u16>,
    positions: &[u32],
    kv_heads: usize,
    head_dim: usize,
    valid_end: usize,
) -> GpuKvView {
    let key_count = positions.len();
    GpuKvView {
        keys: buffer(device, &keys),
        values: buffer(device, &values),
        positions: buffer(device, positions),
        capacity: key_count,
        key_count,
        kv_heads,
        head_dim,
        valid_end,
        oldest_position: positions.first().copied().unwrap_or(0) as usize,
        generation: 0,
    }
}

fn max_abs_f16(left: &[u16], right: &[u16]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(&a, &b)| (half::f16::from_bits(a).to_f32() - half::f16::from_bits(b).to_f32()).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[ignore = "requires the installed Gemma MTP assistant and Metal GPU"]
fn encoded_assistant_matches_early_and_wrapped_oracle() {
    let dir = fixture_dir();
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(dir.join("manifest.json")).expect("required fixture manifest"),
    )
    .expect("valid fixture manifest");
    let model_dir = std::env::var_os("KAPLUMBA_DRAFTER_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME"))
                .join(".omlx/models/mlx-community/gemma-4-31B-it-qat-assistant-4bit")
        });
    assert!(
        model_dir.join("model.safetensors").exists(),
        "required assistant weights missing at {}",
        model_dir.display()
    );
    let device = Device::system_default().expect("Metal device");
    let weights = DrafterWeights::load(&model_dir, &device).expect("assistant weights");
    let drafter = DrafterModel::new(weights).expect("assistant model");

    let cases = manifest["cases"].as_array().expect("fixture cases");
    assert_eq!(cases.len(), 2, "both early and wrapped cases are required");
    for case in cases {
        let name = case["name"].as_str().expect("fixture name");
        let valid_end = case["kv_valid_len"].as_u64().expect("valid KV end") as usize;
        let position = case["position"].as_u64().expect("query position") as usize;
        let sliding_positions = positions(case, "sliding_positions");
        let full_positions = positions(case, "full_positions");
        let sliding_len = sliding_positions.len();
        let full_len = full_positions.len();

        // The frozen arrays already use engine layout [position][head][dim].
        let sliding_keys = read_u16(&dir, &format!("{name}_sliding_keys.f16"));
        let sliding_values = read_u16(&dir, &format!("{name}_sliding_values.f16"));
        let full_keys = read_u16(&dir, &format!("{name}_full_keys.f16"));
        let full_values = read_u16(&dir, &format!("{name}_full_values.f16"));
        let host_shared = DrafterSharedKv {
            sliding: KvSlice {
                keys: sliding_keys.clone(),
                values: sliding_values.clone(),
                kv_heads: 16,
                head_dim: 256,
                len: sliding_len,
                positions: sliding_positions.clone(),
            },
            full: KvSlice {
                keys: full_keys.clone(),
                values: full_values.clone(),
                kv_heads: 4,
                head_dim: 512,
                len: full_len,
                positions: full_positions.clone(),
            },
        };
        let shared = SharedKvViews {
            sliding_layer: 0,
            full_layer: 1,
            sliding: make_view(
                &device,
                sliding_keys,
                sliding_values,
                &sliding_positions,
                16,
                256,
                valid_end,
            ),
            full: make_view(
                &device,
                full_keys,
                full_values,
                &full_positions,
                4,
                512,
                valid_end,
            ),
        };

        let embedding_scale = case["target_embedding_scale"]
            .as_f64()
            .expect("target embedding scale") as f32;
        let target_embedding = read_u16(&dir, &format!("{name}_target_embedding.f16"))
            .into_iter()
            .map(|bits| {
                let scaled = half::f16::from_bits(bits).to_f32() * embedding_scale;
                half::f16::from_f32(scaled).to_bits()
            })
            .collect::<Vec<_>>();
        let target_hidden_rows = read_u16(&dir, &format!("{name}_target_hidden_rows.f16"));
        let hidden_size = 5376;
        assert_eq!(target_embedding.len(), hidden_size);
        assert_eq!(target_hidden_rows.len(), 3 * hidden_size);
        let mut input = Vec::with_capacity(2 * hidden_size);
        input.extend_from_slice(&target_embedding);
        input.extend_from_slice(&target_hidden_rows[2 * hidden_size..]);

        let (gpu_step, gpu_logits) = drafter
            .forward_gpu(&input, &shared, position)
            .expect("encoded assistant forward");
        let host_step = drafter
            .forward(&input, &host_shared, position)
            .expect("host assistant forward");
        let host_logits = drafter
            .logits(&host_step.hidden)
            .expect("host assistant logits");
        let expected_hidden = read_u16(&dir, &format!("{name}_expected_hidden.f16"));
        let expected_projection = read_u16(&dir, &format!("{name}_expected_post_projection.f16"));
        let expected_logits = read_u16(&dir, &format!("{name}_expected_logits.f16"));

        let gpu_hidden_error = max_abs_f16(&gpu_step.hidden, &expected_hidden);
        let gpu_projection_error = max_abs_f16(&gpu_step.last_hidden, &expected_projection);
        let gpu_logits_error = max_abs_f16(&gpu_logits, &expected_logits);
        let host_hidden_error = max_abs_f16(&host_step.hidden, &expected_hidden);
        let host_projection_error = max_abs_f16(&host_step.last_hidden, &expected_projection);
        let host_logits_error = max_abs_f16(&host_logits, &expected_logits);
        eprintln!(
            "{name}: gpu hidden={gpu_hidden_error} projection={gpu_projection_error} logits={gpu_logits_error}; host hidden={host_hidden_error} projection={host_projection_error} logits={host_logits_error}"
        );

        assert!(
            gpu_hidden_error <= 0.05,
            "{name} hidden max abs {gpu_hidden_error}"
        );
        assert!(
            gpu_projection_error <= 0.05,
            "{name} projection max abs {gpu_projection_error}"
        );
        assert!(
            gpu_logits_error <= 1.0,
            "{name} logits max abs {gpu_logits_error}"
        );
        assert!(
            host_hidden_error <= 0.05,
            "{name} host hidden max abs {host_hidden_error}"
        );
        assert!(
            host_projection_error <= 0.05,
            "{name} host projection max abs {host_projection_error}"
        );
        assert!(
            host_logits_error <= 1.0,
            "{name} host logits max abs {host_logits_error}"
        );

        if name == "wrapped" {
            // Rollback can leave an invalid future row in the sliding ring.
            // Its position equals valid_end and must not become visible when
            // shifting the assistant's local-window lower boundary.
            let mut stale_keys = host_shared.sliding.keys.clone();
            stale_keys.resize(stale_keys.len() + 16 * 256, 0);
            let mut stale_values = host_shared.sliding.values.clone();
            stale_values.resize(
                stale_values.len() + 16 * 256,
                half::f16::from_f32(10.0).to_bits(),
            );
            let mut stale_positions = host_shared.sliding.positions.clone();
            stale_positions.push(valid_end as u32);
            let stale_host = DrafterSharedKv {
                sliding: KvSlice {
                    keys: stale_keys.clone(),
                    values: stale_values.clone(),
                    kv_heads: 16,
                    head_dim: 256,
                    len: sliding_len + 1,
                    positions: stale_positions.clone(),
                },
                full: KvSlice {
                    keys: host_shared.full.keys.clone(),
                    values: host_shared.full.values.clone(),
                    kv_heads: host_shared.full.kv_heads,
                    head_dim: host_shared.full.head_dim,
                    len: host_shared.full.len,
                    positions: host_shared.full.positions.clone(),
                },
            };
            let stale_gpu_views = SharedKvViews {
                sliding_layer: shared.sliding_layer,
                full_layer: shared.full_layer,
                sliding: make_view(
                    &device,
                    stale_keys,
                    stale_values,
                    &stale_positions,
                    16,
                    256,
                    valid_end,
                ),
                full: shared.full.clone(),
            };
            let (stale_gpu, stale_gpu_logits) = drafter
                .forward_gpu(&input, &stale_gpu_views, position)
                .expect("wrapped stale-key GPU assistant forward");
            let stale_host_step = drafter
                .forward(&input, &stale_host, position)
                .expect("wrapped stale-key host assistant forward");
            let stale_host_logits = drafter
                .logits(&stale_host_step.hidden)
                .expect("wrapped stale-key host logits");
            assert_eq!(stale_gpu.hidden, gpu_step.hidden, "stale GPU key leaked");
            assert_eq!(
                stale_gpu.last_hidden, gpu_step.last_hidden,
                "stale GPU key changed post-projection"
            );
            assert_eq!(stale_gpu_logits, gpu_logits, "stale GPU key changed logits");
            assert_eq!(
                stale_host_step.hidden, host_step.hidden,
                "stale host key leaked"
            );
            assert_eq!(
                stale_host_step.last_hidden, host_step.last_hidden,
                "stale host key changed post-projection"
            );
            assert_eq!(
                stale_host_logits, host_logits,
                "stale host key changed logits"
            );
        }
    }
}
