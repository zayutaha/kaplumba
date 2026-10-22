use half::f16;
use kaplumba_kernels::elements::{ElementKernels, RopeRequest};
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Device, MTLResourceOptions};
use std::ffi::c_void;
use std::mem::size_of_val;

fn values(count: usize, offset: f32) -> Vec<u16> {
    (0..count)
        .map(|index| f16::from_f32((index as f32 + offset).sin() * 0.7).to_bits())
        .collect()
}

fn assert_close(actual: &[u16], expected: &[f32], tolerance: f32, name: &str) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, value) in actual.iter().enumerate() {
        let value = f16::from_bits(*value).to_f32();
        assert!(
            (value - expected[index]).abs() <= tolerance,
            "{name}[{index}] expected {} actual {value}",
            expected[index]
        );
    }
}

fn norm_expected(
    input: &[u16],
    weight: Option<&[u16]>,
    rows: usize,
    width: usize,
    eps: f32,
) -> Vec<f32> {
    let mut output = vec![0.0; rows * width];
    for row in 0..rows {
        let base = row * width;
        let sum = (0..width)
            .map(|index| {
                let value = f16::from_bits(input[base + index]).to_f32();
                value * value
            })
            .sum::<f32>();
        let inverse = 1.0 / (sum / width as f32 + eps).sqrt();
        for index in 0..width {
            let value = f16::from_bits(input[base + index]).to_f32() * inverse;
            output[base + index] = weight
                .map(|values| value * f16::from_bits(values[index]).to_f32())
                .unwrap_or(value);
        }
    }
    output
}

fn gelu_expected(value: f32) -> f32 {
    let coefficient = 0.797_884_6_f32;
    0.5 * value * (1.0 + (coefficient * (value + 0.044715 * value.powi(3))).tanh())
}

fn shared_buffer(device: &Device, values: &[u16]) -> metal::Buffer {
    device.new_buffer_with_data(
        values.as_ptr() as *const c_void,
        size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read_buffer(buffer: &metal::Buffer, count: usize) -> Vec<u16> {
    let values = buffer.contents() as *const u16;
    (0..count)
        .map(|index| unsafe { *values.add(index) })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn rope_expected(
    input: &[u16],
    tokens: usize,
    heads: usize,
    head_dim: usize,
    offset: usize,
    theta: f32,
    partial_factor: f32,
    proportional: bool,
) -> Vec<f32> {
    let half = head_dim / 2;
    let rotated_pairs = if proportional {
        (partial_factor * head_dim as f32 / 2.0) as usize
    } else {
        half
    };
    let mut output = vec![0.0; input.len()];
    for token in 0..tokens {
        for head in 0..heads {
            let base = (token * heads + head) * head_dim;
            for column in 0..head_dim {
                let pair = if column < half { column } else { column - half };
                if pair >= rotated_pairs {
                    output[base + column] = f16::from_bits(input[base + column]).to_f32();
                    continue;
                }
                let angle =
                    (offset + token) as f32 / theta.powf(2.0 * pair as f32 / head_dim as f32);
                let cosine = angle.cos();
                let sine = angle.sin();
                let value = f16::from_bits(input[base + column]).to_f32();
                output[base + column] = if column < half {
                    value * cosine - f16::from_bits(input[base + half + pair]).to_f32() * sine
                } else {
                    value * cosine + f16::from_bits(input[base + pair]).to_f32() * sine
                };
            }
        }
    }
    output
}

#[test]
fn element_embedding_and_norms_match_cpu() {
    let kernels = ElementKernels::new().expect("Metal element kernels should compile");
    let tokens = [2_u32, 0, 3, 1, 2];
    let hidden = 5;
    let vocab = 4;
    let table = values(vocab * hidden, 0.3);
    let scale = (hidden as f32).sqrt();
    let mut expected = vec![0.0; tokens.len() * hidden];
    for (token_index, token) in tokens.iter().enumerate() {
        for column in 0..hidden {
            expected[token_index * hidden + column] =
                f16::from_bits(table[*token as usize * hidden + column]).to_f32() * scale;
        }
    }
    let actual = kernels
        .embedding_scaled(&tokens, &table, hidden, vocab, scale)
        .unwrap();
    assert_close(&actual, &expected, 1e-3, "embedding");

    let input = values(10, 0.7);
    let weight = values(5, 1.1);
    let expected_weighted = norm_expected(&input, Some(&weight), 2, 5, 1e-6);
    let actual_weighted = kernels.rms_norm(&input, &weight, 2, 5, 1e-6).unwrap();
    assert_close(&actual_weighted, &expected_weighted, 2e-3, "weighted norm");

    let expected_unweighted = norm_expected(&input, None, 2, 5, 1e-6);
    let actual_unweighted = kernels.rms_norm_unweighted(&input, 2, 5, 1e-6).unwrap();
    assert_close(
        &actual_unweighted,
        &expected_unweighted,
        2e-3,
        "unweighted norm",
    );
}

#[test]
fn element_residual_activation_and_softcap_match_cpu() {
    let kernels = ElementKernels::new().expect("Metal element kernels should compile");
    let left = values(16, 0.2);
    let right = values(16, 1.2);
    let expected_residual = left
        .iter()
        .zip(&right)
        .map(|(left, right)| f16::from_bits(*left).to_f32() + f16::from_bits(*right).to_f32())
        .collect::<Vec<_>>();
    let actual_residual = kernels.residual_add(&left, &right).unwrap();
    assert_close(&actual_residual, &expected_residual, 1e-3, "residual");

    let scale = 0.8125;
    let expected_scaled = left
        .iter()
        .map(|value| f16::from_bits(*value).to_f32() * scale)
        .collect::<Vec<_>>();
    let actual_scaled = kernels.layer_scale(&left, scale).unwrap();
    assert_close(&actual_scaled, &expected_scaled, 1e-3, "layer scale");

    let expected_gelu = left
        .iter()
        .map(|value| gelu_expected(f16::from_bits(*value).to_f32()))
        .collect::<Vec<_>>();
    let actual_gelu = kernels.gelu_tanh(&left).unwrap();
    assert_close(&actual_gelu, &expected_gelu, 2e-3, "gelu");

    let expected_gated = left
        .iter()
        .zip(&right)
        .map(|(gate, up)| {
            gelu_expected(f16::from_bits(*gate).to_f32()) * f16::from_bits(*up).to_f32()
        })
        .collect::<Vec<_>>();
    let actual_gated = kernels.gated_gelu(&left, &right).unwrap();
    assert_close(&actual_gated, &expected_gated, 2e-3, "gated gelu");

    let logits = values(16, 2.1);
    let softcap = 30.0;
    let expected_softcap = logits
        .iter()
        .map(|value| (f16::from_bits(*value).to_f32() / softcap).tanh() * softcap)
        .collect::<Vec<_>>();
    let actual_softcap = kernels.softcap(&logits, softcap).unwrap();
    assert_close(&actual_softcap, &expected_softcap, 2e-3, "softcap");
}

#[test]
fn gated_gelu_can_write_over_its_dead_gate_input_exactly() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = ElementKernels::shared().expect("element kernels");
    let sentinel = 0x3555_u16;
    for count in [1, 63, 64, 65, 1023, 1024, 1025] {
        let gate_values = values(count, 0.23)
            .into_iter()
            .chain([sentinel; 4])
            .collect::<Vec<_>>();
        let up_values = values(count, 1.71)
            .into_iter()
            .chain([sentinel; 4])
            .collect::<Vec<_>>();
        let gate = shared_buffer(&device, &gate_values);
        let up = shared_buffer(&device, &up_values);
        let reference = shared_buffer(&device, &vec![sentinel; count + 4]);
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gated_gelu(&mut encoder, &gate, &up, &reference, count)
            .expect("out-of-place reference");
        kernels
            .encode_gated_gelu(&mut encoder, &gate, &up, &gate, count)
            .expect("in-place gate reuse");
        encoder.commit_and_wait().expect("gated GELU wait");
        assert_eq!(
            &read_buffer(&gate, count)[..],
            &read_buffer(&reference, count)[..],
            "in-place output differs at width {count}"
        );
        assert_eq!(
            &read_buffer(&gate, count + 4)[count..],
            &[sentinel; 4],
            "in-place dispatch crossed its tail at width {count}"
        );
        assert_eq!(
            &read_buffer(&reference, count + 4)[count..],
            &[sentinel; 4],
            "reference dispatch crossed its tail at width {count}"
        );
    }
}

#[test]
fn element_rope_matches_default_and_proportional_paths() {
    let kernels = ElementKernels::new().expect("Metal element kernels should compile");
    let default_input = values(3 * 2 * 256, 0.4);
    let expected_default = rope_expected(&default_input, 3, 2, 256, 0, 10_000.0, 1.0, false);
    let actual_default = kernels
        .rope(RopeRequest {
            input: &default_input,
            tokens: 3,
            heads: 2,
            head_dim: 256,
            offset: 0,
            theta: 10_000.0,
            partial_factor: 1.0,
            proportional: false,
        })
        .unwrap();
    assert_close(&actual_default, &expected_default, 3e-3, "default rope");

    let proportional_input = values(2 * 512, 0.9);
    let expected_proportional = rope_expected(
        &proportional_input,
        2,
        1,
        512,
        100_000,
        1_000_000.0,
        0.25,
        true,
    );
    let actual_proportional = kernels
        .rope(RopeRequest {
            input: &proportional_input,
            tokens: 2,
            heads: 1,
            head_dim: 512,
            offset: 100_000,
            theta: 1_000_000.0,
            partial_factor: 0.25,
            proportional: true,
        })
        .unwrap();
    assert_close(
        &actual_proportional,
        &expected_proportional,
        1e-2,
        "proportional rope",
    );
}

#[test]
fn element_rejects_invalid_inputs() {
    let kernels = ElementKernels::new().expect("Metal element kernels should compile");
    let error = kernels
        .embedding_scaled(&[0], &[0; 3], 2, 2, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("embedding length"));

    let error = kernels
        .embedding_scaled(&[2], &[0; 4], 2, 2, 1.0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("outside the vocabulary"));

    let error = kernels
        .rms_norm(&[0; 6], &[0; 5], 2, 5, 1e-6)
        .unwrap_err()
        .to_string();
    assert!(error.contains("RMSNorm input"));

    let error = kernels
        .rope(RopeRequest {
            input: &[0; 3],
            tokens: 1,
            heads: 1,
            head_dim: 3,
            offset: 0,
            theta: 10_000.0,
            partial_factor: 1.0,
            proportional: false,
        })
        .unwrap_err()
        .to_string();
    assert!(error.contains("head_dim must be even"));

    let error = kernels.softcap(&[0], 0.0).unwrap_err().to_string();
    assert!(error.contains("cap finite"));
}

/// The threadgroup-per-row norm must match the per-row one that it replaces.
///
/// The dispatch switches to the threadgroup variant below 32 rows, so both paths
/// have to agree or decode silently changes shape depending on batch size. Note
/// the reduction order differs (strided partials plus a tree, versus a serial
/// sum), so this compares with a tolerance rather than exactly.
#[test]
fn threadgroup_norm_matches_per_row_norm() {
    use kaplumba_kernels::elements::ElementKernels;
    let kernels = ElementKernels::new().expect("element kernels");
    for width in [128usize, 256, 512, 5376] {
        for rows in [1usize, 2, 7, 31, 32, 64, 134] {
            let count = rows * width;
            let input: Vec<u16> = (0..count)
                .map(|i| half::f16::from_f32(((i % 17) as f32 - 8.0) * 0.31).to_bits())
                .collect();
            let weight: Vec<u16> = (0..width)
                .map(|i| half::f16::from_f32(1.0 + (i % 5) as f32 * 0.01).to_bits())
                .collect();
            let eps = 1e-6_f32;

            let per_row = kernels
                .rms_norm(&input, &weight, rows, width, eps)
                .expect("per-row norm");
            let tg = kernels
                .rms_norm_threadgroup(&input, &weight, rows, width, eps)
                .expect("threadgroup norm");

            assert_eq!(per_row.len(), count);
            assert_eq!(tg.len(), count);
            let mut worst = 0.0_f32;
            for (index, (a, b)) in per_row.iter().zip(&tg).enumerate() {
                let a = half::f16::from_bits(*a).to_f32();
                let b = half::f16::from_bits(*b).to_f32();
                let scale = a.abs().max(1e-3);
                let diff = (a - b).abs() / scale;
                worst = worst.max(diff);
                assert!(
                    diff < 5e-2,
                    "width={width} rows={rows} index={index} per_row={a} threadgroup={b} rel={diff}"
                );
            }
            println!("norm width={width:>5} rows={rows:>4} worst_rel={worst:.2e}");
        }
    }
}
