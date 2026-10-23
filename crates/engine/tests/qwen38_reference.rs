use half::bf16;
use kaplumba_engine::qwen38::reference::{
    QwenReferenceError, block_injection_weights_bf16, collapse_streams_bf16, group_rms_norm_bf16,
    write_streams_bf16,
};

fn bf(values: &[f32]) -> Vec<bf16> {
    values.iter().copied().map(bf16::from_f32).collect()
}

fn as_f32(values: &[bf16]) -> Vec<f32> {
    values.iter().map(|value| value.to_f32()).collect()
}

#[test]
fn grouped_rms_norm_uses_four_independent_streams_and_centered_scales() {
    let input = bf(&[1.0, 0.0, 0.0, 2.0, -3.0, 0.0, 0.0, -4.0]);
    let scale = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -0.5];
    let output = group_rms_norm_bf16(&input, &scale, 4, 2, 1e-6).unwrap();
    let expected = bf(&[
        2.0f32.sqrt(),
        0.0,
        0.0,
        2.0 * (2.0f32 + 1e-6).sqrt().recip(),
        -3.0 * (4.5f32 + 1e-6).sqrt().recip(),
        0.0,
        0.0,
        -4.0 * (8.0f32 + 1e-6).sqrt().recip() * 0.5,
    ]);
    assert_eq!(output, expected);
}

#[test]
fn residual_write_keeps_stream_specific_weights_and_bfloat_rounding() {
    let input = bf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let branch = bf(&[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0]);
    let weights = bf(&[0.0, 1.0, -1.0, 2.0]);
    let output = write_streams_bf16(&input, &branch, &weights, 4, 2).unwrap();
    assert_eq!(as_f32(&output), [1.0, 2.0, 5.0, 2.0, 2.0, 9.0, 15.0, 0.0]);
}

#[test]
fn collapse_applies_distinct_gates_then_means_four_streams() {
    let streams = bf(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let gates = bf(&[1.0, 0.0, 0.5, 1.0, 0.0, 0.5, 1.0, 0.0]);
    let output = collapse_streams_bf16(&streams, &gates, 4, 2).unwrap();
    assert_eq!(as_f32(&output), [2.375, 1.75]);
}

#[test]
fn injection_sigmoid_handles_zero_and_saturated_logits() {
    let logits = bf(&[-100.0, 0.0, 100.0, 4.0]);
    let weights = block_injection_weights_bf16(&logits, 4).unwrap();
    let expected_low = bf16::from_f32(2.0 / (1.0 + 25.0f32.exp()));
    assert_eq!(weights[0], expected_low);
    assert_eq!(weights[1], bf16::from_f32(1.0));
    assert_eq!(weights[2], bf16::from_f32(2.0));
    let expected_last = bf16::from_f32(2.0 / (1.0 + (-1.0f32).exp()));
    assert_eq!(weights[3], expected_last);
}

#[test]
fn rejects_invalid_geometry_lengths_and_epsilon() {
    assert_eq!(
        group_rms_norm_bf16(&[], &[], 0, 2, 1e-6),
        Err(QwenReferenceError::InvalidGeometry)
    );
    assert_eq!(
        group_rms_norm_bf16(&bf(&[1.0]), &[0.0], 1, 1, 0.0),
        Err(QwenReferenceError::InvalidEpsilon)
    );
    assert_eq!(
        write_streams_bf16(&bf(&[1.0]), &bf(&[]), &bf(&[1.0]), 1, 1),
        Err(QwenReferenceError::InvalidLength)
    );
    assert_eq!(
        collapse_streams_bf16(&[], &[], 1, 0),
        Err(QwenReferenceError::InvalidGeometry)
    );
    assert_eq!(
        block_injection_weights_bf16(&[], 0),
        Err(QwenReferenceError::InvalidGeometry)
    );
}
