//! Small scalar BF16 references for Qwen hyper-connections.
//!
//! The projection kernels are intentionally outside this module. These helpers
//! freeze stream grouping, residual writes, gate scaling and output collapse
//! for synthetic fixtures before the Metal path is added.

use half::bf16;
use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum QwenReferenceError {
    #[error("invalid hyper-connection geometry")]
    InvalidGeometry,
    #[error("invalid RMS normalization epsilon")]
    InvalidEpsilon,
    #[error("hyper-connection input length does not match its geometry")]
    InvalidLength,
}

fn validate_geometry(stream_count: usize, hidden_size: usize) -> Result<usize, QwenReferenceError> {
    if stream_count == 0 || hidden_size == 0 {
        return Err(QwenReferenceError::InvalidGeometry);
    }
    stream_count
        .checked_mul(hidden_size)
        .ok_or(QwenReferenceError::InvalidGeometry)
}

/// Apply one RMS normalization group per stream, using the checkpoint's
/// centered scale convention `1 + weight` and BF16 output rounding.
pub fn group_rms_norm_bf16(
    input: &[bf16],
    centered_scale: &[f32],
    stream_count: usize,
    hidden_size: usize,
    epsilon: f32,
) -> Result<Vec<bf16>, QwenReferenceError> {
    let element_count = validate_geometry(stream_count, hidden_size)?;
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(QwenReferenceError::InvalidEpsilon);
    }
    if input.len() != element_count || centered_scale.len() != element_count {
        return Err(QwenReferenceError::InvalidLength);
    }

    let mut output = Vec::with_capacity(element_count);
    for stream in 0..stream_count {
        let start = stream * hidden_size;
        let end = start + hidden_size;
        let mean_square = input[start..end]
            .iter()
            .map(|value| {
                let value = value.to_f32();
                value * value
            })
            .sum::<f32>()
            / hidden_size as f32;
        let inverse_rms = (mean_square + epsilon).sqrt().recip();
        for index in start..end {
            let normalized = input[index].to_f32() * inverse_rms;
            output.push(bf16::from_f32(normalized * (1.0 + centered_scale[index])));
        }
    }
    Ok(output)
}

/// Add one BF16 branch to each stream using its per-stream injection weight.
pub fn write_streams_bf16(
    hyper_input: &[bf16],
    branch: &[bf16],
    injection_weights: &[bf16],
    stream_count: usize,
    hidden_size: usize,
) -> Result<Vec<bf16>, QwenReferenceError> {
    let element_count = validate_geometry(stream_count, hidden_size)?;
    if hyper_input.len() != element_count
        || branch.len() != element_count
        || injection_weights.len() != stream_count
    {
        return Err(QwenReferenceError::InvalidLength);
    }

    let mut output = Vec::with_capacity(element_count);
    for stream in 0..stream_count {
        for column in 0..hidden_size {
            let index = stream * hidden_size + column;
            let injection =
                bf16::from_f32(branch[index].to_f32() * injection_weights[stream].to_f32());
            output.push(bf16::from_f32(
                hyper_input[index].to_f32() + injection.to_f32(),
            ));
        }
    }
    Ok(output)
}

/// Collapse per-stream normalized values after applying the already-computed
/// sigmoid mixture gates. Products round to BF16; the mean accumulates in F32.
pub fn collapse_streams_bf16(
    normalized_streams: &[bf16],
    mixture_gates: &[bf16],
    stream_count: usize,
    hidden_size: usize,
) -> Result<Vec<bf16>, QwenReferenceError> {
    let element_count = validate_geometry(stream_count, hidden_size)?;
    if normalized_streams.len() != element_count || mixture_gates.len() != element_count {
        return Err(QwenReferenceError::InvalidLength);
    }

    let mut output = Vec::with_capacity(hidden_size);
    for column in 0..hidden_size {
        let mut total = 0.0f32;
        for stream in 0..stream_count {
            let index = stream * hidden_size + column;
            let product =
                bf16::from_f32(normalized_streams[index].to_f32() * mixture_gates[index].to_f32());
            total += product.to_f32();
        }
        output.push(bf16::from_f32(total / stream_count as f32));
    }
    Ok(output)
}

/// Produce the per-stream residual scale `2 * sigmoid(logit / stream_count)`.
pub fn block_injection_weights_bf16(
    logits: &[bf16],
    stream_count: usize,
) -> Result<Vec<bf16>, QwenReferenceError> {
    if stream_count == 0 {
        return Err(QwenReferenceError::InvalidGeometry);
    }
    if logits.len() != stream_count {
        return Err(QwenReferenceError::InvalidLength);
    }
    Ok(logits
        .iter()
        .map(|logit| {
            let scaled = bf16::from_f32(logit.to_f32() / stream_count as f32).to_f32();
            let sigmoid = bf16::from_f32(1.0 / (1.0 + (-scaled).exp())).to_f32();
            bf16::from_f32(2.0 * sigmoid)
        })
        .collect())
}
