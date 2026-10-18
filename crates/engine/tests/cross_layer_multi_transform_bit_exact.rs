//! Bit-exact comparison of fused cross-layer Down-projection finalization and
//! next-layer QKV multi-transform against the sequential GPU pipeline
//! (finalize_and_post_ffn_norm_scale_sk2 + input_norm_and_qkv_multi_transform).

use std::ffi::c_void;
use std::mem::size_of_val;

use half::f16;
use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, Device, MTLResourceOptions};

const EPS: f32 = 1.0e-6;
const CANARY: u16 = 0x7e7e;

fn values(width: usize, seed: u32, scale: f32) -> Vec<u16> {
    let mut state = seed | 1;
    (0..width)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            f16::from_f32(unit * scale).to_bits()
        })
        .collect()
}

fn float_values(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let unit = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
            unit * scale
        })
        .collect()
}

fn signs(width: usize, seed: u32, phase: usize) -> Vec<u16> {
    (0..width)
        .map(|index| {
            let positive = ((index.wrapping_mul(17) ^ seed as usize) + phase) % 3 != 0;
            f16::from_f32(if positive { 1.0 } else { -1.0 }).to_bits()
        })
        .collect()
}

fn buffer(device: &Device, data: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn float_buffer(device: &Device, data: &[f32]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr() as *const c_void,
        size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn output_buffer(device: &Device, count: usize, initial: u16) -> Buffer {
    let data = vec![initial; count];
    buffer(device, &data)
}

fn contents(buffer: &Buffer, count: usize) -> Vec<u16> {
    let ptr = buffer.contents() as *const u16;
    (0..count).map(|i| unsafe { *ptr.add(i) }).collect()
}

fn run_case(width: usize, seed: u32, with_v: bool, split_k: usize) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();

    let raw = float_buffer(&device, &float_values(width * split_k, seed, 2.5));
    let down_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
    let post_ffn_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
    let next_input_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
    let next_q_signs = buffer(&device, &signs(width, seed, 1));
    let next_k_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));
    let next_v_signs = if with_v {
        Some(buffer(&device, &signs(width, seed ^ 0xbeef_cafe, 3)))
    } else {
        None
    };

    assert_ne!(
        contents(&next_q_signs, width),
        contents(&next_k_signs, width),
        "fixture must exercise distinct Q and K signs"
    );
    if let Some(ref v) = next_v_signs {
        assert_ne!(
            contents(&next_q_signs, width),
            contents(v, width),
            "fixture must exercise distinct Q and V signs"
        );
    }

    let linear = LinearKernels::shared().expect("linear kernels");
    let scale = 0.95f32;

    // 1. Reference sequential GPU pipeline:
    //    linear_finalize_and_post_ffn_norm_scale_sk2 -> input_norm_and_qkv_multi_transform
    let output_ref = output_buffer(&device, width + 64, CANARY);
    let normed_ref = output_buffer(&device, width + 64, CANARY);
    let transformed_ref = output_buffer(&device, width * 3 + 128, CANARY);

    let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
    let finalize = if split_k == 4 {
        linear.encode_finalize_and_post_ffn_norm_scale_sk4(
            &mut ref_encoder,
            &raw,
            &down_out_signs,
            &post_ffn_norm,
            &residual,
            &output_ref,
            width,
            EPS,
            scale,
        )
    } else {
        linear.encode_finalize_and_post_ffn_norm_scale_sk2(
            &mut ref_encoder,
            &raw,
            &down_out_signs,
            &post_ffn_norm,
            &residual,
            &output_ref,
            width,
            EPS,
            scale,
        )
    };
    finalize.expect("reference finalizer dispatch");
    linear
        .encode_input_norm_and_qkv_multi_transform(
            &mut ref_encoder,
            &output_ref,
            &next_input_norm,
            &next_q_signs,
            &next_k_signs,
            next_v_signs.as_ref(),
            &normed_ref,
            &transformed_ref,
            width,
            EPS,
        )
        .expect("input_norm_and_qkv_multi_transform dispatch");
    let _ = ref_encoder.commit_and_wait();

    // 2. Candidate fused GPU pipeline:
    //    finalize_post_ffn_and_next_input_norm_qkv_multi_transform
    let output_cand = output_buffer(&device, width + 64, CANARY);
    let normed_cand = output_buffer(&device, width + 64, CANARY);
    let transformed_cand = output_buffer(&device, width * 3 + 128, CANARY);

    let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
    linear
        .encode_cross_layer_finalize_and_qkv_multi_norm_split_k(
            &mut cand_encoder,
            &raw,
            &down_out_signs,
            &post_ffn_norm,
            &residual,
            &output_cand,
            &next_input_norm,
            &next_q_signs,
            &next_k_signs,
            next_v_signs.as_ref(),
            &normed_cand,
            &transformed_cand,
            width,
            EPS,
            scale,
            split_k,
        )
        .expect("encode_cross_layer_finalize_and_qkv_multi_norm dispatch");
    let _ = cand_encoder.commit_and_wait();

    // 3. Verify exact bit-for-bit equality
    let out_ref = contents(&output_ref, width);
    let out_cand = contents(&output_cand, width);
    assert_eq!(
        out_cand, out_ref,
        "Layer L output (residual stream) differs at width={width}, with_v={with_v}"
    );

    let norm_ref = contents(&normed_ref, width);
    let norm_cand = contents(&normed_cand, width);
    assert_eq!(
        norm_cand, norm_ref,
        "Layer L+1 normed output differs at width={width}, with_v={with_v}"
    );

    let trans_ref = contents(&transformed_ref, width * 3);
    let trans_cand = contents(&transformed_cand, width * 3);

    // Q transform
    assert_eq!(
        &trans_cand[..width],
        &trans_ref[..width],
        "Layer L+1 Q transform differs at width={width}, with_v={with_v}"
    );

    // K transform
    assert_eq!(
        &trans_cand[width..width * 2],
        &trans_ref[width..width * 2],
        "Layer L+1 K transform differs at width={width}, with_v={with_v}"
    );

    // V transform (if requested)
    if with_v {
        assert_eq!(
            &trans_cand[width * 2..width * 3],
            &trans_ref[width * 2..width * 3],
            "Layer L+1 V transform differs at width={width}, with_v={with_v}"
        );
    }

    // Verify canaries remain intact
    let out_canary = contents(&output_cand, width + 64);
    assert!(
        out_canary[width..].iter().all(|&v| v == CANARY),
        "output buffer canary corrupted at width={width}"
    );

    let norm_canary = contents(&normed_cand, width + 64);
    assert!(
        norm_canary[width..].iter().all(|&v| v == CANARY),
        "normed buffer canary corrupted at width={width}"
    );

    let trans_canary = contents(&transformed_cand, width * 3 + 128);
    let valid_end = if with_v { width * 3 } else { width * 2 };
    assert!(
        trans_canary[valid_end..].iter().all(|&v| v == CANARY),
        "transformed buffer canary corrupted at width={width}"
    );
}

#[test]
fn cross_layer_multi_transform_matches_sequential_at_boundary_width_128() {
    for split_k in [2, 4] {
        run_case(128, 0x1234_5678, true, split_k);
        run_case(128, 0x9abc_def0, false, split_k);
    }
}

#[test]
fn cross_layer_multi_transform_matches_sequential_at_production_width_5376() {
    for split_k in [2, 4] {
        run_case(5376, 0x4242_1337, true, split_k);
        run_case(5376, 0xfeed_face, false, split_k);
    }
}

#[test]
fn cross_layer_multi_transform_rejects_invalid_split_and_short_raw_buffer() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let mut encoder = MetalEncoder::new(&queue).expect("encoder");
    let linear = LinearKernels::shared().expect("linear kernels");
    let raw = float_buffer(&device, &vec![1.0; 128 * 2]);
    let halfs = output_buffer(&device, 128 * 3, f16::from_f32(1.0).to_bits());
    for (split_k, expected) in [
        (3, "cross-layer split_k must be 2 or 4"),
        (4, "cross-layer raw buffer is shorter than width * split_k"),
    ] {
        let error = linear
            .encode_cross_layer_finalize_and_qkv_multi_norm_split_k(
                &mut encoder,
                &raw,
                &halfs,
                &halfs,
                &halfs,
                &halfs,
                &halfs,
                &halfs,
                &halfs,
                None,
                &halfs,
                &halfs,
                128,
                EPS,
                1.0,
                split_k,
            )
            .expect_err("invalid split or short buffer must fail before dispatch");
        assert!(error.to_string().contains(expected), "{error}");
    }
}
