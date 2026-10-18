//! Bit-exact verification and sabotage detection for fused auxiliary transform kernels:
//! 1. `linear_finalize_o_proj_and_dual_transform_sk2` (O-proj SK2 finalizer + RMSNorm1 + Residual + RMSNorm2 + Dual Gate/Up transform)
//! 2. `finalize_post_ffn_and_next_input_norm_transform` (Cross-layer Down-proj finalizer + RMSNorm + Scale + Next Input Norm + Q-signs transform)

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

#[test]
fn test_post_attn_pre_ffn_dual_transform_sk2_bit_exact() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let linear = LinearKernels::shared().expect("linear kernels");

    for &width in &[128, 5376] {
        let seed = 0x5a17_u32 ^ (width as u32);
        let blocks = (width / 128) as u32;

        let raw = float_buffer(&device, &float_values(width * 2, seed, 2.5));
        let o_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
        let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
        let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
        let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
        let gate_signs = buffer(&device, &signs(width, seed, 1));
        let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));

        // 1. Reference sequential GPU pipeline: finalize_simd_sk2 -> post_attn_pre_ffn_dual_transform
        let proj_ref = output_buffer(&device, width, CANARY);
        let hidden_ref = output_buffer(&device, width, CANARY);
        let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);

        let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
        ref_encoder
            .dispatch_1d(
                &linear.finalize_simd_sk2_pipeline,
                &[Some(&raw), Some(&o_out_signs), Some(&proj_ref)],
                &blocks.to_le_bytes(),
                u64::from(blocks) * 32,
                32,
            )
            .expect("finalize_simd_sk2 dispatch");
        linear
            .encode_post_attn_pre_ffn_dual_transform(
                &mut ref_encoder,
                &proj_ref,
                &post_norm,
                &residual,
                &hidden_ref,
                &pre_norm,
                &gate_signs,
                &up_signs,
                &transformed_ref,
                width,
                EPS,
            )
            .expect("encode post_attn_pre_ffn_dual_transform");
        ref_encoder.commit_and_wait().expect("ref commit");

        // 2. Fused candidate pipeline: encode_finalize_o_proj_and_dual_transform_sk2
        let hidden_cand = output_buffer(&device, width, CANARY);
        let transformed_cand = output_buffer(&device, width * 2 + 128, CANARY);

        let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
        linear
            .encode_finalize_o_proj_and_dual_transform_sk2(
                &mut cand_encoder,
                &raw,
                &o_out_signs,
                &post_norm,
                &residual,
                &hidden_cand,
                &pre_norm,
                &gate_signs,
                &up_signs,
                &transformed_cand,
                width,
                EPS,
            )
            .expect("encode finalize_o_proj_and_dual_transform_sk2");
        cand_encoder.commit_and_wait().expect("cand commit");

        // 3. Bit-exact assertions
        assert_eq!(
            contents(&hidden_cand, width),
            contents(&hidden_ref, width),
            "SK2 residual output differs at width={width}"
        );
        assert_eq!(
            contents(&transformed_cand, width * 2),
            contents(&transformed_ref, width * 2),
            "SK2 Gate/Up transform differs at width={width}"
        );
    }
}

#[test]
fn test_post_attn_pre_ffn_dual_transform_sk2_sabotage_fails() {
    let result = std::panic::catch_unwind(|| {
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue();
        let linear = LinearKernels::shared().expect("linear kernels");
        let width = 5376;
        let seed = 0x9999_u32;
        let blocks = (width / 128) as u32;

        let raw = float_buffer(&device, &float_values(width * 2, seed, 2.5));
        let o_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
        let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
        let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
        let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
        let gate_signs = buffer(&device, &signs(width, seed, 1));
        let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));

        let proj_ref = output_buffer(&device, width, CANARY);
        let hidden_ref = output_buffer(&device, width, CANARY);
        let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);

        let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
        ref_encoder
            .dispatch_1d(
                &linear.finalize_simd_sk2_pipeline,
                &[Some(&raw), Some(&o_out_signs), Some(&proj_ref)],
                &blocks.to_le_bytes(),
                u64::from(blocks) * 32,
                32,
            )
            .expect("finalize_simd_sk2 dispatch");
        linear
            .encode_post_attn_pre_ffn_dual_transform(
                &mut ref_encoder,
                &proj_ref,
                &post_norm,
                &residual,
                &hidden_ref,
                &pre_norm,
                &gate_signs,
                &up_signs,
                &transformed_ref,
                width,
                EPS,
            )
            .expect("encode post_attn_pre_ffn_dual_transform");
        ref_encoder.commit_and_wait().expect("ref commit");

        let hidden_cand = output_buffer(&device, width, CANARY);
        let transformed_cand = output_buffer(&device, width * 2 + 128, CANARY);

        let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
        linear
            .encode_finalize_o_proj_and_dual_transform_sk2(
                &mut cand_encoder,
                &raw,
                &o_out_signs,
                &post_norm,
                &residual,
                &hidden_cand,
                &pre_norm,
                &gate_signs,
                &up_signs,
                &transformed_cand,
                width,
                EPS,
            )
            .expect("encode finalize_o_proj_and_dual_transform_sk2");
        cand_encoder.commit_and_wait().expect("cand commit");

        // Sabotage: mutate single bit in transformed candidate
        let mut corrupted = contents(&transformed_cand, width * 2);
        corrupted[100] ^= 0x0001;
        assert_eq!(corrupted, contents(&transformed_ref, width * 2));
    });
    assert!(result.is_err(), "Sabotage must be caught by assertion");
}

#[test]
fn test_cross_layer_finalize_post_ffn_sk2_bit_exact() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let linear = LinearKernels::shared().expect("linear kernels");
    let width = 5376;
    let seed = 0x8888_u32;
    let _blocks = (width / 128) as u32;
    let scale = 1.05_f32;

    let raw = float_buffer(&device, &float_values(width * 2, seed, 2.5));
    let output_signs = buffer(&device, &signs(width, seed ^ 0x1234, 0));
    let post_ffn_norm = buffer(&device, &values(width, seed ^ 0x2345, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x3456, 1.2));
    let next_input_norm = buffer(&device, &values(width, seed ^ 0x4567, 1.3));
    let next_q_signs = buffer(&device, &signs(width, seed ^ 0x5678, 1));

    // Reference: finalize_and_post_ffn_norm_scale_sk2 -> input_norm_and_qkv_transform
    let output_ref = output_buffer(&device, width, CANARY);
    let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
    linear
        .encode_finalize_and_post_ffn_norm_scale_sk2(
            &mut ref_encoder,
            &raw,
            &output_signs,
            &post_ffn_norm,
            &residual,
            &output_ref,
            width,
            EPS,
            scale,
        )
        .expect("encode finalize_and_post_ffn_norm_scale_sk2");

    let normed_ref = output_buffer(&device, width, CANARY);
    let transformed_ref = output_buffer(&device, width, CANARY);
    linear
        .encode_input_norm_and_qkv_transform(
            &mut ref_encoder,
            &output_ref,
            &next_input_norm,
            &next_q_signs,
            &normed_ref,
            &transformed_ref,
            width,
            EPS,
        )
        .expect("encode input_norm_and_qkv_transform");
    ref_encoder.commit_and_wait().expect("ref commit");

    // Candidate: finalize_post_ffn_and_next_input_norm_transform
    let output_cand = output_buffer(&device, width, CANARY);
    let normed_cand = output_buffer(&device, width, CANARY);
    let transformed_cand = output_buffer(&device, width * 3 + 128, CANARY);

    let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
    linear
        .encode_cross_layer_finalize_and_qkv_multi_norm(
            &mut cand_encoder,
            &raw,
            &output_signs,
            &post_ffn_norm,
            &residual,
            &output_cand,
            &next_input_norm,
            &next_q_signs,
            &next_q_signs, // reuse as k_signs for test
            None,
            &normed_cand,
            &transformed_cand,
            width,
            EPS,
            scale,
        )
        .expect("encode encode_cross_layer_finalize_and_qkv_multi_norm");
    cand_encoder.commit_and_wait().expect("cand commit");

    assert_eq!(
        contents(&output_cand, width),
        contents(&output_ref, width),
        "Cross-layer output differs"
    );
    assert_eq!(
        contents(&normed_cand, width),
        contents(&normed_ref, width),
        "Cross-layer normed differs"
    );
}

#[test]
fn test_cross_layer_finalize_post_ffn_sk2_sabotage_fails() {
    let result = std::panic::catch_unwind(|| {
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue();
        let linear = LinearKernels::shared().expect("linear kernels");
        let width = 5376;
        let seed = 0x7777_u32;
        let scale = 1.05_f32;

        let raw = float_buffer(&device, &float_values(width * 2, seed, 2.5));
        let output_signs = buffer(&device, &signs(width, seed ^ 0x1234, 0));
        let post_ffn_norm = buffer(&device, &values(width, seed ^ 0x2345, 1.4));
        let residual = buffer(&device, &values(width, seed ^ 0x3456, 1.2));
        let next_input_norm = buffer(&device, &values(width, seed ^ 0x4567, 1.3));
        let next_q_signs = buffer(&device, &signs(width, seed ^ 0x5678, 1));

        let output_ref = output_buffer(&device, width, CANARY);
        let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
        linear
            .encode_finalize_and_post_ffn_norm_scale_sk2(
                &mut ref_encoder,
                &raw,
                &output_signs,
                &post_ffn_norm,
                &residual,
                &output_ref,
                width,
                EPS,
                scale,
            )
            .expect("encode finalize_and_post_ffn_norm_scale_sk2");
        ref_encoder.commit_and_wait().expect("ref commit");

        let output_cand = output_buffer(&device, width, CANARY);
        let normed_cand = output_buffer(&device, width, CANARY);
        let transformed_cand = output_buffer(&device, width * 3 + 128, CANARY);

        let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
        linear
            .encode_cross_layer_finalize_and_qkv_multi_norm(
                &mut cand_encoder,
                &raw,
                &output_signs,
                &post_ffn_norm,
                &residual,
                &output_cand,
                &next_input_norm,
                &next_q_signs,
                &next_q_signs,
                None,
                &normed_cand,
                &transformed_cand,
                width,
                EPS,
                scale,
            )
            .expect("encode encode_cross_layer_finalize_and_qkv_multi_norm");
        cand_encoder.commit_and_wait().expect("cand commit");

        let mut corrupted = contents(&output_cand, width);
        corrupted[42] ^= 0x0001;
        assert_eq!(corrupted, contents(&output_ref, width));
    });
    assert!(result.is_err(), "Cross-layer sabotage must be caught");
}
