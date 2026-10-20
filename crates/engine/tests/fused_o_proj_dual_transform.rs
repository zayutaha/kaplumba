//! Bit-exact comparison of fused O-projection finalization with dual Gate/Up transform
//! against the sequential GPU pipeline (finalize_simd + post_attn_pre_ffn_dual_transform).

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

fn run_case_sk2(width: usize, seed: u32) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let blocks = (width / 128) as u32;

    let raw = float_buffer(&device, &float_values(width * 2, seed, 2.5));
    let o_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
    let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
    let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
    let gate_signs = buffer(&device, &signs(width, seed, 1));
    let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));
    assert_ne!(
        contents(&gate_signs, width),
        contents(&up_signs, width),
        "fixture must exercise distinct Gate/Up signs"
    );

    let linear = LinearKernels::shared().expect("linear kernels");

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

    // 2. Fused candidate pipeline: finalize_o_proj_and_dual_transform_sk2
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
    assert!(
        contents(&transformed_cand, width * 2)
            .iter()
            .all(|value| *value != CANARY),
        "SK2 fused transform left an output unwritten at width={width}"
    );
    assert_eq!(
        contents(&transformed_cand, width * 2 + 128)[width * 2..],
        [CANARY; 128],
        "SK2 fused transform wrote past its dual output regions at width={width}"
    );
}

fn run_case_nosk(width: usize, seed: u32) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let blocks = (width / 128) as u32;

    let raw = float_buffer(&device, &float_values(width, seed, 2.5));
    let o_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
    let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
    let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
    let gate_signs = buffer(&device, &signs(width, seed, 1));
    let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));

    let linear = LinearKernels::shared().expect("linear kernels");

    // 1. Reference sequential GPU pipeline: finalize_simd -> post_attn_pre_ffn_dual_transform
    let proj_ref = output_buffer(&device, width, CANARY);
    let hidden_ref = output_buffer(&device, width, CANARY);
    let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);

    let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
    ref_encoder
        .dispatch_1d(
            &linear.finalize_simd_pipeline,
            &[Some(&raw), Some(&o_out_signs), Some(&proj_ref)],
            &blocks.to_le_bytes(),
            u64::from(blocks) * 32,
            32,
        )
        .expect("finalize_simd dispatch");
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

    // 2. Fused candidate pipeline: finalize_o_proj_and_dual_transform
    let hidden_cand = output_buffer(&device, width, CANARY);
    let transformed_cand = output_buffer(&device, width * 2 + 128, CANARY);

    let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
    linear
        .encode_finalize_o_proj_and_dual_transform(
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
        .expect("encode finalize_o_proj_and_dual_transform");
    cand_encoder.commit_and_wait().expect("cand commit");

    // 3. Bit-exact assertions
    assert_eq!(
        contents(&hidden_cand, width),
        contents(&hidden_ref, width),
        "Non-SK residual output differs at width={width}"
    );
    assert_eq!(
        contents(&transformed_cand, width * 2),
        contents(&transformed_ref, width * 2),
        "Non-SK Gate/Up transform differs at width={width}"
    );
    assert!(
        contents(&transformed_cand, width * 2)
            .iter()
            .all(|value| *value != CANARY),
        "Non-SK fused transform left an output unwritten at width={width}"
    );
    assert_eq!(
        contents(&transformed_cand, width * 2 + 128)[width * 2..],
        [CANARY; 128],
        "Non-SK fused transform wrote past its dual output regions at width={width}"
    );
}

fn run_case_sk4(width: usize, seed: u32) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let blocks = (width / 128) as u32;

    let raw = float_buffer(&device, &float_values(width * 4, seed, 2.5));
    let o_out_signs = buffer(&device, &signs(width, seed ^ 0x3344, 0));
    let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
    let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
    let gate_signs = buffer(&device, &signs(width, seed, 1));
    let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 2));

    let linear = LinearKernels::shared().expect("linear kernels");

    // 1. Reference sequential GPU pipeline: finalize_simd_sk4 -> post_attn_pre_ffn_dual_transform
    let proj_ref = output_buffer(&device, width, CANARY);
    let hidden_ref = output_buffer(&device, width, CANARY);
    let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);

    let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
    ref_encoder
        .dispatch_1d(
            &linear.finalize_simd_sk4_pipeline,
            &[Some(&raw), Some(&o_out_signs), Some(&proj_ref)],
            &blocks.to_le_bytes(),
            u64::from(blocks) * 32,
            32,
        )
        .expect("finalize_simd_sk4 dispatch");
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

    // 2. Fused candidate pipeline: finalize_o_proj_and_dual_transform_sk4
    let hidden_cand = output_buffer(&device, width, CANARY);
    let transformed_cand = output_buffer(&device, width * 2 + 128, CANARY);

    let mut cand_encoder = MetalEncoder::new(&queue).expect("cand encoder");
    linear
        .encode_finalize_o_proj_and_dual_transform_sk4(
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
        .expect("encode finalize_o_proj_and_dual_transform_sk4");
    cand_encoder.commit_and_wait().expect("cand commit");

    // 3. Bit-exact assertions
    assert_eq!(
        contents(&hidden_cand, width),
        contents(&hidden_ref, width),
        "SK4 residual output differs at width={width}"
    );
    assert_eq!(
        contents(&transformed_cand, width * 2),
        contents(&transformed_ref, width * 2),
        "SK4 Gate/Up transform differs at width={width}"
    );
    assert!(
        contents(&transformed_cand, width * 2)
            .iter()
            .all(|value| *value != CANARY),
        "SK4 fused transform left an output unwritten at width={width}"
    );
    assert_eq!(
        contents(&transformed_cand, width * 2 + 128)[width * 2..],
        [CANARY; 128],
        "SK4 fused transform wrote past its dual output regions at width={width}"
    );
}

#[test]
fn fused_o_proj_dual_transform_matches_sequential_gpu_path() {
    run_case_sk2(128, 0x1234_5678);
    run_case_sk2(5376, 0x5eed_1029);
    run_case_sk4(128, 0x9876_5432);
    run_case_sk4(5376, 0x2468_ace0);
    run_case_nosk(128, 0x4321_8765);
    run_case_nosk(5376, 0x9201_deaf);
}

#[test]
fn fused_o_proj_dual_transform_sk4_fails_on_sabotage() {
    let result = std::panic::catch_unwind(|| {
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue();
        let width = 128;
        let blocks = (width / 128) as u32;

        let raw = float_buffer(&device, &float_values(width * 4, 0xcafe, 2.5));
        let o_out_signs = buffer(&device, &signs(width, 0xbeef, 0));
        let post_norm = buffer(&device, &values(width, 0x1111, 1.4));
        let residual = buffer(&device, &values(width, 0x2222, 1.2));
        let pre_norm = buffer(&device, &values(width, 0x3333, 1.3));
        let gate_signs = buffer(&device, &signs(width, 0x4444, 1));
        let up_signs = buffer(&device, &signs(width, 0x5555, 2));

        let linear = LinearKernels::shared().expect("linear kernels");

        let proj_ref = output_buffer(&device, width, CANARY);
        let hidden_ref = output_buffer(&device, width, CANARY);
        let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);

        let mut ref_encoder = MetalEncoder::new(&queue).expect("ref encoder");
        ref_encoder
            .dispatch_1d(
                &linear.finalize_simd_sk4_pipeline,
                &[Some(&raw), Some(&o_out_signs), Some(&proj_ref)],
                &blocks.to_le_bytes(),
                u64::from(blocks) * 32,
                32,
            )
            .expect("finalize_simd_sk4 dispatch");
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
            .encode_finalize_o_proj_and_dual_transform_sk4(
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
            .expect("encode finalize_o_proj_and_dual_transform_sk4");
        cand_encoder.commit_and_wait().expect("cand commit");

        // Sabotage: corrupt candidate output
        let mut corrupted = contents(&hidden_cand, width);
        corrupted[0] = corrupted[0] ^ 0x0001; // flip 1 bit
        assert_eq!(
            corrupted,
            contents(&hidden_ref, width),
            "Sabotage check: corrupted should differ from reference"
        );
    });
    assert!(
        result.is_err(),
        "Sabotage test must panic on corrupted output"
    );
}
