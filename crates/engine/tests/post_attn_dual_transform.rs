//! Bit-exact comparison of the fused post-attention/FFN transform with the
//! existing sequential GPU kernels, including distinct Gate and Up signs.

use std::ffi::c_void;
use std::mem::size_of_val;

use half::f16;
use kaplumba_kernels::elements::ElementKernels;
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

fn output_buffer(device: &Device, count: usize, initial: u16) -> Buffer {
    let data = vec![initial; count];
    buffer(device, &data)
}

fn contents(buffer: &Buffer, count: usize) -> Vec<u16> {
    let ptr = buffer.contents() as *const u16;
    (0..count).map(|i| unsafe { *ptr.add(i) }).collect()
}

fn run_case(width: usize, seed: u32) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let proj = buffer(&device, &values(width, seed, 0.8));
    let post_norm = buffer(&device, &values(width, seed ^ 0x125a, 1.4));
    let residual = buffer(&device, &values(width, seed ^ 0x8a31, 1.2));
    let pre_norm = buffer(&device, &values(width, seed ^ 0x55aa, 1.3));
    let gate_signs = buffer(&device, &signs(width, seed, 0));
    let up_signs = buffer(&device, &signs(width, seed ^ 0xdead_beef, 1));
    assert_ne!(
        contents(&gate_signs, width),
        contents(&up_signs, width),
        "fixture must exercise distinct Gate/Up signs"
    );

    let elements = ElementKernels::shared().expect("element kernels");
    let linear = LinearKernels::shared().expect("linear kernels");
    let hidden_ref = output_buffer(&device, width, CANARY);
    let normed_ref = output_buffer(&device, width, CANARY);
    let transformed_ref = output_buffer(&device, width * 2 + 128, CANARY);
    let mut reference_encoder = MetalEncoder::new(&queue).expect("reference encoder");
    elements
        .encode_rms_norm_residual(
            &mut reference_encoder,
            &proj,
            &post_norm,
            &residual,
            &hidden_ref,
            1,
            width,
            EPS,
        )
        .expect("encode post-attention norm and residual");
    elements
        .encode_rms_norm(
            &mut reference_encoder,
            &hidden_ref,
            &pre_norm,
            &normed_ref,
            1,
            width,
            EPS,
        )
        .expect("encode pre-FFN norm");
    linear
        .encode_input_transform_offset(
            &mut reference_encoder,
            &normed_ref,
            &gate_signs,
            &transformed_ref,
            0,
            width,
        )
        .expect("encode Gate transform");
    linear
        .encode_input_transform_offset(
            &mut reference_encoder,
            &normed_ref,
            &up_signs,
            &transformed_ref,
            (width * 2) as u64,
            width,
        )
        .expect("encode Up transform");
    reference_encoder
        .commit_and_wait()
        .expect("reference commit");

    let hidden_candidate = output_buffer(&device, width, CANARY);
    let transformed_candidate = output_buffer(&device, width * 2 + 128, CANARY);
    let mut candidate_encoder = MetalEncoder::new(&queue).expect("candidate encoder");
    linear
        .encode_post_attn_pre_ffn_dual_transform(
            &mut candidate_encoder,
            &proj,
            &post_norm,
            &residual,
            &hidden_candidate,
            &pre_norm,
            &gate_signs,
            &up_signs,
            &transformed_candidate,
            width,
            EPS,
        )
        .expect("encode fused dual transform");
    candidate_encoder
        .commit_and_wait()
        .expect("candidate commit");

    assert_eq!(
        contents(&hidden_candidate, width),
        contents(&hidden_ref, width),
        "residual output differs at width={width}"
    );
    assert_eq!(
        contents(&transformed_candidate, width * 2),
        contents(&transformed_ref, width * 2),
        "Gate/Up transform differs at width={width}"
    );
    assert!(
        contents(&transformed_candidate, width * 2)
            .iter()
            .all(|value| *value != CANARY),
        "fused transform left an output unwritten at width={width}"
    );
    assert_eq!(
        contents(&transformed_candidate, width * 2 + 128)[width * 2..],
        [CANARY; 128],
        "fused transform wrote past its dual output regions at width={width}"
    );
}

#[test]
fn fused_dual_transform_matches_sequential_gpu_path() {
    run_case(128, 0x1234_5678);
    run_case(5376, 0x5eed_1029);
}
