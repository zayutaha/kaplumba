//! Exact parity for the combined input RMSNorm and distinct Q/K/V transforms.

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

fn signs(width: usize, seed: u32) -> Vec<u16> {
    (0..width)
        .map(|i| {
            f16::from_f32(if ((i * 17) ^ seed as usize) % 3 == 0 {
                -1.0
            } else {
                1.0
            })
            .to_bits()
        })
        .collect()
}

fn buffer(device: &Device, values: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr() as *const c_void,
        size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn output(device: &Device, count: usize) -> Buffer {
    buffer(device, &vec![CANARY; count])
}

fn read(buffer: &Buffer, count: usize) -> Vec<u16> {
    let ptr = buffer.contents() as *const u16;
    (0..count).map(|i| unsafe { *ptr.add(i) }).collect()
}

fn run_case(width: usize, seed: u32, with_v: bool) {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let input = buffer(&device, &values(width, seed, 0.8));
    let norm = buffer(&device, &values(width, seed ^ 0x1234, 1.4));
    let q_signs = buffer(&device, &signs(width, seed));
    let k_signs = buffer(&device, &signs(width, seed ^ 0xdead));
    let v_signs = with_v.then(|| buffer(&device, &signs(width, seed ^ 0xbeef)));
    assert_ne!(
        read(&q_signs, width),
        read(&k_signs, width),
        "Q/K signs must differ"
    );

    let elements = ElementKernels::shared().expect("element kernels");
    let linear = LinearKernels::shared().expect("linear kernels");
    let normed_ref = output(&device, width);
    let transformed_ref = output(&device, width * 3 + 64);
    let mut reference = MetalEncoder::new(&queue).expect("reference encoder");
    elements
        .encode_rms_norm(&mut reference, &input, &norm, &normed_ref, 1, width, EPS)
        .expect("encode reference norm");
    for (offset, signs) in [Some(&q_signs), Some(&k_signs), v_signs.as_ref()]
        .into_iter()
        .enumerate()
    {
        if let Some(signs) = signs {
            linear
                .encode_input_transform_offset(
                    &mut reference,
                    &normed_ref,
                    signs,
                    &transformed_ref,
                    (offset * width * 2) as u64,
                    width,
                )
                .expect("encode reference transform");
        }
    }
    reference.commit_and_wait().expect("reference commit");

    let normed_candidate = output(&device, width);
    let transformed_candidate = output(&device, width * 3 + 64);
    let mut candidate = MetalEncoder::new(&queue).expect("candidate encoder");
    linear
        .encode_input_norm_and_qkv_multi_transform(
            &mut candidate,
            &input,
            &norm,
            &q_signs,
            &k_signs,
            v_signs.as_ref(),
            &normed_candidate,
            &transformed_candidate,
            width,
            EPS,
        )
        .expect("encode combined norm and transforms");
    candidate.commit_and_wait().expect("candidate commit");

    assert_eq!(
        read(&normed_candidate, width),
        read(&normed_ref, width),
        "norm mismatch width={width}"
    );
    assert_eq!(
        read(&transformed_candidate, width * 3),
        read(&transformed_ref, width * 3),
        "Q/K/V mismatch width={width} with_v={with_v}"
    );
    assert_eq!(
        read(&transformed_candidate, width * 3 + 64),
        read(&transformed_ref, width * 3 + 64),
        "output canary changed width={width} with_v={with_v}"
    );
}

#[test]
fn multi_transform_is_bit_exact_for_small_and_model_widths() {
    for (width, seed) in [(128, 0x1234), (5376, 0x9876)] {
        run_case(width, seed, true);
        run_case(width, seed ^ 0x7654, false);
    }
}
