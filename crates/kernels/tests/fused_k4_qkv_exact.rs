use half::f16;
use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::exl3::{Exl3Codebook, Exl3Rate};
use kaplumba_kernels::linear::{LinearEncodeRequest, LinearKernels};
use metal::{Buffer, Device, MTLResourceOptions};

const K: usize = 128;
const WIDTHS: [usize; 3] = [256, 128, 128];
const OFFSETS: [u64; 3] = [0, (K * 2) as u64, (K * 4) as u64];
const WEIGHT_OFFSET: u64 = 16;

fn buffer_from_u16(device: &Device, values: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        (std::mem::size_of_val(values)) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn packed(device: &Device, width: usize, seed: u32) -> Buffer {
    let words = (K * width / 4) + WEIGHT_OFFSET as usize / 2;
    let mut state = seed | 1;
    let data: Vec<u16> = (0..words)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            if i < WEIGHT_OFFSET as usize / 2 {
                0
            } else {
                state as u16
            }
        })
        .collect();
    buffer_from_u16(device, &data)
}

fn raw(device: &Device, width: usize) -> Buffer {
    let data = vec![f32::NAN; width];
    device.new_buffer_with_data(
        data.as_ptr().cast(),
        (data.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn half_output(device: &Device, width: usize) -> Buffer {
    buffer_from_u16(device, &vec![0; width])
}

fn raw_bits(buffer: &Buffer, width: usize) -> Vec<u32> {
    let ptr = buffer.contents().cast::<u32>();
    (0..width).map(|i| unsafe { ptr.add(i).read() }).collect()
}

fn half_bits(buffer: &Buffer, width: usize) -> Vec<u16> {
    let ptr = buffer.contents().cast::<u16>();
    (0..width).map(|i| unsafe { ptr.add(i).read() }).collect()
}

fn assert_same(label: &str, expected: &[u32], actual: &[u32]) {
    let mismatch = expected.iter().zip(actual).position(|(a, b)| a != b);
    if let Some(i) = mismatch {
        panic!(
            "{label}: raw mismatch at {i}: serial={} fused={}",
            expected[i], actual[i]
        );
    }
}

#[test]
fn fused_exact_k4_qkv_matches_serial_raw_and_final_bits_and_uses_v_route() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("linear kernels");

    let weights = [
        packed(&device, WIDTHS[0], 0x1020_3041),
        packed(&device, WIDTHS[1], 0x5060_7081),
        packed(&device, WIDTHS[2], 0x90a0_b0c1),
    ];
    let mut transformed_values = vec![0u16; K * 3];
    for projection in 0..3 {
        for i in 0..K {
            let value = ((i * 31 + projection * 97) % 2001) as f32 / 1000.0 - 1.0;
            transformed_values[projection * K + i] = f16::from_f32(value).to_bits();
        }
    }
    let transformed = buffer_from_u16(&device, &transformed_values);
    let signs = [
        buffer_from_u16(&device, &vec![f16::from_f32(1.0).to_bits(); WIDTHS[0]]),
        buffer_from_u16(&device, &vec![f16::from_f32(-1.0).to_bits(); WIDTHS[1]]),
        buffer_from_u16(&device, &vec![f16::from_f32(0.5).to_bits(); WIDTHS[2]]),
    ];
    let serial_raw: [Buffer; 3] = std::array::from_fn(|i| raw(&device, WIDTHS[i]));
    let serial_half: [Buffer; 3] = std::array::from_fn(|i| half_output(&device, WIDTHS[i]));
    let fused_raw: [Buffer; 3] = std::array::from_fn(|i| raw(&device, WIDTHS[i]));
    let fused_half: [Buffer; 3] = std::array::from_fn(|i| half_output(&device, WIDTHS[i]));

    let mut serial = MetalEncoder::new(&queue).expect("serial encoder");
    for i in 0..3 {
        kernels
            .encode_gemv_with_transformed_offset(
                &mut serial,
                LinearEncodeRequest {
                    packed: &weights[i],
                    packed_offset: WEIGHT_OFFSET,
                    perm_mode: 1,
                    input: &transformed,
                    input_signs: &signs[i],
                    output_signs: &signs[i],
                    transformed: &transformed,
                    raw: &serial_raw[i],
                    output: &serial_half[i],
                    in_features: K,
                    out_features: WIDTHS[i],
                    rate: Exl3Rate::Integer(4),
                    codebook: Exl3Codebook::Mcg,
                    pretransformed: true,
                },
                OFFSETS[i],
            )
            .expect("serial exact K4 GEMV");
    }
    assert_eq!(serial.dispatches_encoded(), 6, "three GEMVs + finalizers");
    serial.commit_and_wait().expect("serial completion");

    let mut fused = MetalEncoder::new(&queue).expect("fused encoder");
    kernels
        .encode_gemv_fused3_k4_exact(
            &mut fused,
            &weights[0],
            WEIGHT_OFFSET,
            WIDTHS[0],
            &signs[0],
            &fused_half[0],
            &weights[1],
            WEIGHT_OFFSET,
            WIDTHS[1],
            &signs[1],
            &fused_half[1],
            &weights[2],
            WEIGHT_OFFSET,
            WIDTHS[2],
            &signs[2],
            &fused_half[2],
            &transformed,
            OFFSETS[0],
            OFFSETS[1],
            OFFSETS[2],
            &fused_raw[0],
            &fused_raw[1],
            &fused_raw[2],
            K,
        )
        .expect("fused exact K4 GEMV");
    assert_eq!(fused.dispatches_encoded(), 2, "one GEMV + one finalizer");
    fused.commit_and_wait().expect("fused completion");

    for i in 0..3 {
        assert_same(
            &format!("projection {i}"),
            &raw_bits(&serial_raw[i], WIDTHS[i]),
            &raw_bits(&fused_raw[i], WIDTHS[i]),
        );
        assert_eq!(
            half_bits(&serial_half[i], WIDTHS[i]),
            half_bits(&fused_half[i], WIDTHS[i]),
            "projection {i} final FP16 bits",
        );
    }

    let wrong_raw: [Buffer; 3] = std::array::from_fn(|i| raw(&device, WIDTHS[i]));
    let wrong_half: [Buffer; 3] = std::array::from_fn(|i| half_output(&device, WIDTHS[i]));
    let mut wrong = MetalEncoder::new(&queue).expect("sabotage encoder");
    kernels
        .encode_gemv_fused3_k4_exact(
            &mut wrong,
            &weights[0],
            WEIGHT_OFFSET,
            WIDTHS[0],
            &signs[0],
            &wrong_half[0],
            &weights[1],
            WEIGHT_OFFSET,
            WIDTHS[1],
            &signs[1],
            &wrong_half[1],
            &weights[1],
            WEIGHT_OFFSET,
            WIDTHS[2],
            &signs[2],
            &wrong_half[2],
            &transformed,
            OFFSETS[0],
            OFFSETS[1],
            OFFSETS[2],
            &wrong_raw[0],
            &wrong_raw[1],
            &wrong_raw[2],
            K,
        )
        .expect("sabotaged route dispatch");
    wrong.commit_and_wait().expect("sabotaged route completion");
    assert_ne!(
        raw_bits(&serial_raw[2], WIDTHS[2]),
        raw_bits(&wrong_raw[2], WIDTHS[2]),
        "routing V through K must be caught by the comparator",
    );
}
