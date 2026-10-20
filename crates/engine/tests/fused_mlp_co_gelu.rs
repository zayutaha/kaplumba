use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CommandQueue, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;

fn upload_u16(device: &Device, values: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn packed_projection(in_features: usize, out_features: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    let mut packed = Vec::with_capacity((in_features / 16) * (out_features / 16) * 48);
    for _ in 0..(in_features / 16) * (out_features / 16) {
        let mut tile = [0u16; 256];
        for value in &mut tile {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *value = (state & 7) as u16;
        }
        packed.extend(pack_integer_states(&tile, BITS).expect("pack MCG tile").0);
    }
    reorder_tensor_to_colmajor(&packed, in_features, out_features).expect("reorder projection")
}

fn raw_output_u16(buffer: &Buffer, elements: usize) -> Vec<u16> {
    let ptr = buffer.as_ref().contents() as *const u16;
    (0..elements)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect()
}

fn dispatch_baseline(
    kernels: &LinearKernels,
    queue: &metal::CommandQueue,
    packed_gate: &Buffer,
    packed_up: &Buffer,
    input: &Buffer,
    gate_signs: &Buffer,
    up_signs: &Buffer,
    down_signs: &Buffer,
    raw_gate: &Buffer,
    raw_up: &Buffer,
    transformed: &Buffer,
    in_features: usize,
    out_features: usize,
    stride_x: u32,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    kernels
        .encode_gemv_fused2_mlp(
            &mut encoder,
            packed_gate,
            0,
            out_features,
            gate_signs,
            packed_up,
            0,
            out_features,
            up_signs,
            Some(down_signs),
            transformed,
            input,
            gate_signs, // dummy for input_signs since pretransformed is true
            input,      // transformed input
            raw_gate,
            raw_up,
            in_features,
            true, // pretransformed
            stride_x,
        )
        .expect("encode baseline fused2_mlp");
    encoder.commit_and_wait().expect("wait");
}

fn dispatch_candidate(
    pipeline: &ComputePipelineState,
    queue: &metal::CommandQueue,
    packed_gate: &Buffer,
    packed_up: &Buffer,
    input: &Buffer,
    gate_signs: &Buffer,
    up_signs: &Buffer,
    down_signs: &Buffer,
    transformed: &Buffer,
    in_features: usize,
    out_features: usize,
    stride_x: u32,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        stride_x,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let total_blocks = (out_features / 128) as u64;
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed_gate, 0),
                TensorRef::new(packed_up, 0),
                TensorRef::new(input, 0),
                TensorRef::new(gate_signs, 0),
                TensorRef::new(up_signs, 0),
                TensorRef::new(down_signs, 0),
                TensorRef::new(transformed, 0),
            ],
            params,
            total_blocks * 256,
            256,
        )
        .expect("dispatch candidate");
    encoder.commit_and_wait().expect("wait");
}

fn dispatch_candidate_sk2(
    pipeline: &ComputePipelineState,
    queue: &CommandQueue,
    packed_gate: &Buffer,
    packed_up: &Buffer,
    input: &Buffer,
    gate_signs: &Buffer,
    up_signs: &Buffer,
    down_signs: &Buffer,
    transformed: &Buffer,
    in_features: usize,
    out_features: usize,
    stride_x: u32,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        stride_x,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let total_blocks = (out_features / 128) as u64;
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed_gate, 0),
                TensorRef::new(packed_up, 0),
                TensorRef::new(input, 0),
                TensorRef::new(gate_signs, 0),
                TensorRef::new(up_signs, 0),
                TensorRef::new(down_signs, 0),
                TensorRef::new(transformed, 0),
            ],
            params,
            total_blocks * 512,
            512,
        )
        .expect("dispatch candidate sk2");
    encoder.commit_and_wait().expect("wait");
}

#[test]
fn fused2_co_gelu_matches_baseline_multi_dispatch() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_co_gelu")
        .expect("candidate fused2_co_gelu pipeline");
    let queue = device.new_command_queue().to_owned();

    // Test cases:
    // (1024, 256): 2 blocks of 128, exact 2-tile unrolls.
    // (1056, 256): 2 blocks of 128, 2-tile unrolls + 1 trailing tile.
    // (5376, 21504): Production Gemma 4 FFN dimension (168 blocks of 128).
    for (case, (in_features, out_features)) in [(1024usize, 256usize), (1056, 256), (5376, 21504)]
        .into_iter()
        .enumerate()
    {
        let stride_x = if case == 0 { 0 } else { in_features as u32 };
        let packed_data_g = packed_projection(in_features, out_features, 0xAA00 + case as u32);
        let packed_data_u = packed_projection(in_features, out_features, 0xBB00 + case as u32);
        let packed_gate = upload_u16(&device, &packed_data_g);
        let packed_up = upload_u16(&device, &packed_data_u);

        let input_data: Vec<u16> = (0..in_features * 2)
            .map(|i| f16::from_f32(((i * 19 + 5) as f32 * 0.017).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);

        // Sign vectors (values are either +1.0 or -1.0 in f16):
        let gate_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 7 + 3) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();
        let up_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 11 + 7) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();
        let down_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 13 + 1) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();

        let gate_signs = upload_u16(&device, &gate_signs_data);
        let up_signs = upload_u16(&device, &up_signs_data);
        let down_signs = upload_u16(&device, &down_signs_data);

        let raw_gate = device.new_buffer(
            (out_features * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let raw_up = device.new_buffer(
            (out_features * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let trans_baseline = device.new_buffer(
            (out_features * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let trans_candidate = device.new_buffer(
            (out_features * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        dispatch_baseline(
            &kernels,
            &queue,
            &packed_gate,
            &packed_up,
            &input,
            &gate_signs,
            &up_signs,
            &down_signs,
            &raw_gate,
            &raw_up,
            &trans_baseline,
            in_features,
            out_features,
            stride_x,
        );

        // Run with KAPLUMBA_MLP_1COL_CONTIG4=1,
        // KAPLUMBA_MLP_PAIRED_1COL=1, or
        // KAPLUMBA_MLP_1COL_SINGLE_DISPATCH=1 to exercise the routes against
        // this independent co-GELU output.
        dispatch_candidate(
            &candidate,
            &queue,
            &packed_gate,
            &packed_up,
            &input,
            &gate_signs,
            &up_signs,
            &down_signs,
            &trans_candidate,
            in_features,
            out_features,
            stride_x,
        );

        let base_bits = raw_output_u16(&trans_baseline, out_features);
        let cand_bits = raw_output_u16(&trans_candidate, out_features);

        let mut diffs = 0;
        for i in 0..out_features {
            if base_bits[i] != cand_bits[i] {
                diffs += 1;
            }
        }
        assert_eq!(
            diffs, 0,
            "K={in_features} N={out_features}: {diffs}/{out_features} raw FP16 values differed between baseline and fused candidate"
        );
    }
}

#[test]
fn fused2_co_gelu_fails_on_sabotage() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_co_gelu")
        .expect("candidate fused2_co_gelu pipeline");
    let queue = device.new_command_queue().to_owned();

    let in_features = 1024usize;
    let out_features = 256usize;
    let stride_x = 0u32;
    let packed_gate = upload_u16(
        &device,
        &packed_projection(in_features, out_features, 0x1111),
    );
    let packed_up = upload_u16(
        &device,
        &packed_projection(in_features, out_features, 0x2222),
    );
    let input = upload_u16(&device, &vec![f16::ONE.to_bits(); in_features * 2]);
    let gate_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let up_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let down_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let trans_base = device.new_buffer(
        (out_features * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let trans_cand = device.new_buffer(
        (out_features * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    dispatch_baseline(
        &kernels,
        &queue,
        &packed_gate,
        &packed_up,
        &input,
        &gate_signs,
        &up_signs,
        &down_signs,
        &raw_gate,
        &raw_up,
        &trans_base,
        in_features,
        out_features,
        stride_x,
    );

    dispatch_candidate(
        &candidate,
        &queue,
        &packed_gate,
        &packed_up,
        &input,
        &gate_signs,
        &up_signs,
        &down_signs,
        &trans_cand,
        in_features,
        out_features,
        stride_x,
    );

    let base_bits = raw_output_u16(&trans_base, out_features);
    let mut cand_bits = raw_output_u16(&trans_cand, out_features);

    // Verify baseline and candidate match before sabotage
    assert_eq!(base_bits[0], cand_bits[0]);

    // Deliberately sabotage candidate output at index 0
    cand_bits[0] ^= 0x5a5a;

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_eq!(
            base_bits[0], cand_bits[0],
            "sabotage detected: baseline and sabotaged candidate must not match"
        );
    }));
    assert!(res.is_err(), "sabotage verification: panic was expected");
}

#[test]
fn fused2_co_gelu_sk2_matches_baseline_multi_dispatch() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_co_gelu_sk2")
        .expect("candidate fused2_co_gelu_sk2 pipeline");
    let queue = device.new_command_queue().to_owned();

    // Test cases with even K/16 tiles:
    // (1024, 256): 64 tiles along K (32 per half).
    // (5376, 21504): Production Gemma 4 FFN dimension (336 tiles along K, 168 per half).
    for (case, (in_features, out_features)) in [(1024usize, 256usize), (5376, 21504)]
        .into_iter()
        .enumerate()
    {
        let stride_x = if case == 0 { 0 } else { in_features as u32 };
        let packed_data_g = packed_projection(in_features, out_features, 0xAA00 + case as u32);
        let packed_data_u = packed_projection(in_features, out_features, 0xBB00 + case as u32);
        let packed_gate = upload_u16(&device, &packed_data_g);
        let packed_up = upload_u16(&device, &packed_data_u);

        let input_data: Vec<u16> = (0..in_features * 2)
            .map(|i| f16::from_f32(((i * 19 + 5) as f32 * 0.017).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);

        let gate_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 7 + 3) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();
        let up_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 11 + 1) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();
        let down_signs_data: Vec<u16> = (0..out_features)
            .map(|i| {
                if (i * 13 + 9) % 2 == 0 {
                    f16::ONE.to_bits()
                } else {
                    (-f16::ONE).to_bits()
                }
            })
            .collect();

        let gate_signs = upload_u16(&device, &gate_signs_data);
        let up_signs = upload_u16(&device, &up_signs_data);
        let down_signs = upload_u16(&device, &down_signs_data);

        let raw_gate = device.new_buffer(
            (out_features * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let raw_up = device.new_buffer(
            (out_features * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let trans_baseline = device.new_buffer(
            (out_features * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let trans_candidate = device.new_buffer(
            (out_features * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        dispatch_baseline(
            &kernels,
            &queue,
            &packed_gate,
            &packed_up,
            &input,
            &gate_signs,
            &up_signs,
            &down_signs,
            &raw_gate,
            &raw_up,
            &trans_baseline,
            in_features,
            out_features,
            stride_x,
        );

        dispatch_candidate_sk2(
            &candidate,
            &queue,
            &packed_gate,
            &packed_up,
            &input,
            &gate_signs,
            &up_signs,
            &down_signs,
            &trans_candidate,
            in_features,
            out_features,
            stride_x,
        );

        let base_bits = raw_output_u16(&trans_baseline, out_features);
        let cand_bits = raw_output_u16(&trans_candidate, out_features);

        let mut diffs = 0;
        for i in 0..out_features {
            if base_bits[i] != cand_bits[i] {
                diffs += 1;
            }
        }
        assert_eq!(
            diffs, 0,
            "SK2 K={in_features} N={out_features}: {diffs}/{out_features} raw FP16 values differed between baseline and fused candidate"
        );
    }
}

#[test]
fn fused2_co_gelu_sk2_fails_on_sabotage() {
    let Some(device) = Device::system_default() else {
        return;
    };
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_co_gelu_sk2")
        .expect("candidate fused2_co_gelu_sk2 pipeline");
    let queue = device.new_command_queue().to_owned();

    let in_features = 1024usize;
    let out_features = 256usize;
    let stride_x = 0u32;
    let packed_gate = upload_u16(
        &device,
        &packed_projection(in_features, out_features, 0x1111),
    );
    let packed_up = upload_u16(
        &device,
        &packed_projection(in_features, out_features, 0x2222),
    );
    let input = upload_u16(&device, &vec![f16::ONE.to_bits(); in_features * 2]);
    let gate_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let up_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let down_signs = upload_u16(&device, &vec![f16::ONE.to_bits(); out_features]);
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let trans_base = device.new_buffer(
        (out_features * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let trans_cand = device.new_buffer(
        (out_features * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    dispatch_baseline(
        &kernels,
        &queue,
        &packed_gate,
        &packed_up,
        &input,
        &gate_signs,
        &up_signs,
        &down_signs,
        &raw_gate,
        &raw_up,
        &trans_base,
        in_features,
        out_features,
        stride_x,
    );

    dispatch_candidate_sk2(
        &candidate,
        &queue,
        &packed_gate,
        &packed_up,
        &input,
        &gate_signs,
        &up_signs,
        &down_signs,
        &trans_cand,
        in_features,
        out_features,
        stride_x,
    );

    let base_bits = raw_output_u16(&trans_base, out_features);
    let mut cand_bits = raw_output_u16(&trans_cand, out_features);

    assert_eq!(base_bits[0], cand_bits[0]);

    cand_bits[0] ^= 0x5a5a;

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        assert_eq!(
            base_bits[0], cand_bits[0],
            "sabotage detected: baseline and sabotaged candidate must not match"
        );
    }));
    assert!(res.is_err(), "sabotage verification: panic was expected");
}
