use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;
const NA: usize = 256;
const NB: usize = 64;
const NC: usize = 64;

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

fn raw_output_f32(buffer: &Buffer, elements: usize) -> Vec<u32> {
    let ptr = buffer.as_ref().contents() as *const f32;
    (0..elements)
        .map(|index| unsafe { ptr.add(index).read() }.to_bits())
        .collect()
}

fn output_half_bits(buffer: &Buffer, elements: usize) -> Vec<u16> {
    let ptr = buffer.as_ref().contents() as *const u16;
    (0..elements)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect()
}

fn dispatch_fused3_route(
    kernels: &LinearKernels,
    queue: &metal::CommandQueue,
    split_k: bool,
    packed: [&Buffer; 3],
    signs: [&Buffer; 3],
    outputs: [&Buffer; 3],
    input: &Buffer,
    raw: [&Buffer; 3],
    in_features: usize,
    widths: [usize; 3],
    stride_x: u32,
) {
    let previous_no_split = std::env::var_os("KAPLUMBA_NO_QKV_SK2");
    let previous_force_split = std::env::var_os("KAPLUMBA_USE_SK");
    unsafe {
        std::env::remove_var("KAPLUMBA_USE_SK");
        if split_k {
            std::env::remove_var("KAPLUMBA_NO_QKV_SK2");
        } else {
            std::env::set_var("KAPLUMBA_NO_QKV_SK2", "1");
        }
    }
    let mut encoder = MetalEncoder::new(queue).expect("QKV route encoder");
    let result = kernels.encode_gemv_fused3(
        &mut encoder,
        packed[0],
        0,
        widths[0],
        signs[0],
        outputs[0],
        packed[1],
        0,
        widths[1],
        signs[1],
        outputs[1],
        packed[2],
        0,
        widths[2],
        signs[2],
        outputs[2],
        input,
        input,
        input,
        raw[0],
        raw[1],
        raw[2],
        in_features,
        true,
        stride_x,
    );
    unsafe {
        match previous_no_split {
            Some(value) => std::env::set_var("KAPLUMBA_NO_QKV_SK2", value),
            None => std::env::remove_var("KAPLUMBA_NO_QKV_SK2"),
        }
        match previous_force_split {
            Some(value) => std::env::set_var("KAPLUMBA_USE_SK", value),
            None => std::env::remove_var("KAPLUMBA_USE_SK"),
        }
    }
    result.expect("encode QKV route");
    encoder.commit_and_wait().expect("wait for QKV route");
}

fn baseline_fused3_sk2_pipeline(device: &Device) -> ComputePipelineState {
    let baseline_body = r#"kernel void linear_gemv_ishizuki_k3_fused3_sk2_baseline(
    const device ushort *packed_a [[buffer(0)]],
    const device ushort *packed_b [[buffer(1)]],
    const device ushort *packed_c [[buffer(2)]],
    const device half *x [[buffer(3)]],
    device float *y_a [[buffer(4)]],
    device float *y_b [[buffer(5)]],
    device float *y_c [[buffer(6)]],
    constant const uint *shape [[buffer(7)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]]) {
    constexpr uint KA = 3u;
    constexpr int CB = 1;
    constexpr uint RING = 256u * KA;
    constexpr uint WORDS = RING / 32u;
    const uint K = shape[0];
    const uint N_a = shape[1];
    const uint N_b = shape[2];
    const uint N_c = shape[3];
    const uint tiles_a = N_a / 16u;
    const uint tiles_b = N_b / 16u;
    const uint tiles_c = N_c / 16u;
    const uint total_tiles = tiles_a + tiles_b + tiles_c;
    const uint tiles_k = K / 16u;
    constexpr int SG = 8;
    constexpr uint SK = 2u;
    threadgroup float red[SG][16];
    const uint r0 = (lane % 4u) * 2u;

    const uint lo0 = (lane * 8u + 1u) * 3u + RING - 16u;
    const uint sh0 = lo0 % 32u;
    const uint rsh0 = 32u - sh0;
    const uint hi0 = lo0 / 32u;
    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;
    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;

    const uint tg_tile = tgid % total_tiles;
    const uint sk = tgid / total_tiles;
    if (sk >= SK) return;

    const device ushort *packed;
    device float *y;
    uint tn;
    uint N_curr;

    if (tg_tile < tiles_a) {
        packed = packed_a;
        y = y_a;
        tn = tg_tile;
        N_curr = N_a;
    } else if (tg_tile < tiles_a + tiles_b) {
        packed = packed_b;
        y = y_b;
        tn = tg_tile - tiles_a;
        N_curr = N_b;
    } else {
        packed = packed_c;
        y = y_c;
        tn = tg_tile - (tiles_a + tiles_b);
        N_curr = N_c;
        if (tn >= tiles_c) return;
    }

    const uint stride_x = shape[4];
    const device half *x_cur = (stride_x == 0u) ? x : (
        (tg_tile < tiles_a) ? x : (
            (tg_tile < tiles_a + tiles_b) ? (x + stride_x) : (x + 2u * stride_x)
        )
    );

    const uint k_per_split = ((tiles_k / SK) / 32u) * 32u;
    const uint k_start = sk * k_per_split;
    const uint k_end = (sk == SK - 1u) ? tiles_k : (k_start + k_per_split);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
    const uint stride = WORDS;

    const uint step = SG * 4u;
    const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;

    uint tk = k_start + sg * 4u;
    for (; tk < k_unroll_end; tk += step) {
        const device uint *t0 = column + (tk + 0u) * stride;
        const device uint *t1 = column + (tk + 1u) * stride;
        const device uint *t2 = column + (tk + 2u) * stride;
        const device uint *t3 = column + (tk + 3u) * stride;

        const device half *xr0 = x_cur + (tk + 0u) * 16u + r0;
        const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);
        const device half *xr1 = x_cur + (tk + 1u) * 16u + r0;
        const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);
        const device half *xr2 = x_cur + (tk + 2u) * 16u + r0;
        const float p20 = float(xr2[0]), p21 = float(xr2[1]), p22 = float(xr2[8]), p23 = float(xr2[9]);
        const device half *xr3 = x_cur + (tk + 3u) * 16u + r0;
        const float p30 = float(xr3[0]), p31 = float(xr3[1]), p32 = float(xr3[8]), p33 = float(xr3[9]);

        float v[8];

        extract_v_mcg_32_scalar(t0[j0], t0[j1], sh0, rsh0, v);
        acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
        acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];

        extract_v_mcg_32_scalar(t1[j0], t1[j1], sh0, rsh0, v);
        acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
        acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

        extract_v_mcg_32_scalar(t2[j0], t2[j1], sh0, rsh0, v);
        acc0 += p20 * v[0] + p21 * v[1] + p22 * v[2] + p23 * v[3];
        acc1 += p20 * v[4] + p21 * v[5] + p22 * v[6] + p23 * v[7];

        extract_v_mcg_32_scalar(t3[j0], t3[j1], sh0, rsh0, v);
        acc0 += p30 * v[0] + p31 * v[1] + p32 * v[2] + p33 * v[3];
        acc1 += p30 * v[4] + p31 * v[5] + p32 * v[6] + p33 * v[7];
    }

    for (tk = k_unroll_end + sg; tk < k_end; tk += SG) {
        const device uint *t0 = column + tk * stride;
        const device half *xr0 = x_cur + tk * 16u + r0;
        const float p0 = float(xr0[0]), p1 = float(xr0[1]), p2 = float(xr0[8]), p3 = float(xr0[9]);
        float v[8];
        extract_v_mcg_32_scalar(t0[j0], t0[j1], sh0, rsh0, v);
        acc0 += p0 * v[0] + p1 * v[1] + p2 * v[2] + p3 * v[3];
        acc1 += p0 * v[4] + p1 * v[5] + p2 * v[6] + p3 * v[7];
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    acc1 += simd_shuffle_xor(acc1, 2u);
    if (lane % 4u == 0u) {
        red[sg][lane / 4u] = acc0;
        red[sg][lane / 4u + 8u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < 16u) {
        float sum = 0.0f;
        for (int g = 0; g < SG; ++g) {
            sum += red[g][lid];
        }
        y[(sk * N_curr) + tn * 16u + lid] = sum;
    }
}
"#;

    let combined = format!(
        "{}\n{}\n{}",
        include_str!("../../kernels/src/linear.metal"),
        include_str!("../../kernels/src/linear_repacked.metal"),
        baseline_body
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile reconstructed baseline library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused3_sk2_baseline", None)
        .expect("baseline entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile baseline pipeline")
}

fn dispatch_fused3_sk2(
    pipeline: &ComputePipelineState,
    queue: &metal::CommandQueue,
    packed_a: &Buffer,
    packed_b: &Buffer,
    packed_c: &Buffer,
    input: &Buffer,
    raw_output_a: &Buffer,
    raw_output_b: &Buffer,
    raw_output_c: &Buffer,
    in_features: usize,
    na: usize,
    nb: usize,
    nc: usize,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    let shape = [
        in_features as u32,
        na as u32,
        nb as u32,
        nc as u32,
        0u32, // stride_x = 0
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let total_tiles = (na / 16) + (nb / 16) + (nc / 16);
    let groups = (total_tiles as u64) * 2;
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed_a, 0),
                TensorRef::new(packed_b, 0),
                TensorRef::new(packed_c, 0),
                TensorRef::new(input, 0),
                TensorRef::new(raw_output_a, 0),
                TensorRef::new(raw_output_b, 0),
                TensorRef::new(raw_output_c, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("dispatch");
    encoder.commit_and_wait().expect("wait");
}

#[test]
fn fused3_sk2_indexed_quad_words_match_baseline_split_partials() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let baseline = baseline_fused3_sk2_pipeline(&device);
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2")
        .expect("candidate fused3_sk2 pipeline");
    let queue = device.new_command_queue().to_owned();

    // Test cases:
    // 1024: exact 4-unroll trips (k_per_split = 32), 0 trailing tiles.
    // 1056: unroll trips + 2 trailing tiles on sk=1.
    // 5376: production qkv_proj K dimension (5 unroll trips + 16 trailing tiles on sk=1).
    for (case, in_features) in [1024usize, 1056, 5376].into_iter().enumerate() {
        let packed_data_a = packed_projection(in_features, NA, 0x1111 + case as u32);
        let packed_data_b = packed_projection(in_features, NB, 0x2222 + case as u32);
        let packed_data_c = packed_projection(in_features, NC, 0x3333 + case as u32);

        let packed_a = upload_u16(&device, &packed_data_a);
        let packed_b = upload_u16(&device, &packed_data_b);
        let packed_c = upload_u16(&device, &packed_data_c);

        let input_data: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 17 + 11) as f32 * 0.013).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);

        // Buffers hold 2 splits of N f32 values:
        let raw_base_a =
            device.new_buffer((NA * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_a =
            device.new_buffer((NA * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_base_b =
            device.new_buffer((NB * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_b =
            device.new_buffer((NB * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_base_c =
            device.new_buffer((NC * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_c =
            device.new_buffer((NC * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);

        dispatch_fused3_sk2(
            &baseline,
            &queue,
            &packed_a,
            &packed_b,
            &packed_c,
            &input,
            &raw_base_a,
            &raw_base_b,
            &raw_base_c,
            in_features,
            NA,
            NB,
            NC,
        );
        dispatch_fused3_sk2(
            &candidate,
            &queue,
            &packed_a,
            &packed_b,
            &packed_c,
            &input,
            &raw_cand_a,
            &raw_cand_b,
            &raw_cand_c,
            in_features,
            NA,
            NB,
            NC,
        );

        for (name, base_buf, cand_buf, n_elems) in [
            ("A", &raw_base_a, &raw_cand_a, NA * 2),
            ("B", &raw_base_b, &raw_cand_b, NB * 2),
            ("C", &raw_base_c, &raw_cand_c, NC * 2),
        ] {
            let base_f32 = raw_output_f32(base_buf, n_elems);
            let cand_f32 = raw_output_f32(cand_buf, n_elems);
            let mut diffs = 0;
            for i in 0..n_elems {
                if base_f32[i] != cand_f32[i] {
                    diffs += 1;
                }
            }
            assert_eq!(
                diffs, 0,
                "K={in_features} proj={name}: {diffs}/{n_elems} split partials differed between baseline and candidate"
            );
        }
    }
}

#[test]
fn fused3_split_and_nonsplit_routes_match_final_fp16_and_detect_stride_mutation() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, widths)) in [
        (256usize, [256usize, 128usize, 128usize]),
        (5_376usize, [8_192usize, 4_096usize, 4_096usize]),
    ]
    .into_iter()
    .enumerate()
    {
        let packed_data = [
            packed_projection(in_features, widths[0], 0x7311 + case as u32),
            packed_projection(in_features, widths[1], 0x8a27 + case as u32),
            packed_projection(in_features, widths[2], 0xb3d9 + case as u32),
        ];
        let packed = [
            upload_u16(&device, &packed_data[0]),
            upload_u16(&device, &packed_data[1]),
            upload_u16(&device, &packed_data[2]),
        ];
        let input_data: Vec<u16> = (0..=in_features)
            .map(|i| f16::from_f32(((i * 19 + 3) as f32 * 0.017).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);
        let signs = widths.map(|width| {
            let ones = vec![f16::from_f32(1.0).to_bits(); width];
            upload_u16(&device, &ones)
        });
        let outputs = widths.map(|width| {
            let buffer =
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = buffer.as_ref().contents() as *mut u16;
            for i in 0..width {
                unsafe { ptr.add(i).write(0x7e00) };
            }
            buffer
        });
        let raw = widths.map(|width| {
            device.new_buffer(
                (width * 2 * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        });

        dispatch_fused3_route(
            &kernels,
            &queue,
            true,
            [&packed[0], &packed[1], &packed[2]],
            [&signs[0], &signs[1], &signs[2]],
            [&outputs[0], &outputs[1], &outputs[2]],
            &input,
            [&raw[0], &raw[1], &raw[2]],
            in_features,
            widths,
            0,
        );
        let split_bits = [
            output_half_bits(&outputs[0], widths[0]),
            output_half_bits(&outputs[1], widths[1]),
            output_half_bits(&outputs[2], widths[2]),
        ];

        let outputs_nonsplit = widths.map(|width| {
            let buffer =
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = buffer.as_ref().contents() as *mut u16;
            for i in 0..width {
                unsafe { ptr.add(i).write(0x7e00) };
            }
            buffer
        });
        dispatch_fused3_route(
            &kernels,
            &queue,
            false,
            [&packed[0], &packed[1], &packed[2]],
            [&signs[0], &signs[1], &signs[2]],
            [
                &outputs_nonsplit[0],
                &outputs_nonsplit[1],
                &outputs_nonsplit[2],
            ],
            &input,
            [&raw[0], &raw[1], &raw[2]],
            in_features,
            widths,
            0,
        );
        let nonsplit_bits = [
            output_half_bits(&outputs_nonsplit[0], widths[0]),
            output_half_bits(&outputs_nonsplit[1], widths[1]),
            output_half_bits(&outputs_nonsplit[2], widths[2]),
        ];
        for projection in 0..3 {
            assert!(
                nonsplit_bits[projection]
                    .iter()
                    .all(|bits| f16::from_bits(*bits).is_finite()),
                "non-split route left QKV projection {projection} unwritten at case {case}"
            );
            assert_eq!(
                nonsplit_bits[projection], split_bits[projection],
                "finalized fp16 differs for QKV projection {projection} at K={in_features}"
            );
        }

        if case == 0 {
            let bad_outputs = widths.map(|width| {
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared)
            });
            dispatch_fused3_route(
                &kernels,
                &queue,
                false,
                [&packed[0], &packed[1], &packed[2]],
                [&signs[0], &signs[1], &signs[2]],
                [&bad_outputs[0], &bad_outputs[1], &bad_outputs[2]],
                &input,
                [&raw[0], &raw[1], &raw[2]],
                in_features,
                widths,
                1,
            );
            assert_ne!(
                output_half_bits(&bad_outputs[1], widths[1]),
                nonsplit_bits[1],
                "fail-first stride mutation unexpectedly preserved K projection"
            );
            assert_ne!(
                output_half_bits(&bad_outputs[2], widths[2]),
                nonsplit_bits[2],
                "fail-first stride mutation unexpectedly preserved V projection"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after finalized fp16 parity passes"]
fn fused3_split_vs_nonsplit_qkv_streaming_microbenchmark() {
    const K: usize = 5_376;
    const WIDTHS: [usize; 3] = [8_192, 4_096, 4_096];
    const ROTATIONS: usize = 4;
    const REPS: usize = 128;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let mut state = 0x629d_3a17u32;
    let mut make_weights = |width: usize| {
        let mut words = Vec::with_capacity((K / 16) * (width / 16) * 48);
        for _ in 0..(K / 16) * (width / 16) * 48 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weight_sets: Vec<[Buffer; 3]> = (0..ROTATIONS)
        .map(|_| {
            [
                make_weights(WIDTHS[0]),
                make_weights(WIDTHS[1]),
                make_weights(WIDTHS[2]),
            ]
        })
        .collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let input_signs = upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); K]);
    let signs: [Buffer; 3] =
        WIDTHS.map(|width| upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); width]));
    let outputs: [Buffer; 3] = WIDTHS
        .map(|width| device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared));
    let raw: [Buffer; 3] = WIDTHS.map(|width| {
        device.new_buffer(
            (width * 2 * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    });

    let run_batch = |split_k: bool, sample: usize, label: &str| {
        let previous_no_split = std::env::var_os("KAPLUMBA_NO_QKV_SK2");
        let previous_force_split = std::env::var_os("KAPLUMBA_USE_SK");
        unsafe {
            std::env::remove_var("KAPLUMBA_USE_SK");
            if split_k {
                std::env::remove_var("KAPLUMBA_NO_QKV_SK2");
            } else {
                std::env::set_var("KAPLUMBA_NO_QKV_SK2", "1");
            }
        }
        let mut encoder = MetalEncoder::new(&queue).expect("QKV benchmark encoder");
        encoder.set_max_dispatches(u32::MAX);
        for i in 0..REPS {
            let weights = &weight_sets[(i + sample * REPS) % ROTATIONS];
            kernels
                .encode_gemv_fused3(
                    &mut encoder,
                    &weights[0],
                    0,
                    WIDTHS[0],
                    &signs[0],
                    &outputs[0],
                    &weights[1],
                    0,
                    WIDTHS[1],
                    &signs[1],
                    &outputs[1],
                    &weights[2],
                    0,
                    WIDTHS[2],
                    &signs[2],
                    &outputs[2],
                    &input,
                    &input_signs,
                    &input,
                    &raw[0],
                    &raw[1],
                    &raw[2],
                    K,
                    true,
                    0,
                )
                .expect("encode QKV benchmark route");
        }
        unsafe {
            match previous_no_split {
                Some(value) => std::env::set_var("KAPLUMBA_NO_QKV_SK2", value),
                None => std::env::remove_var("KAPLUMBA_NO_QKV_SK2"),
            }
            match previous_force_split {
                Some(value) => std::env::set_var("KAPLUMBA_USE_SK", value),
                None => std::env::remove_var("KAPLUMBA_USE_SK"),
            }
        }
        encoder
            .commit_stamped_and_wait(label)
            .expect("finish QKV benchmark batch");
        let gpu_ms: f64 = encoder
            .take_gpu_stamps()
            .iter()
            .map(|stamp| stamp.own_ms)
            .sum();
        let bytes = (K * WIDTHS.iter().sum::<usize>() * 3 * REPS) as f64 / 8.0;
        let gbps = bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
        println!(
            "sample={sample} variant={label} reps={REPS} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
        );
    };

    run_batch(true, 0, "split_k_warmup");
    run_batch(false, 0, "non_split_warmup");
    let split_first = [
        true, false, false, true, false, true, true, false, true, false,
    ];
    for (sample, split_first) in split_first.into_iter().enumerate() {
        if split_first {
            run_batch(true, sample + 1, "split_k_a");
            run_batch(false, sample + 1, "non_split");
            run_batch(true, sample + 1, "split_k_b");
        } else {
            run_batch(false, sample + 1, "non_split_a");
            run_batch(true, sample + 1, "split_k");
            run_batch(false, sample + 1, "non_split_b");
        }
    }
}
