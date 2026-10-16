use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;
const N: usize = 256;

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

fn raw_output(buffer: &Buffer, n: usize) -> Vec<u32> {
    let ptr = buffer.as_ref().contents() as *const f32;
    (0..n)
        .map(|index| unsafe { ptr.add(index).read() }.to_bits())
        .collect()
}

fn baseline_fused2_pipeline(device: &Device) -> ComputePipelineState {
    fn replace_once(source: &mut String, from: &str, to: &str) {
        assert_eq!(
            source.matches(from).count(),
            1,
            "baseline source anchor: {from}"
        );
        *source = source.replacen(from, to, 1);
    }

    // Reconstruct the committed pre-change kernel from the production source,
    // reversing only the indexed word-load substitutions. This keeps the
    // comparator independent of a second hand-maintained shader copy.
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut baseline = format!("{start}{body}");
    baseline = baseline.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_baseline",
        1,
    );
    baseline = baseline
        .lines()
        .filter(|line| !line.trim_start().starts_with("const uint target_lane ="))
        .collect::<Vec<_>>()
        .join("\n");
    replace_once(
        &mut baseline,
        "    const uint quad_lane = lane & 3u;\n    uint word = 3u * (lane >> 2u) + quad_lane + 23u;\n    word = word >= WORDS ? word - WORDS : word;\n    const bool last_lane = quad_lane == 3u;",
        "    const uint hi0 = lo0 / 32u;\n    const uint j0 = hi0 >= WORDS ? hi0 - WORDS : hi0;\n    const uint j1 = j0 + 1u >= WORDS ? j0 + 1u - WORDS : j0 + 1u;",
    );
    for (name, tile) in [
        ("w0_0", "t0_0"),
        ("w1_0", "t1_0"),
        ("w0_1", "t0_1"),
        ("w1_1", "t1_1"),
    ] {
        replace_once(
            &mut baseline,
            &format!(
                "const uint2 {name} = load_indexed_quad_words({tile}, word, target_lane, last_lane);"
            ),
            &format!("const uint {name}_0 = {tile}[j0], {name}_1 = {tile}[j1];"),
        );
        replace_once(
            &mut baseline,
            &format!("{name}.x, {name}.y"),
            &format!("{name}_0, {name}_1"),
        );
    }
    for (name, tile, old0, old1) in [
        ("a0", "t0_0", "a0_0", "a1_0"),
        ("a1", "t0_1", "a0_1", "a1_1"),
    ] {
        replace_once(
            &mut baseline,
            &format!(
                "const uint2 {name} = load_indexed_quad_words({tile}, word, target_lane, last_lane);"
            ),
            &format!("const uint {old0} = {tile}[j0], {old1} = {tile}[j1];"),
        );
        replace_once(
            &mut baseline,
            &format!("{name}.x, {name}.y"),
            &format!("{old0}, {old1}"),
        );
    }

    // This test is the raw-output oracle for T2b. Restore the original
    // accumulation schedule inside a bounded marker region so edits to the
    // candidate do not silently alter the comparator too.
    let schedule_begin = "            // T2b independent-column schedule begin.\n";
    let schedule_end = "            // T2b independent-column schedule end.\n";
    assert_eq!(baseline.matches(schedule_begin).count(), 1);
    assert_eq!(baseline.matches(schedule_end).count(), 1);
    let schedule_content_start = baseline
        .find(schedule_begin)
        .expect("candidate schedule begin")
        + schedule_begin.len();
    let schedule_content_end = schedule_content_start
        + baseline[schedule_content_start..]
            .find(schedule_end)
            .expect("candidate schedule end");
    let original_schedule = r#"            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
            acc0_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc0_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];

            extract_v_mcg_32(w1_0_0, w1_0_1, sh0, rsh0, v);
            acc0_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc0_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            extract_v_mcg_32(w0_1_0, w0_1_1, sh0, rsh0, v);
            acc1_0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1_1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];

            extract_v_mcg_32(w1_1_0, w1_1_1, sh0, rsh0, v);
            acc1_0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1_1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
"#;
    baseline.replace_range(
        schedule_content_start..schedule_content_end,
        original_schedule,
    );
    replace_once(
        &mut baseline,
        "            float v0[8];\n            float v1[8];",
        "            float v[8];",
    );

    let combined = format!(
        "{}\n{}\n{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        baseline,
        end,
        suffix
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile reconstructed baseline library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_baseline", None)
        .expect("baseline fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile baseline fused2 pipeline")
}

fn no_unroll_fused2_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut no_unroll = format!("{start}{body}");
    let pragma = no_unroll
        .lines()
        .find(|line| line.trim().starts_with("#pragma unroll("))
        .map(str::to_owned);
    assert_eq!(
        no_unroll.matches("#pragma unroll(").count(),
        usize::from(pragma.is_some()),
        "the direct comparison must find at most one K-loop unroll directive"
    );
    if let Some(pragma) = pragma {
        no_unroll = no_unroll.replacen(&format!("{pragma}\n"), "", 1);
    }
    no_unroll = no_unroll.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_no_unroll",
        1,
    );

    let combined = format!(
        "{}\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        no_unroll,
        end,
        suffix
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile no-unroll comparison library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_no_unroll", None)
        .expect("no-unroll fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile no-unroll fused2 pipeline")
}

fn reference_fused_projection(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    gate: &Buffer,
    up: &Buffer,
    inputs: &Buffer,
    in_features: usize,
    out_features: usize,
    groups: u64,
) -> (Buffer, Buffer) {
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let mut encoder = MetalEncoder::new(queue).expect("baseline encoder");
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        in_features as u32,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(gate, 0),
                TensorRef::new(up, 0),
                TensorRef::new(inputs, 0),
                TensorRef::new(&raw_gate, 0),
                TensorRef::new(&raw_up, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("encode baseline fused projections");
    encoder
        .commit_and_wait()
        .expect("wait for baseline fused projections");
    (raw_gate, raw_up)
}

fn fused2_grid_projection(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    gate: &Buffer,
    up: &Buffer,
    inputs: &Buffer,
    in_features: usize,
    out_features: usize,
    groups: u64,
    up_stride: usize,
) -> (Buffer, Buffer) {
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    for output in [&raw_gate, &raw_up] {
        let ptr = output.as_ref().contents() as *mut f32;
        for index in 0..out_features {
            unsafe { ptr.add(index).write(f32::NAN) };
        }
    }
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        up_stride as u32,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let mut encoder = MetalEncoder::new(queue).expect("fused2 grid encoder");
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(gate, 0),
                TensorRef::new(up, 0),
                TensorRef::new(inputs, 0),
                TensorRef::new(&raw_gate, 0),
                TensorRef::new(&raw_up, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("encode fused2 grid projection");
    encoder.commit_and_wait().expect("wait for fused2 grid");
    (raw_gate, raw_up)
}

#[test]
fn fused2_one_pair_per_threadgroup_matches_current_grid() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in
        [(16usize, 64usize), (256, 256), (592, 256), (5_376, 21_504)]
            .into_iter()
            .enumerate()
    {
        let gate_words = packed_projection(in_features, out_features, 0x3711 + case as u32);
        let up_words = packed_projection(in_features, out_features, 0x941b + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut inputs = Vec::with_capacity(in_features * 2);
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
        );
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &inputs);
        let pair_count = (out_features / 16) as u64;
        let old_groups = pair_count / 2;
        let grids = [
            old_groups,
            (old_groups * 5).div_ceil(4),
            (old_groups * 3).div_ceil(2),
            pair_count,
        ];
        let mut outputs = Vec::new();
        for groups in grids.into_iter().collect::<std::collections::BTreeSet<_>>() {
            outputs.push((
                groups,
                fused2_grid_projection(
                    &pipeline,
                    &device,
                    &queue,
                    &gate,
                    &up,
                    &inputs,
                    in_features,
                    out_features,
                    groups,
                    in_features,
                ),
            ));
        }
        let (old_gate, old_up) = &outputs
            .iter()
            .find(|(groups, _)| *groups == old_groups)
            .expect("current grid result")
            .1;
        let old_gate_bits = raw_output(&old_gate, out_features);
        let old_up_bits = raw_output(&old_up, out_features);
        assert!(
            old_gate_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "old grid left unwritten gate output at case {case}"
        );
        assert!(
            old_up_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "old grid left unwritten up output at case {case}"
        );
        for (groups, (candidate_gate, candidate_up)) in &outputs {
            let candidate_gate_bits = raw_output(candidate_gate, out_features);
            let candidate_up_bits = raw_output(candidate_up, out_features);
            assert_eq!(
                candidate_gate_bits, old_gate_bits,
                "gate bits differ at K={in_features}, N={out_features}, groups={groups}"
            );
            assert_eq!(
                candidate_up_bits, old_up_bits,
                "up bits differ at K={in_features}, N={out_features}, groups={groups}"
            );
        }

        if case == 1 {
            // Fail-first binding sabotage: route Up to Gate's activation row.
            let (_, bad_up) = fused2_grid_projection(
                &pipeline,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                pair_count,
                0,
            );
            assert_ne!(
                raw_output(&bad_up, out_features),
                old_up_bits,
                "binding sabotage unexpectedly passed"
            );
        }
    }
}

#[test]
fn fused_mlp_indexed_quad_words_match_separate_reference_projections() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile Metal kernels");
    let baseline = baseline_fused2_pipeline(&device);
    let no_unroll = no_unroll_fused2_pipeline(&device);
    let queue = device.new_command_queue().to_owned();
    let signs = upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); N.max(592)]);

    // Includes the minimum tile, complete 24-word ring groups, and a 37-tile
    // K dimension whose final lane block exercises the unrolled-loop tail.
    for (case, in_features) in [16usize, 256, 592].into_iter().enumerate() {
        let gate_words = packed_projection(in_features, N, 0x1357 + case as u32);
        let up_words = packed_projection(in_features, N, 0x2468 + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let gate_input: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits())
            .collect();
        let up_input: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits())
            .collect();
        assert_ne!(gate_input, up_input, "fixture inputs must be distinct");
        let mut both_inputs = gate_input.clone();
        both_inputs.extend_from_slice(&up_input);
        let both_inputs = upload_u16(&device, &both_inputs);

        let raw_gate = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
        let raw_up = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
        let activated = device.new_buffer((N * 2) as u64, MTLResourceOptions::StorageModeShared);
        let mut encoder = MetalEncoder::new(&queue).expect("fused encoder");
        kernels
            .encode_gemv_fused2_mlp(
                &mut encoder,
                &gate,
                0,
                N,
                &signs,
                &up,
                0,
                N,
                &signs,
                None,
                &activated,
                &both_inputs,
                &signs,
                &both_inputs,
                &raw_gate,
                &raw_up,
                in_features,
                true,
                in_features as u32,
            )
            .expect("encode fused MLP projections");
        encoder.commit_and_wait().expect("wait for fused MLP");

        let (ref_gate, ref_up) = reference_fused_projection(
            &baseline,
            &device,
            &queue,
            &gate,
            &up,
            &both_inputs,
            in_features,
            N,
            (N / 32) as u64,
        );
        assert_eq!(
            raw_output(&raw_gate, N),
            raw_output(&ref_gate, N),
            "gate raw f32 mismatch at K={in_features}"
        );
        assert_eq!(
            raw_output(&raw_up, N),
            raw_output(&ref_up, N),
            "up raw f32 mismatch at K={in_features}"
        );

        let (no_unroll_gate, no_unroll_up) = reference_fused_projection(
            &no_unroll,
            &device,
            &queue,
            &gate,
            &up,
            &both_inputs,
            in_features,
            N,
            (N / 32) as u64,
        );
        assert_eq!(
            raw_output(&raw_gate, N),
            raw_output(&no_unroll_gate, N),
            "gate raw f32 mismatch against same-source no-unroll at K={in_features}"
        );
        assert_eq!(
            raw_output(&raw_up, N),
            raw_output(&no_unroll_up, N),
            "up raw f32 mismatch against same-source no-unroll at K={in_features}"
        );
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_t2b_schedule_vs_original_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let original = baseline_fused2_pipeline(&device);

    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x42c7_11e9u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..2 * K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&packed_a[i % ROTATIONS], 0),
                    TensorRef::new(&packed_b[i % ROTATIONS], 0),
                    TensorRef::new(&inputs, 0),
                    TensorRef::new(&raw_a, 0),
                    TensorRef::new(&raw_b, 0),
                ],
                params,
                (N / 32 * 256) as u64,
                256,
            )
            .expect("encode fused2 schedule benchmark dispatch");
    };

    for pipeline in [candidate, &original] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for warmup");
    }

    for (sample, candidate_first) in [true, false, false, true, true].into_iter().enumerate() {
        for (label, pipeline) in if candidate_first {
            [
                ("t2b_interleaved", candidate),
                ("original_schedule", &original),
            ]
        } else {
            [
                ("original_schedule", &original),
                ("t2b_interleaved", candidate),
            ]
        } {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_one_pair_grid_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x71c3_9a25u32;
    let mut weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let input_words: Vec<u16> = (0..2 * K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&packed_a[i % ROTATIONS], 0),
                    TensorRef::new(&packed_b[i % ROTATIONS], 0),
                    TensorRef::new(&inputs, 0),
                    TensorRef::new(&raw_a, 0),
                    TensorRef::new(&raw_b, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode pair-grid benchmark dispatch");
    };
    let old_groups = (OUT / 32) as u64;
    let one_pair_groups = (OUT / 16) as u64;
    for groups in [old_groups, one_pair_groups] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup.commit_and_wait().expect("wait for pair-grid warmup");
    }
    for (sample, candidate_first) in [true, false, true, false, true].into_iter().enumerate() {
        for (label, groups) in if candidate_first {
            [
                ("one_pair_per_group", one_pair_groups),
                ("two_pairs_per_group", old_groups),
            ]
        } else {
            [
                ("two_pairs_per_group", old_groups),
                ("one_pair_per_group", one_pair_groups),
            ]
        } {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish pair-grid benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_partial_pair_grid_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x5d71_a9c3u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..2 * K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&packed_a[i % ROTATIONS], 0),
                    TensorRef::new(&packed_b[i % ROTATIONS], 0),
                    TensorRef::new(&inputs, 0),
                    TensorRef::new(&raw_a, 0),
                    TensorRef::new(&raw_b, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode partial-grid benchmark dispatch");
    };
    let current = (OUT / 32) as u64;
    let grids = [
        current,
        (current * 5).div_ceil(4),
        (current * 3).div_ceil(2),
        current * 2,
    ];
    for groups in grids {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for partial-grid warmup");
    }
    let orders = [
        [0usize, 1, 2, 3],
        [3, 2, 1, 0],
        [1, 3, 0, 2],
        [2, 0, 3, 1],
        [0, 2, 3, 1],
        [1, 0, 3, 2],
        [2, 3, 1, 0],
        [3, 0, 2, 1],
        [0, 3, 2, 1],
        [2, 1, 0, 3],
    ];
    for (sample, order) in orders.into_iter().enumerate() {
        for index in order {
            let groups = grids[index];
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            let label = format!("groups_{groups}");
            encoder
                .commit_stamped_and_wait(&label)
                .expect("finish partial-grid benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant=groups_{groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
        for control in 0..2 {
            let mut encoder = MetalEncoder::new(&queue).expect("A/A control encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, grids[0], i + sample * REPS + control * REPS);
            }
            encoder
                .commit_stamped_and_wait("current_grid_aa_control")
                .expect("finish A/A control dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} control=current_grid_aa_{control} groups={} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}",
                grids[0]
            );
        }
    }
}
