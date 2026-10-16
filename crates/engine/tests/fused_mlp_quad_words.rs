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

fn packed_projection(in_features: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    let mut packed = Vec::with_capacity((in_features / 16) * (N / 16) * 48);
    for _ in 0..(in_features / 16) * (N / 16) {
        let mut tile = [0u16; 256];
        for value in &mut tile {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *value = (state & 7) as u16;
        }
        packed.extend(pack_integer_states(&tile, BITS).expect("pack MCG tile").0);
    }
    reorder_tensor_to_colmajor(&packed, in_features, N).expect("reorder projection")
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
        .expect("one production K-loop unroll directive")
        .to_owned();
    assert_eq!(
        no_unroll.matches("#pragma unroll(").count(),
        1,
        "the direct comparison must remove only the K-loop unroll directive"
    );
    no_unroll = no_unroll.replacen(&format!("{pragma}\n"), "", 1);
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

fn unroll2_fused2_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut unroll2 = format!("{start}{body}");
    let pragma = unroll2
        .lines()
        .find(|line| line.trim().starts_with("#pragma unroll("))
        .expect("one production K-loop unroll directive")
        .to_owned();
    assert_eq!(unroll2.matches("#pragma unroll(").count(), 1);
    unroll2 = unroll2.replacen(&format!("{pragma}\n"), "#pragma unroll(2)\n", 1);
    unroll2 = unroll2.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_unroll2",
        1,
    );
    let combined = format!(
        "{}\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        unroll2,
        end,
        suffix
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile unroll2 comparison library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_unroll2", None)
        .expect("unroll2 fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile unroll2 fused2 pipeline")
}

fn reference_fused_projection(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    gate: &Buffer,
    up: &Buffer,
    inputs: &Buffer,
    in_features: usize,
) -> (Buffer, Buffer) {
    let raw_gate = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_up = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let mut encoder = MetalEncoder::new(queue).expect("baseline encoder");
    let shape = [in_features as u32, N as u32, N as u32, in_features as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (N / 16 / 2) as u64;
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
        let gate_words = packed_projection(in_features, 0x1357 + case as u32);
        let up_words = packed_projection(in_features, 0x2468 + case as u32);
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
fn fused2_production_vs_unroll2_streaming_microbenchmark() {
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
    let unroll2 = unroll2_fused2_pipeline(&device);

    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x6d2b_79f5u32;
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
        .map(|i| f16::from_f32(((i * 13 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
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
            .expect("encode fused2 benchmark dispatch");
    };

    for pipeline in [candidate, &unroll2] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for warmup");
    }

    for (sample, candidate_first) in [true, false, false, true, true].into_iter().enumerate() {
        for (label, pipeline) in if candidate_first {
            [("production", candidate), ("unroll2", &unroll2)]
        } else {
            [("unroll2", &unroll2), ("production", candidate)]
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
