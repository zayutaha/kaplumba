//! Bit-exact parity and GPU performance benchmark for MCG state decoding via 128 KiB LUT vs extract_v_mcg_32.

use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;

fn reference_mcg_decode(state: u16) -> half::f16 {
    let s = state as u32;
    let prod = s.wrapping_mul(0xCBAC1FED);
    let c = 0x3b603b60 ^ (prod & 0x8fff8fff);
    let h_low = half::f16::from_bits((c & 0xffff) as u16);
    let h_high = half::f16::from_bits(((c >> 16) & 0xffff) as u16);
    h_low + h_high
}

fn build_mcg_lut() -> Vec<u16> {
    let mut lut = vec![0u16; 65536];
    for state in 0..=65535u16 {
        lut[state as usize] = reference_mcg_decode(state).to_bits();
    }
    lut
}

fn upload_u16(device: &Device, values: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn packed_projection_xorshift(in_features: usize, out_features: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    let mut packed = Vec::with_capacity((in_features / 16) * (out_features / 16) * 48);
    for _ in 0..(in_features / 16) * (out_features / 16) {
        let mut tile = [0u16; 256];
        for value in &mut tile {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *value = ((state >> 29) & 7) as u16;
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

fn params_bytes<T: Sized>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

#[test]
fn test_all_65536_mcg_states_match_lut() {
    let lut = build_mcg_lut();
    for state in 0..=65535u16 {
        let expected = reference_mcg_decode(state);
        let from_lut = half::f16::from_bits(lut[state as usize]);
        assert_eq!(
            expected.to_bits(),
            from_lut.to_bits(),
            "Mismatch at state 0x{:04x}",
            state
        );
    }
}

fn candidate_lut_pipeline(device: &Device, sabotage: bool) -> ComputePipelineState {
    let source = include_str!("../../../crates/kernels/src/linear_repacked.metal");
    let linear_metal = include_str!("../../../crates/kernels/src/linear.metal");

    let lut_helper = r#"
static inline mcg_v8 extract_v_mcg_lut(uint wa, uint wb, uint sh0, uint rsh0, const device half *lut) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    const uint s0 = (A_hi >> 16) & 0xffffu;
    const uint s1 = (A_hi >> 13) & 0xffffu;
    const uint s2 = (A_hi >> 10) & 0xffffu;
    const uint s3 = (A_hi >> 7) & 0xffffu;
    const uint s4 = (A_hi >> 4) & 0xffffu;
    const uint s5 = (A_hi >> 1) & 0xffffu;
    const uint s6 = ((A_hi << 2) | (A_lo >> 30)) & 0xffffu;
    const uint s7 = ((A_hi << 5) | (A_lo >> 27)) & 0xffffu;
    return mcg_v8 {
        float4(float(lut[s0]), float(lut[s1]), float(lut[s2]), float(lut[s3])),
        float4(float(lut[s4]), float(lut[s5]), float(lut[s6]), float(lut[s7]))
    };
}
"#;

    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("split fused2_2col start");
    let (body, suffix) = tail.split_once(end).expect("split fused2_4col start");

    let mut candidate = format!("{start}{body}");
    candidate = candidate.replacen(
        "kernel void linear_gemv_ishizuki_k3_fused2_2col(",
        "kernel void linear_gemv_ishizuki_k3_fused2_2col_lut(",
        1,
    );
    // Replace shape [[buffer(5)]] with mcg_lut [[buffer(5)]], constant const uint *shape [[buffer(6)]]
    candidate = candidate.replacen(
        "constant const uint *shape [[buffer(5)]], // [K, N_a, N_b]",
        "const device half *mcg_lut [[buffer(5)]],\n    constant const uint *shape [[buffer(6)]], // [K, N_a, N_b]",
        1,
    );
    candidate = candidate.replace("extract_v_mcg_32(", "extract_v_mcg_lut(");
    candidate = candidate.replace(", sh0, rsh0)", ", sh0, rsh0, mcg_lut)");

    if sabotage {
        candidate = candidate.replacen(
            "acc0_0 += p00 * v0_0.lo.x",
            "acc0_0 += 999.0f * v0_0.lo.x",
            1,
        );
    }

    let combined = format!("{linear_metal}\n{prefix}\n{lut_helper}\n{candidate}\n{end}{suffix}");

    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile LUT candidate library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_lut", None)
        .expect("find linear_gemv_ishizuki_k3_fused2_2col_lut");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("build compute pipeline")
}

#[test]
fn test_fused2_mcg_lut_bit_exact() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let queue = device.new_command_queue();

    let kernels = LinearKernels::new().expect("build linear kernels");
    let baseline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("find baseline fused2_2col");
    let candidate = candidate_lut_pipeline(&device, false);

    let lut_words = build_mcg_lut();
    let lut_buf = upload_u16(&device, &lut_words);

    for (k, n_a, n_b) in [(1024, 256, 256), (5376, 512, 512)] {
        let packed_a = upload_u16(&device, &packed_projection_xorshift(k, n_a, 0x1234));
        let packed_b = upload_u16(&device, &packed_projection_xorshift(k, n_b, 0x5678));

        let input_words: Vec<u16> = (0..k)
            .map(|i| f16::from_f32(((i * 17 + 3) as f32 * 0.005).sin()).to_bits())
            .collect();
        let x_buf = upload_u16(&device, &input_words);

        let shape = [k as u32, n_a as u32, n_b as u32, 0u32];

        let y_a_base = device.new_buffer((n_a * 4) as u64, MTLResourceOptions::StorageModeShared);
        let y_b_base = device.new_buffer((n_b * 4) as u64, MTLResourceOptions::StorageModeShared);

        let y_a_cand = device.new_buffer((n_a * 4) as u64, MTLResourceOptions::StorageModeShared);
        let y_b_cand = device.new_buffer((n_b * 4) as u64, MTLResourceOptions::StorageModeShared);

        let groups = ((n_a / 16) + (n_b / 16)) / 2;

        // Run baseline
        {
            let mut enc = MetalEncoder::new(&queue).unwrap();
            enc.dispatch_1d_offset(
                baseline,
                &[
                    TensorRef::new(&packed_a, 0),
                    TensorRef::new(&packed_b, 0),
                    TensorRef::new(&x_buf, 0),
                    TensorRef::new(&y_a_base, 0),
                    TensorRef::new(&y_b_base, 0),
                ],
                params_bytes(&shape),
                (groups * 256) as u64,
                256,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }

        // Run candidate
        {
            let mut enc = MetalEncoder::new(&queue).unwrap();
            enc.dispatch_1d_offset(
                &candidate,
                &[
                    TensorRef::new(&packed_a, 0),
                    TensorRef::new(&packed_b, 0),
                    TensorRef::new(&x_buf, 0),
                    TensorRef::new(&y_a_cand, 0),
                    TensorRef::new(&y_b_cand, 0),
                    TensorRef::new(&lut_buf, 0),
                ],
                params_bytes(&shape),
                (groups * 256) as u64,
                256,
            )
            .unwrap();
            enc.commit_and_wait().unwrap();
        }

        let out_a_base = raw_output(&y_a_base, n_a);
        let out_a_cand = raw_output(&y_a_cand, n_a);
        let out_b_base = raw_output(&y_b_base, n_b);
        let out_b_cand = raw_output(&y_b_cand, n_b);

        for i in 0..n_a {
            assert_eq!(
                out_a_base[i],
                out_a_cand[i],
                "Mismatch in y_a at K={k}, index {i}: base=0x{:08x} ({:?}), cand=0x{:08x} ({:?})",
                out_a_base[i],
                f32::from_bits(out_a_base[i]),
                out_a_cand[i],
                f32::from_bits(out_a_cand[i]),
            );
        }
        for i in 0..n_b {
            assert_eq!(
                out_b_base[i],
                out_b_cand[i],
                "Mismatch in y_b at K={k}, index {i}: base=0x{:08x} ({:?}), cand=0x{:08x} ({:?})",
                out_b_base[i],
                f32::from_bits(out_b_base[i]),
                out_b_cand[i],
                f32::from_bits(out_b_cand[i]),
            );
        }
    }
    println!("SUCCESS: 100% bit-exact match across all outputs!");
}

#[test]
#[should_panic(expected = "Mismatch in y_a")]
fn test_fused2_mcg_lut_sabotage_fails() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let queue = device.new_command_queue();

    let kernels = LinearKernels::new().expect("build linear kernels");
    let baseline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("find baseline fused2_2col");
    let sabotaged = candidate_lut_pipeline(&device, true);

    let lut_words = build_mcg_lut();
    let lut_buf = upload_u16(&device, &lut_words);

    let k = 1024;
    let n_a = 256;
    let n_b = 256;

    let packed_a = upload_u16(&device, &packed_projection_xorshift(k, n_a, 0x1234));
    let packed_b = upload_u16(&device, &packed_projection_xorshift(k, n_b, 0x5678));

    let input_words: Vec<u16> = (0..k)
        .map(|i| f16::from_f32(((i * 17 + 3) as f32 * 0.005).sin()).to_bits())
        .collect();
    let x_buf = upload_u16(&device, &input_words);

    let shape = [k as u32, n_a as u32, n_b as u32, 0u32];

    let y_a_base = device.new_buffer((n_a * 4) as u64, MTLResourceOptions::StorageModeShared);
    let y_b_base = device.new_buffer((n_b * 4) as u64, MTLResourceOptions::StorageModeShared);

    let y_a_cand = device.new_buffer((n_a * 4) as u64, MTLResourceOptions::StorageModeShared);
    let y_b_cand = device.new_buffer((n_b * 4) as u64, MTLResourceOptions::StorageModeShared);

    let groups = ((n_a / 16) + (n_b / 16)) / 2;

    let mut enc = MetalEncoder::new(&queue).unwrap();
    enc.dispatch_1d_offset(
        baseline,
        &[
            TensorRef::new(&packed_a, 0),
            TensorRef::new(&packed_b, 0),
            TensorRef::new(&x_buf, 0),
            TensorRef::new(&y_a_base, 0),
            TensorRef::new(&y_b_base, 0),
        ],
        params_bytes(&shape),
        (groups * 256) as u64,
        256,
    )
    .unwrap();
    enc.dispatch_1d_offset(
        &sabotaged,
        &[
            TensorRef::new(&packed_a, 0),
            TensorRef::new(&packed_b, 0),
            TensorRef::new(&x_buf, 0),
            TensorRef::new(&y_a_cand, 0),
            TensorRef::new(&y_b_cand, 0),
            TensorRef::new(&lut_buf, 0),
        ],
        params_bytes(&shape),
        (groups * 256) as u64,
        256,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();

    let out_a_base = raw_output(&y_a_base, n_a);
    let out_a_cand = raw_output(&y_a_cand, n_a);

    for i in 0..n_a {
        assert_eq!(out_a_base[i], out_a_cand[i], "Mismatch in y_a at index {i}");
    }
}

#[test]
fn test_fused2_mcg_lut_performance_benchmark() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let queue = device.new_command_queue();

    let kernels = LinearKernels::new().expect("build linear kernels");
    let baseline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("find baseline fused2_2col");
    let candidate = candidate_lut_pipeline(&device, false);

    let lut_words = build_mcg_lut();
    let lut_buf = upload_u16(&device, &lut_words);

    let k = 5376;
    let n_a = 5376;
    let n_b = 5376;

    let packed_a = upload_u16(&device, &packed_projection_xorshift(k, n_a, 0x1234));
    let packed_b = upload_u16(&device, &packed_projection_xorshift(k, n_b, 0x5678));

    let input_words: Vec<u16> = (0..k)
        .map(|i| f16::from_f32(((i * 17 + 3) as f32 * 0.005).sin()).to_bits())
        .collect();
    let x_buf = upload_u16(&device, &input_words);

    let shape = [k as u32, n_a as u32, n_b as u32, 0u32];

    let y_a = device.new_buffer((n_a * 4) as u64, MTLResourceOptions::StorageModeShared);
    let y_b = device.new_buffer((n_b * 4) as u64, MTLResourceOptions::StorageModeShared);

    let groups = ((n_a / 16) + (n_b / 16)) / 2;

    // Warmup
    for _ in 0..3 {
        let mut enc = MetalEncoder::new(&queue).unwrap();
        enc.dispatch_1d_offset(
            baseline,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&x_buf, 0),
                TensorRef::new(&y_a, 0),
                TensorRef::new(&y_b, 0),
            ],
            params_bytes(&shape),
            (groups * 256) as u64,
            256,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();

        let mut enc2 = MetalEncoder::new(&queue).unwrap();
        enc2.dispatch_1d_offset(
            &candidate,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&x_buf, 0),
                TensorRef::new(&y_a, 0),
                TensorRef::new(&y_b, 0),
                TensorRef::new(&lut_buf, 0),
            ],
            params_bytes(&shape),
            (groups * 256) as u64,
            256,
        )
        .unwrap();
        enc2.commit_and_wait().unwrap();
    }

    // Interleaved A/B measurement
    let mut baseline_times = Vec::new();
    let mut candidate_times = Vec::new();

    let bytes = (k * (n_a + n_b) * 3 / 8) as f64; // Weight bytes read

    for _round in 0..9 {
        // Arm A: Baseline
        let mut enc_a = MetalEncoder::new(&queue).unwrap();
        enc_a
            .dispatch_1d_offset(
                baseline,
                &[
                    TensorRef::new(&packed_a, 0),
                    TensorRef::new(&packed_b, 0),
                    TensorRef::new(&x_buf, 0),
                    TensorRef::new(&y_a, 0),
                    TensorRef::new(&y_b, 0),
                ],
                params_bytes(&shape),
                (groups * 256) as u64,
                256,
            )
            .unwrap();
        enc_a.commit_stamped_and_wait("baseline").unwrap();
        let stamps_a = enc_a.take_gpu_stamps();
        let ms_a = stamps_a.first().map(|s| s.own_ms).unwrap_or(0.0);
        baseline_times.push(ms_a);

        // Arm B: Candidate
        let mut enc_b = MetalEncoder::new(&queue).unwrap();
        enc_b
            .dispatch_1d_offset(
                &candidate,
                &[
                    TensorRef::new(&packed_a, 0),
                    TensorRef::new(&packed_b, 0),
                    TensorRef::new(&x_buf, 0),
                    TensorRef::new(&y_a, 0),
                    TensorRef::new(&y_b, 0),
                    TensorRef::new(&lut_buf, 0),
                ],
                params_bytes(&shape),
                (groups * 256) as u64,
                256,
            )
            .unwrap();
        enc_b.commit_stamped_and_wait("candidate").unwrap();
        let stamps_b = enc_b.take_gpu_stamps();
        let ms_b = stamps_b.first().map(|s| s.own_ms).unwrap_or(0.0);
        candidate_times.push(ms_b);
    }

    baseline_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    candidate_times.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median_a = baseline_times[baseline_times.len() / 2];
    let median_b = candidate_times[candidate_times.len() / 2];

    let bw_a = (bytes / (median_a * 1e-3)) / 1e9;
    let bw_b = (bytes / (median_b * 1e-3)) / 1e9;

    println!(
        "\n=== MCG LUT PERFORMANCE COMPARISON ===\n\
         Baseline (MCG mul):  {median_a:.3} ms ({bw_a:.2} GB/s)\n\
         Candidate (128k LUT): {median_b:.3} ms ({bw_b:.2} GB/s)\n\
         Delta: {:.3} ms ({:+.2}%)\n",
        median_b - median_a,
        ((median_a - median_b) / median_a) * 100.0
    );
}
