//! Integration and numeric parity tests for 4-Column GEMV kernels (`Coalesced4Col`).
//!
//! Specifically validates:
//! 1. `linear_gemv_ishizuki_k3_colmajor_4col_sk2` (down projection, $K=21504, N=5376$).
//! 2. `linear_gemv_ishizuki_k3_fused2_4col` (fused gate+up, $K=5376, N=21504$).
//! 3. Correct Split-K consumption by downstream finalize pipelines (`finalize_and_post_ffn_norm_scale_sk2`
//!    and `finalize_gated_gelu_and_down_input_pipeline`).
//! 4. Numeric bounds: max absolute delta <= 1.0e-2, top-100 relative error <= 5.0e-3.
//! 5. Microbenchmark latency comparison showing candidate does not regress against baseline.

use std::sync::Mutex;
use std::time::Instant;
use half::f16;
use metal::{Buffer, Device, MTLResourceOptions};

use kaplumba_engine::exl3::pack_integer_states;
use kaplumba_engine::model::{
    clear_gemv_decode_kernel_mode, gemv_dispatch_count_for_generation,
    reset_gemv_dispatch_telemetry, set_gemv_decode_kernel_mode,
    GemvDecodeKernelMode, GemvTelemetryGuard,
};
use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::exl3::Exl3Rate;
use kaplumba_kernels::linear::LinearKernels;

static SERIAL: Mutex<()> = Mutex::new(());

const BITS: u8 = 3;

fn build_packed_exl3(in_f: usize, out_f: usize, seed: u32) -> Vec<u16> {
    let tiles = (in_f / 16) * (out_f / 16);
    let mut packed = Vec::with_capacity(tiles * 16 * BITS as usize);
    let mut s = seed;
    for _ in 0..tiles {
        let mut states = [0u16; 256];
        for st in &mut states {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *st = (s & ((1u32 << BITS) - 1)) as u16;
        }
        let (w, _) = pack_integer_states(&states, BITS).unwrap();
        packed.extend(w);
    }
    packed
}

fn read_f32(buffer: &Buffer, len: usize) -> Vec<f32> {
    let ptr = buffer.as_ref().contents() as *const f32;
    (0..len).map(|i| unsafe { ptr.add(i).read() }).collect()
}

fn read_f16(buffer: &Buffer, len: usize) -> Vec<f32> {
    let ptr = buffer.as_ref().contents() as *const u16;
    (0..len).map(|i| unsafe { f16::from_bits(ptr.add(i).read()).to_f32() }).collect()
}

#[test]
fn test_colmajor_4col_sk2_down_proj_numeric_and_finalize_parity() {
    let _lock = SERIAL.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let Ok(kernels) = LinearKernels::new() else {
        eprintln!("LinearKernels unavailable; skipping");
        return;
    };
    let queue = device.new_command_queue();

    // Exact Gemma 4 31B down projection shape
    let in_f = 21504;
    let out_f = 5376;

    let packed_vec = build_packed_exl3(in_f, out_f, 42);
    let packed = device.new_buffer_with_data(
        packed_vec.as_ptr() as *const std::ffi::c_void,
        (packed_vec.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let mk_f16 = |v: &[f32]| -> Buffer {
        let bits: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        device.new_buffer_with_data(
            bits.as_ptr() as *const std::ffi::c_void,
            (bits.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };

    let transformed_vec: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.013).sin() * 0.5).collect();
    let transformed = mk_f16(&transformed_vec);

    let down_out_signs_vec: Vec<f32> = (0..out_f).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let down_out_signs = mk_f16(&down_out_signs_vec);

    let post_ffn_norm_vec: Vec<f32> = vec![1.0; out_f];
    let post_ffn_norm = mk_f16(&post_ffn_norm_vec);

    let residual_vec: Vec<f32> = (0..out_f).map(|i| (i as f32 * 0.007).cos() * 0.2).collect();
    let residual = mk_f16(&residual_vec);

    // Buffers for baseline (SK=2 raw needs 2 * out_f floats)
    let raw_ref = device.new_buffer((2 * out_f * 4) as u64, MTLResourceOptions::StorageModeShared);
    let output_ref = device.new_buffer((out_f * 2) as u64, MTLResourceOptions::StorageModeShared);

    // Buffers for candidate
    let raw_candidate = device.new_buffer((2 * out_f * 4) as u64, MTLResourceOptions::StorageModeShared);
    let output_candidate = device.new_buffer((out_f * 2) as u64, MTLResourceOptions::StorageModeShared);

    // 1. Run Baseline (Historical15TpsBaseline -> linear_gemv_ishizuki_k3_colmajor_1col_sk2)
    let gen_baseline = 1001;
    {
        let _guard = GemvTelemetryGuard::begin(gen_baseline);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Historical15TpsBaseline);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_raw_sk2(
                &mut enc,
                &packed,
                0,
                1,
                Exl3Rate::Integer(BITS),
                in_f,
                out_f,
                &transformed,
                &raw_ref,
            )
            .expect("encode baseline raw_sk2");
        kernels
            .encode_finalize_and_post_ffn_norm_scale_sk2(
                &mut enc,
                &raw_ref,
                &down_out_signs,
                &post_ffn_norm,
                &residual,
                &output_ref,
                out_f,
                1e-6,
                1.0,
            )
            .expect("encode baseline finalize");
        enc.commit_and_wait().expect("commit");
    }
    assert_eq!(
        gemv_dispatch_count_for_generation(gen_baseline, GemvDecodeKernelMode::Historical15TpsBaseline),
        1
    );

    // 2. Run Candidate (Coalesced4Col -> linear_gemv_ishizuki_k3_colmajor_4col_sk2)
    let gen_candidate = 1002;
    {
        let _guard = GemvTelemetryGuard::begin(gen_candidate);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_raw_sk2(
                &mut enc,
                &packed,
                0,
                1,
                Exl3Rate::Integer(BITS),
                in_f,
                out_f,
                &transformed,
                &raw_candidate,
            )
            .expect("encode candidate raw_sk2");
        kernels
            .encode_finalize_and_post_ffn_norm_scale_sk2(
                &mut enc,
                &raw_candidate,
                &down_out_signs,
                &post_ffn_norm,
                &residual,
                &output_candidate,
                out_f,
                1e-6,
                1.0,
            )
            .expect("encode candidate finalize");
        enc.commit_and_wait().expect("commit");
    }
    assert_eq!(
        gemv_dispatch_count_for_generation(gen_candidate, GemvDecodeKernelMode::Coalesced4Col),
        1
    );

    // 3. Inspect raw Split-K accumulators
    let raw_ref_vals = read_f32(&raw_ref, 2 * out_f);
    let raw_cand_vals = read_f32(&raw_candidate, 2 * out_f);

    // Both splits must have non-zero elements
    assert!(raw_cand_vals[..out_f].iter().any(|&v| v.abs() > 1e-4), "candidate split 0 empty");
    assert!(raw_cand_vals[out_f..].iter().any(|&v| v.abs() > 1e-4), "candidate split 1 empty");

    // Check maximum difference across raw Split-K partitions
    let mut max_raw_delta: f32 = 0.0;
    for i in 0..(2 * out_f) {
        let delta = (raw_cand_vals[i] - raw_ref_vals[i]).abs();
        if delta > max_raw_delta {
            max_raw_delta = delta;
        }
    }
    println!("Max raw Split-K delta: {max_raw_delta:.6}");
    assert!(
        max_raw_delta <= 1.0e-2,
        "raw accumulator deviation exceeded tolerance: {max_raw_delta}"
    );

    // 4. Inspect final reduced output
    let out_ref_vals = read_f16(&output_ref, out_f);
    let out_cand_vals = read_f16(&output_candidate, out_f);

    let mut max_out_delta: f32 = 0.0;
    for i in 0..out_f {
        let delta = (out_cand_vals[i] - out_ref_vals[i]).abs();
        if delta > max_out_delta {
            max_out_delta = delta;
        }
    }
    println!("Max final output delta: {max_out_delta:.6}");
    assert!(
        max_out_delta <= 1.0e-2,
        "final output deviation exceeded tolerance: {max_out_delta}"
    );

    // Top-100 relative error check
    let mut indexed_ref: Vec<(usize, f32)> = out_ref_vals.iter().cloned().enumerate().collect();
    indexed_ref.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());

    let mut max_rel_delta: f32 = 0.0;
    for &(idx, val_ref) in indexed_ref.iter().take(100) {
        let val_cand = out_cand_vals[idx];
        let rel = (val_cand - val_ref).abs() / (val_ref.abs() + 1e-4);
        if rel > max_rel_delta {
            max_rel_delta = rel;
        }
    }
    println!("Max top-100 relative delta: {max_rel_delta:.6}");
    assert!(
        max_rel_delta <= 5.0e-3,
        "top-100 relative error exceeded 5.0e-3: {max_rel_delta}"
    );

    clear_gemv_decode_kernel_mode();
}

#[test]
fn test_fused2_4col_mlp_numeric_and_finalize_parity() {
    let _lock = SERIAL.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let Ok(kernels) = LinearKernels::new() else {
        eprintln!("LinearKernels unavailable; skipping");
        return;
    };
    let queue = device.new_command_queue();

    // Exact Gemma 4 31B FFN Gate+Up shape
    let in_f = 5376;
    let out_a = 21504;
    let out_b = 21504;

    let packed_a_vec = build_packed_exl3(in_f, out_a, 101);
    let packed_a = device.new_buffer_with_data(
        packed_a_vec.as_ptr() as *const std::ffi::c_void,
        (packed_a_vec.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let packed_b_vec = build_packed_exl3(in_f, out_b, 202);
    let packed_b = device.new_buffer_with_data(
        packed_b_vec.as_ptr() as *const std::ffi::c_void,
        (packed_b_vec.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let mk_f16 = |v: &[f32]| -> Buffer {
        let bits: Vec<u16> = v.iter().map(|&x| f16::from_f32(x).to_bits()).collect();
        device.new_buffer_with_data(
            bits.as_ptr() as *const std::ffi::c_void,
            (bits.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };

    let transformed_vec: Vec<f32> = (0..in_f).map(|i| (i as f32 * 0.021).cos() * 0.4).collect();
    let transformed = mk_f16(&transformed_vec);

    let gate_out_signs = mk_f16(&vec![1.0; out_a]);
    let up_out_signs = mk_f16(&vec![1.0; out_b]);
    let down_signs = mk_f16(&vec![1.0; out_a]);

    // Baseline buffers
    let raw_gate_ref = device.new_buffer((out_a * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_up_ref = device.new_buffer((out_b * 4) as u64, MTLResourceOptions::StorageModeShared);
    let down_input_ref = device.new_buffer((out_a * 2) as u64, MTLResourceOptions::StorageModeShared);

    // Candidate buffers
    let raw_gate_cand = device.new_buffer((out_a * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_up_cand = device.new_buffer((out_b * 4) as u64, MTLResourceOptions::StorageModeShared);
    let down_input_cand = device.new_buffer((out_a * 2) as u64, MTLResourceOptions::StorageModeShared);

    // 1. Run Baseline (Historical15TpsBaseline -> linear_gemv_ishizuki_k3_fused2_2col)
    let gen_baseline = 2001;
    {
        let _guard = GemvTelemetryGuard::begin(gen_baseline);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Historical15TpsBaseline);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_fused2_mlp(
                &mut enc,
                &packed_a, 0, out_a, &gate_out_signs,
                &packed_b, 0, out_b, &up_out_signs,
                Some(&down_signs),
                &down_input_ref, &transformed, &down_signs, &transformed,
                &raw_gate_ref, &raw_up_ref,
                in_f, true, 0,
            )
            .expect("encode baseline fused2_mlp");
        enc.commit_and_wait().expect("commit");
    }
    assert_eq!(
        gemv_dispatch_count_for_generation(gen_baseline, GemvDecodeKernelMode::Historical15TpsBaseline),
        1
    );

    // 2. Run Candidate (Coalesced4Col -> linear_gemv_ishizuki_k3_fused2_4col)
    let gen_candidate = 2002;
    {
        let _guard = GemvTelemetryGuard::begin(gen_candidate);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_fused2_mlp(
                &mut enc,
                &packed_a, 0, out_a, &gate_out_signs,
                &packed_b, 0, out_b, &up_out_signs,
                Some(&down_signs),
                &down_input_cand, &transformed, &down_signs, &transformed,
                &raw_gate_cand, &raw_up_cand,
                in_f, true, 0,
            )
            .expect("encode candidate fused2_mlp");
        enc.commit_and_wait().expect("commit");
    }
    assert_eq!(
        gemv_dispatch_count_for_generation(gen_candidate, GemvDecodeKernelMode::Coalesced4Col),
        1
    );

    // 3. Compare GELU-activated outputs
    let act_ref_vals = read_f16(&down_input_ref, out_a);
    let act_cand_vals = read_f16(&down_input_cand, out_a);

    assert!(act_cand_vals.iter().any(|&v| v.abs() > 1e-4), "candidate gelu output empty");

    let mut max_act_delta: f32 = 0.0;
    for i in 0..out_a {
        let delta = (act_cand_vals[i] - act_ref_vals[i]).abs();
        if delta > max_act_delta {
            max_act_delta = delta;
        }
    }
    println!("Max fused MLP GELU delta: {max_act_delta:.6}");
    assert!(
        max_act_delta <= 1.0e-2,
        "fused MLP output deviation exceeded tolerance: {max_act_delta}"
    );

    clear_gemv_decode_kernel_mode();
}

#[test]
fn test_down_proj_kernel_latency_microbenchmark() {
    let _lock = SERIAL.lock().unwrap();

    let Some(device) = Device::system_default() else {
        return;
    };
    let Ok(kernels) = LinearKernels::new() else {
        return;
    };
    let queue = device.new_command_queue();

    let in_f = 21504;
    let out_f = 5376;
    let packed_vec = build_packed_exl3(in_f, out_f, 99);
    let packed = device.new_buffer_with_data(
        packed_vec.as_ptr() as *const std::ffi::c_void,
        (packed_vec.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let transformed = device.new_buffer((in_f * 2) as u64, MTLResourceOptions::StorageModeShared);
    let raw = device.new_buffer((2 * out_f * 4) as u64, MTLResourceOptions::StorageModeShared);

    let measure_mode = |mode: GemvDecodeKernelMode| -> f64 {
        set_gemv_decode_kernel_mode(mode);
        // Warmup 5 iterations
        for _ in 0..5 {
            let mut enc = MetalEncoder::new(&queue).expect("encoder");
            kernels.encode_gemv_raw_sk2(&mut enc, &packed, 0, 1, Exl3Rate::Integer(BITS), in_f, out_f, &transformed, &raw).unwrap();
            enc.commit_and_wait().unwrap();
        }
        // Timed 20 iterations
        let start = Instant::now();
        for _ in 0..20 {
            let mut enc = MetalEncoder::new(&queue).expect("encoder");
            kernels.encode_gemv_raw_sk2(&mut enc, &packed, 0, 1, Exl3Rate::Integer(BITS), in_f, out_f, &transformed, &raw).unwrap();
            enc.commit_and_wait().unwrap();
        }
        let elapsed = start.elapsed();
        elapsed.as_secs_f64() * 1000.0 / 20.0
    };

    let t_baseline = measure_mode(GemvDecodeKernelMode::Historical15TpsBaseline);
    let t_candidate = measure_mode(GemvDecodeKernelMode::Coalesced4Col);

    println!("Down-proj latency per call: Baseline = {t_baseline:.3} ms, Candidate (4Col) = {t_candidate:.3} ms");
    clear_gemv_decode_kernel_mode();

    // Verify candidate does not heavily regress (> 1.25x baseline)
    assert!(
        t_candidate <= t_baseline * 1.25,
        "Candidate kernel latency regressed heavily: {t_candidate:.3} ms vs baseline {t_baseline:.3} ms"
    );
}
