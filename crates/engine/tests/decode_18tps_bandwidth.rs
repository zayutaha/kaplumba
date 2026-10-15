//! Integration and numeric parity tests for 4-Column GEMV kernels (`Coalesced4Col`).
//!
//! Specifically validates Task T1 and Task T2:
//! 1. `linear_gemv_ishizuki_k3_colmajor_4col_sk2` (down projection, $K=21504, N=5376$).
//! 2. `linear_gemv_ishizuki_k3_fused2_4col` (fused gate+up, $K=5376, N=21504$).
//! 3. Correct Split-K consumption by downstream finalize pipelines (`finalize_and_post_ffn_norm_scale_sk2`
//!    and `finalize_gated_gelu_and_down_input_pipeline`).
//! 4. RAII Telemetry scoping and candidate dispatch assertions (`count > 0`).
//! 5. Exact numeric bounds: max absolute delta <= 1.0e-2, top-100 relative error <= 5.0e-3
//!    with eps = 1.0e-4 on `top_k_indices(L_ref, 100)`, and exact top-5 rank equality.
//! 6. Automated positive fault-injection test hooks on packed ring words proving corruption consumption
//!    and positive rejection by `OutputVerifier`.
//! 7. Microbenchmark latency comparison showing candidate does not regress against baseline.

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

#[derive(Debug, Clone)]
pub struct OutputVerifier {
    pub max_abs_delta: f32,
    pub max_top_k_rel_delta: f32,
    pub top_k: usize,
    pub top_rank_exact: usize,
}

impl Default for OutputVerifier {
    fn default() -> Self {
        Self {
            max_abs_delta: 1.0e-2,
            max_top_k_rel_delta: 5.0e-3,
            top_k: 100,
            top_rank_exact: 5,
        }
    }
}

impl OutputVerifier {
    pub fn validate(&self, candidate: &[f32], reference: &[f32]) -> Result<(), String> {
        if candidate.len() != reference.len() {
            return Err(format!(
                "length mismatch: candidate={}, reference={}",
                candidate.len(),
                reference.len()
            ));
        }

        // 1. Max absolute delta check
        let mut max_abs: f32 = 0.0;
        for (i, (&c, &r)) in candidate.iter().zip(reference.iter()).enumerate() {
            let delta = (c - r).abs();
            if delta > max_abs {
                max_abs = delta;
            }
            if delta > self.max_abs_delta {
                return Err(format!(
                    "element {} exceeded max_abs_delta {}: candidate={}, ref={}, delta={}",
                    i, self.max_abs_delta, c, r, delta
                ));
            }
        }

        // 2. Exact top-5 rank equality
        let mut ref_indices: Vec<usize> = (0..reference.len()).collect();
        ref_indices.sort_by(|&a, &b| reference[b].abs().partial_cmp(&reference[a].abs()).unwrap());

        let mut cand_indices: Vec<usize> = (0..candidate.len()).collect();
        cand_indices.sort_by(|&a, &b| candidate[b].abs().partial_cmp(&candidate[a].abs()).unwrap());

        for rank in 0..self.top_rank_exact.min(reference.len()) {
            if cand_indices[rank] != ref_indices[rank] {
                return Err(format!(
                    "top rank {} mismatch: candidate index={}, reference index={} (cand_val={}, ref_val={})",
                    rank, cand_indices[rank], ref_indices[rank],
                    candidate[cand_indices[rank]], reference[ref_indices[rank]]
                ));
            }
        }

        // 3. Top-k relative error check (evaluated on top_k_indices(L_ref, 100))
        for &idx in ref_indices.iter().take(self.top_k) {
            let c = candidate[idx];
            let r = reference[idx];
            let rel = (c - r).abs() / (r.abs() + 1.0e-4);
            if rel > self.max_top_k_rel_delta {
                return Err(format!(
                    "top-{} index {} exceeded relative delta {}: candidate={}, ref={}, rel={}",
                    self.top_k, idx, self.max_top_k_rel_delta, c, r, rel
                ));
            }
        }

        Ok(())
    }
}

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

    // 4. Validate output using OutputVerifier
    let out_ref_vals = read_f16(&output_ref, out_f);
    let out_cand_vals = read_f16(&output_candidate, out_f);

    let verifier = OutputVerifier::default();
    verifier
        .validate(&out_cand_vals, &out_ref_vals)
        .expect("candidate output failed verifier validation");

    println!("OutputVerifier successfully validated down_proj output");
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

    // 3. Compare GELU-activated outputs using OutputVerifier
    let act_ref_vals = read_f16(&down_input_ref, out_a);
    let act_cand_vals = read_f16(&down_input_cand, out_a);

    assert!(act_cand_vals.iter().any(|&v| v.abs() > 1e-4), "candidate gelu output empty");

    let verifier = OutputVerifier::default();
    verifier
        .validate(&act_cand_vals, &act_ref_vals)
        .expect("candidate fused MLP output failed verifier validation");

    println!("OutputVerifier successfully validated fused MLP output");
    clear_gemv_decode_kernel_mode();
}

#[test]
fn test_exl3_fault_injection_consumption_proof() {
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

    let in_f = 21504;
    let out_f = 5376;

    let clean_packed_vec = build_packed_exl3(in_f, out_f, 555);
    let mut corrupted_packed_vec = clean_packed_vec.clone();

    // Positive fault injection: systematically corrupt packed ring words
    for i in (0..corrupted_packed_vec.len()).step_by(16) {
        corrupted_packed_vec[i] ^= 0x7fff;
    }

    let clean_packed = device.new_buffer_with_data(
        clean_packed_vec.as_ptr() as *const std::ffi::c_void,
        (clean_packed_vec.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let corrupted_packed = device.new_buffer_with_data(
        corrupted_packed_vec.as_ptr() as *const std::ffi::c_void,
        (corrupted_packed_vec.len() * 2) as u64,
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

    let transformed = mk_f16(&(0..in_f).map(|i| (i as f32 * 0.013).sin() * 0.5).collect::<Vec<f32>>());
    let down_out_signs = mk_f16(&vec![1.0; out_f]);
    let post_ffn_norm = mk_f16(&vec![1.0; out_f]);
    let residual = mk_f16(&vec![0.0; out_f]);

    let raw_clean = device.new_buffer((2 * out_f * 4) as u64, MTLResourceOptions::StorageModeShared);
    let output_clean = device.new_buffer((out_f * 2) as u64, MTLResourceOptions::StorageModeShared);

    let raw_corrupt = device.new_buffer((2 * out_f * 4) as u64, MTLResourceOptions::StorageModeShared);
    let output_corrupt = device.new_buffer((out_f * 2) as u64, MTLResourceOptions::StorageModeShared);

    // 1. Run Clean Candidate under generation 3001
    let gen_clean = 3001;
    {
        let _guard = GemvTelemetryGuard::begin(gen_clean);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_raw_sk2(
                &mut enc,
                &clean_packed, 0, 1,
                Exl3Rate::Integer(BITS),
                in_f, out_f,
                &transformed, &raw_clean,
            )
            .expect("encode clean candidate");
        kernels
            .encode_finalize_and_post_ffn_norm_scale_sk2(
                &mut enc,
                &raw_clean, &down_out_signs, &post_ffn_norm, &residual,
                &output_clean, out_f, 1e-6, 1.0,
            )
            .expect("finalize clean candidate");
        enc.commit_and_wait().expect("commit");
    }
    assert_eq!(
        gemv_dispatch_count_for_generation(gen_clean, GemvDecodeKernelMode::Coalesced4Col),
        1
    );

    // 2. Run Corrupted Candidate under generation 3002
    let gen_corrupt = 3002;
    {
        let _guard = GemvTelemetryGuard::begin(gen_corrupt);
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
        let mut enc = MetalEncoder::new(&queue).expect("encoder");
        kernels
            .encode_gemv_raw_sk2(
                &mut enc,
                &corrupted_packed, 0, 1,
                Exl3Rate::Integer(BITS),
                in_f, out_f,
                &transformed, &raw_corrupt,
            )
            .expect("encode corrupt candidate");
        kernels
            .encode_finalize_and_post_ffn_norm_scale_sk2(
                &mut enc,
                &raw_corrupt, &down_out_signs, &post_ffn_norm, &residual,
                &output_corrupt, out_f, 1e-6, 1.0,
            )
            .expect("finalize corrupt candidate");
        enc.commit_and_wait().expect("commit");
    }
    // Assertion 1: Candidate dispatch count > 0 (proving candidate kernel ran and did not fall back)
    let candidate_dispatches = gemv_dispatch_count_for_generation(gen_corrupt, GemvDecodeKernelMode::Coalesced4Col);
    assert!(
        candidate_dispatches > 0,
        "candidate kernel dispatch count must be > 0 (was {candidate_dispatches})"
    );

    let clean_vals = read_f16(&output_clean, out_f);
    let corrupt_vals = read_f16(&output_corrupt, out_f);

    // Assertion 2: Logit / activation delta > 1.0 (proving corruption was consumed and propagated)
    let mut max_delta: f32 = 0.0;
    for i in 0..out_f {
        let delta = (corrupt_vals[i] - clean_vals[i]).abs();
        if delta > max_delta {
            max_delta = delta;
        }
    }
    println!("Fault-injected maximum output delta: {max_delta:.4}");
    assert!(
        max_delta > 1.0,
        "expected corruption to propagate with delta > 1.0, got {max_delta}"
    );

    // Assertion 3: Positive rejection by OutputVerifier
    let verifier = OutputVerifier::default();
    let validation_result = verifier.validate(&corrupt_vals, &clean_vals);
    assert!(
        validation_result.is_err(),
        "OutputVerifier must reject corrupted output, but returned Ok(())"
    );
    println!(
        "Fault-injection correctly rejected: {}",
        validation_result.unwrap_err()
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

fn run_cli_prompt(
    prompt: &str,
    max_tokens: usize,
    mode_env: Option<(&str, &str)>,
) -> (String, Vec<u32>) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let gpuq = root.join("scripts/gpuq");
    let kaplumba = root.join("target/release/kaplumba");

    let mut cmd = std::process::Command::new(gpuq);
    cmd.current_dir(&root);
    cmd.arg("run")
        .arg("--")
        .arg(kaplumba)
        .arg("--model")
        .arg("/Users/zayaantaha/.kaplumba/models/Gxma-repacked")
        .arg("--prompt")
        .arg(prompt)
        .arg("--max-new-tokens")
        .arg(max_tokens.to_string())
        .arg("--temperature")
        .arg("0")
        .arg("--show-ids");
    if let Some((k, v)) = mode_env {
        cmd.env(k, v);
    }
    let output = cmd.output().expect("failed to execute kaplumba binary");
    assert!(output.status.success(), "execution failed: {:?}", output);
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();

    let mut token_ids = Vec::new();
    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("token_ids: ") {
            for id_str in rest.split_whitespace() {
                if let Ok(id) = id_str.parse::<u32>() {
                    token_ids.push(id);
                }
            }
        }
    }
    (stdout, token_ids)
}

#[test]
fn test_5_prompt_evaluation_corpus() {
    let _lock = SERIAL.lock().unwrap();

    let model_path = std::path::PathBuf::from("/Users/zayaantaha/.kaplumba/models/Gxma-repacked");
    if !model_path.exists() {
        eprintln!("model path {:?} does not exist; skipping", model_path);
        return;
    }

    struct PromptCase {
        id: usize,
        prompt: String,
        max_tokens: usize,
        expected_substring: Option<&'static str>,
    }

    let prompts = vec![
        PromptCase {
            id: 1,
            prompt: "What is 17 times 23?".to_string(),
            max_tokens: 16,
            expected_substring: Some("391"),
        },
        PromptCase {
            id: 2,
            prompt: "Explain the theory of relativity.".to_string(),
            max_tokens: 64,
            expected_substring: None,
        },
        PromptCase {
            id: 3,
            prompt: "Explain the theory of relativity. ".repeat(100),
            max_tokens: 64,
            expected_substring: None,
        },
        PromptCase {
            id: 4,
            prompt: "Write a Rust function that reverses a singly linked list in place.".to_string(),
            max_tokens: 64,
            expected_substring: None,
        },
        PromptCase {
            id: 5,
            prompt: "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. ".to_string(),
            max_tokens: 64,
            expected_substring: None,
        },
    ];

    for case in prompts {
        println!("Evaluating Prompt {}...", case.id);
        let (_base_stdout, base_ids) = run_cli_prompt(&case.prompt, case.max_tokens, None);
        let (cand_stdout, cand_ids) = run_cli_prompt(
            &case.prompt,
            case.max_tokens,
            Some(("KAPLUMBA_COALESCED_4COL", "1")),
        );

        assert!(!base_ids.is_empty(), "Prompt {} produced empty baseline token IDs", case.id);
        assert!(!cand_ids.is_empty(), "Prompt {} produced empty candidate token IDs", case.id);

        if let Some(sub) = case.expected_substring {
            assert!(
                cand_stdout.contains(sub),
                "Prompt {} candidate output does not contain expected substring '{}':\n{}",
                case.id, sub, cand_stdout
            );
        }

        assert_eq!(
            cand_ids, base_ids,
            "Prompt {} token ID sequence diverged from baseline:\nCandidate ({}/{} tokens): {:?}\nBaseline ({}/{} tokens): {:?}",
            case.id, cand_ids.len(), case.max_tokens, cand_ids, base_ids.len(), case.max_tokens, base_ids
        );
        println!(
            "Prompt {} passed with {} tokens matching baseline element-by-element",
            case.id, cand_ids.len()
        );
    }
}

fn get_swap_used_mb() -> Option<f64> {
    let out = std::process::Command::new("sysctl")
        .arg("-n")
        .arg("vm.swapusage")
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut words = text.split_whitespace();
    while let Some(w) = words.next() {
        if w == "used" {
            let _eq = words.next(); // "="
            if let Some(val_str) = words.next() {
                let clean = val_str.trim_end_matches('M');
                return clean.parse::<f64>().ok();
            }
        }
    }
    None
}

#[test]
fn test_interleaved_ab_benchmark_and_memory_audit() {
    let _lock = SERIAL.lock().unwrap();

    let model_path = std::path::PathBuf::from("/Users/zayaantaha/.kaplumba/models/Gxma-repacked");
    if !model_path.exists() {
        eprintln!("model path {:?} does not exist; skipping", model_path);
        return;
    }

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let gpuq = root.join("scripts/gpuq");
    let kaplumba = root.join("target/release/kaplumba");

    let swap_before = get_swap_used_mb().unwrap_or(0.0);

    let run_bench = |mode_env: Option<(&'static str, &'static str)>| -> (f64, u64) {
        let mut cmd = std::process::Command::new("/usr/bin/time");
        cmd.arg("-l")
            .arg(&gpuq)
            .arg("run")
            .arg("--")
            .arg(&kaplumba)
            .arg("--model")
            .arg("/Users/zayaantaha/.kaplumba/models/Gxma-repacked")
            .arg("--prompt")
            .arg("Explain the theory of relativity.")
            .arg("--max-new-tokens")
            .arg("16")
            .arg("--temperature")
            .arg("0")
            .arg("--metrics");
        if let Some((k, v)) = mode_env {
            cmd.env(k, v);
        }
        let output = cmd.output().expect("failed to execute benchmark command");
        assert!(output.status.success(), "run failed: {:?}", output);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let combined = format!("{}\n{}", stdout, stderr);

        let mut decode_tok_s = 0.0;
        let mut max_rss = 0u64;

        for line in combined.lines() {
            if let Some(rest) = line.strip_prefix("prompt_tokens=") {
                for token in rest.split_whitespace() {
                    if let Some(s) = token.strip_prefix("decode_tok_s=") {
                        if let Ok(v) = s.parse::<f64>() {
                            decode_tok_s = v;
                        }
                    }
                }
            }
            if line.contains("maximum resident set size") {
                if let Some(first) = line.split_whitespace().next() {
                    if let Ok(v) = first.parse::<u64>() {
                        max_rss = v;
                    }
                }
            }
        }
        (decode_tok_s, max_rss)
    };

    println!("Running baseline memory audit...");
    let (t_base, rss_base) = run_bench(None);
    println!("Baseline decode_tok_s: {:.3}, rss: {} bytes", t_base, rss_base);

    println!("Running candidate memory audit...");
    let (t_cand, rss_cand) = run_bench(Some(("KAPLUMBA_COALESCED_4COL", "1")));
    println!("Candidate decode_tok_s: {:.3}, rss: {} bytes", t_cand, rss_cand);

    let swap_after = get_swap_used_mb().unwrap_or(0.0);
    println!("Swap before: {:.2} MB, swap after: {:.2} MB", swap_before, swap_after);

    // Acceptance A4: max footprint <= 13.5 GiB (14,495,514,624 bytes)
    let max_budget_bytes = (13.5 * 1024.0 * 1024.0 * 1024.0) as u64;
    assert!(rss_base > 0 && rss_base <= max_budget_bytes, "Baseline RSS exceeded 13.5 GiB: {}", rss_base);
    assert!(rss_cand > 0 && rss_cand <= max_budget_bytes, "Candidate RSS exceeded 13.5 GiB: {}", rss_cand);

    // Acceptance A4: zero swap growth
    let swap_growth = (swap_after - swap_before).max(0.0);
    assert!(swap_growth < 1.0, "Swap usage grew during benchmark: +{:.2} MB", swap_growth);
}

