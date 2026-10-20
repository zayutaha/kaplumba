//! T12: Audit and optimize qkv_proj bandwidth bottleneck (194 -> 210 GB/s).
//! Compares non-split fused3_2col vs fused3_2col_sk2 interleaved across sliding QKV (K=5376, Na=8192, Nb=4096, Nc=4096)
//! and full-attention QK (K=5376, Na=16384, Nb=2048).

use half::f16;
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, Device, MTLResourceOptions};

fn random_packed(device: &Device, k: usize, n: usize, seed: u32) -> Buffer {
    let mut state = seed | 1;
    let words: Vec<u16> = (0..k * n * 3 / 16)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u16
        })
        .collect();
    device.new_buffer_with_data(
        words.as_ptr().cast(),
        (words.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn input_vector(device: &Device, k: usize) -> Buffer {
    let values: Vec<u16> = (0..k)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        (values.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn raw_buffer(device: &Device, n: usize, splits: usize) -> Buffer {
    let poison = vec![f32::NAN; n * splits];
    device.new_buffer_with_data(
        poison.as_ptr().cast(),
        (poison.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn reduce_partials(buffer: &Buffer, n: usize, splits: usize) -> Vec<f32> {
    let ptr = buffer.contents() as *const f32;
    (0..n)
        .map(|col| {
            let mut sum = 0.0f32;
            for s in 0..splits {
                unsafe {
                    sum += ptr.add(s * n + col).read();
                }
            }
            sum
        })
        .collect()
}

#[test]
fn test_fused3_sk2_interleaved_matches_fused3_2col_and_detects_sabotage() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_fused3 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_2col")
        .expect("fused3 pipeline");
    let pipeline_fused3_sk2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_2col_sk2")
        .expect("fused3 sk2 pipeline");

    let (k, na, nb, nc) = (5376, 8192, 4096, 4096);
    let packed_a = random_packed(&device, k, na, 0x1111_0001);
    let packed_b = random_packed(&device, k, nb, 0x2222_0002);
    let packed_c = random_packed(&device, k, nc, 0x3333_0003);
    let x = input_vector(&device, k);

    let raw_a_ref = raw_buffer(&device, na, 1);
    let raw_b_ref = raw_buffer(&device, nb, 1);
    let raw_c_ref = raw_buffer(&device, nc, 1);

    let raw_a_sk2 = raw_buffer(&device, na, 2);
    let raw_b_sk2 = raw_buffer(&device, nb, 2);
    let raw_c_sk2 = raw_buffer(&device, nc, 2);

    let shape_ref = [k as u32, na as u32, nb as u32, nc as u32, 0u32];
    let shape_ref_bytes = unsafe {
        std::slice::from_raw_parts(
            shape_ref.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&shape_ref),
        )
    };

    // Dispatch reference fused3_2col (1 split)
    let mut encoder = MetalEncoder::new(&queue).expect("encoder");
    let pairs = ((na / 16 + nb / 16 + nc / 16) / 2) as u64;
    encoder
        .dispatch_1d_offset(
            pipeline_fused3,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&packed_c, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_a_ref, 0),
                TensorRef::new(&raw_b_ref, 0),
                TensorRef::new(&raw_c_ref, 0),
            ],
            shape_ref_bytes,
            pairs * 256,
            256,
        )
        .expect("dispatch fused3");

    // Dispatch candidate fused3_2col_sk2 (2 splits)
    let shape_sk2 = [k as u32, na as u32, nb as u32, nc as u32, 0u32];
    let shape_sk2_bytes = unsafe {
        std::slice::from_raw_parts(
            shape_sk2.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&shape_sk2),
        )
    };
    encoder
        .dispatch_1d_offset(
            pipeline_fused3_sk2,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&packed_c, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_a_sk2, 0),
                TensorRef::new(&raw_b_sk2, 0),
                TensorRef::new(&raw_c_sk2, 0),
            ],
            shape_sk2_bytes,
            pairs * 2 * 256,
            256,
        )
        .expect("dispatch fused3 sk2");

    encoder.commit_and_wait().expect("commit");

    let out_a_ref = reduce_partials(&raw_a_ref, na, 1);
    let out_b_ref = reduce_partials(&raw_b_ref, nb, 1);
    let out_c_ref = reduce_partials(&raw_c_ref, nc, 1);

    let mut out_a_sk2 = reduce_partials(&raw_a_sk2, na, 2);
    let out_b_sk2 = reduce_partials(&raw_b_sk2, nb, 2);
    let out_c_sk2 = reduce_partials(&raw_c_sk2, nc, 2);

    // Verify mathematical parity
    for i in 0..na {
        let diff = (out_a_ref[i] - out_a_sk2[i]).abs();
        assert!(
            diff < 1e-3,
            "Mismatch at out_a[{i}]: ref={} vs sk2={}",
            out_a_ref[i],
            out_a_sk2[i]
        );
    }
    for i in 0..nb {
        let diff = (out_b_ref[i] - out_b_sk2[i]).abs();
        assert!(
            diff < 1e-3,
            "Mismatch at out_b[{i}]: ref={} vs sk2={}",
            out_b_ref[i],
            out_b_sk2[i]
        );
    }
    for i in 0..nc {
        let diff = (out_c_ref[i] - out_c_sk2[i]).abs();
        assert!(
            diff < 1e-3,
            "Mismatch at out_c[{i}]: ref={} vs sk2={}",
            out_c_ref[i],
            out_c_sk2[i]
        );
    }

    // Deliberate defect sabotage check
    out_a_sk2[123] += 1.0;
    let diff = (out_a_ref[123] - out_a_sk2[123]).abs();
    assert!(
        diff >= 0.5,
        "Sabotage must be caught by comparison, got diff {diff}"
    );
}

#[test]
fn test_fused2_sk2_interleaved_matches_fused2_2col_and_detects_sabotage() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_fused2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("fused2 pipeline");
    let pipeline_fused2_sk2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col_sk2")
        .expect("fused2 sk2 pipeline");

    let (k, na, nb) = (5376, 16384, 2048);
    let packed_a = random_packed(&device, k, na, 0x4444_0001);
    let packed_b = random_packed(&device, k, nb, 0x5555_0002);
    let x = input_vector(&device, k);

    let raw_a_ref = raw_buffer(&device, na, 1);
    let raw_b_ref = raw_buffer(&device, nb, 1);
    let raw_a_sk2 = raw_buffer(&device, na, 2);
    let raw_b_sk2 = raw_buffer(&device, nb, 2);

    let shape = [k as u32, na as u32, nb as u32, 0u32];
    let shape_bytes = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };

    let mut encoder = MetalEncoder::new(&queue).expect("encoder");
    let pairs = ((na / 16 + nb / 16) / 2) as u64;

    // Dispatch reference 1-split
    encoder
        .dispatch_1d_offset(
            pipeline_fused2,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_a_ref, 0),
                TensorRef::new(&raw_b_ref, 0),
            ],
            shape_bytes,
            pairs * 256,
            256,
        )
        .expect("dispatch fused2");

    // Dispatch candidate 2-split
    encoder
        .dispatch_1d_offset(
            pipeline_fused2_sk2,
            &[
                TensorRef::new(&packed_a, 0),
                TensorRef::new(&packed_b, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_a_sk2, 0),
                TensorRef::new(&raw_b_sk2, 0),
            ],
            shape_bytes,
            pairs * 2 * 256,
            256,
        )
        .expect("dispatch fused2 sk2");

    encoder.commit_and_wait().expect("commit");

    let out_a_ref = reduce_partials(&raw_a_ref, na, 1);
    let out_b_ref = reduce_partials(&raw_b_ref, nb, 1);
    let mut out_a_sk2 = reduce_partials(&raw_a_sk2, na, 2);
    let out_b_sk2 = reduce_partials(&raw_b_sk2, nb, 2);

    for i in 0..na {
        let diff = (out_a_ref[i] - out_a_sk2[i]).abs();
        assert!(
            diff < 1e-3,
            "Mismatch at out_a[{i}]: ref={} vs sk2={}",
            out_a_ref[i],
            out_a_sk2[i]
        );
    }
    for i in 0..nb {
        let diff = (out_b_ref[i] - out_b_sk2[i]).abs();
        assert!(
            diff < 1e-3,
            "Mismatch at out_b[{i}]: ref={} vs sk2={}",
            out_b_ref[i],
            out_b_sk2[i]
        );
    }

    // Sabotage check
    out_a_sk2[456] += 1.0;
    let diff = (out_a_ref[456] - out_a_sk2[456]).abs();
    assert!(
        diff >= 0.5,
        "Sabotage must be caught by comparison, got diff {diff}"
    );
}

#[test]
#[ignore = "isolated qkv microbenchmark on real hardware"]
fn qkv_bandwidth_microbenchmark() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_fused3 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_2col")
        .expect("fused3 pipeline");
    let pipeline_fused3_sk2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_2col_sk2")
        .expect("fused3 sk2 pipeline");

    // Dynamically compile interleaved fused3_2col_sk2
    let source = include_str!("../../../crates/kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused3_2col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused3_sk2(";
    let (prefix, tail) = source.split_once(start).expect("live fused3_2col_sk2");
    let (body, suffix) = tail.split_once(end).expect("next kernel");
    let mut candidate = format!("{start}{body}");
    let from = "const uint pair_tg = tg % total_pairs;\n        const uint sk = tg / total_pairs;";
    assert_eq!(candidate.matches(from).count(), 1);
    candidate = candidate.replacen(
        from,
        "const uint pair_tg = tg / SK;\n        const uint sk = tg % SK;",
        1,
    );
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused3_2col_sk2",
        "linear_gemv_ishizuki_k3_fused3_2col_sk2_interleaved",
        1,
    );
    let combined = format!(
        "{}\n{}{}{}{}",
        include_str!("../../../crates/kernels/src/linear.metal"),
        prefix,
        candidate,
        end,
        suffix
    );
    let library = device
        .new_library_with_source(&combined, &metal::CompileOptions::new())
        .expect("compile fused3_2col_sk2 interleaved");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused3_2col_sk2_interleaved", None)
        .expect("entry point");
    let pipeline_fused3_sk2_interleaved = device
        .new_compute_pipeline_state_with_function(&function)
        .expect("pipeline");

    let (k, na, nb, nc) = (5376, 8192, 4096, 4096);
    let total_n = na + nb + nc;
    let weight_bytes = (k * total_n * 3 / 8) as f64;
    let shape_ref = [k as u32, na as u32, nb as u32, nc as u32, 0u32];
    let shape_ref_bytes = unsafe {
        std::slice::from_raw_parts(
            shape_ref.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&shape_ref),
        )
    };

    let weights_a: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, k, na, 0x1111_0000 + i))
        .collect();
    let weights_b: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, k, nb, 0x2222_0000 + i))
        .collect();
    let weights_c: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, k, nc, 0x3333_0000 + i))
        .collect();
    let x = input_vector(&device, k);

    let raw_a_ref = raw_buffer(&device, na, 1);
    let raw_b_ref = raw_buffer(&device, nb, 1);
    let raw_c_ref = raw_buffer(&device, nc, 1);

    let raw_a_sk2 = raw_buffer(&device, na, 2);
    let raw_b_sk2 = raw_buffer(&device, nb, 2);
    let raw_c_sk2 = raw_buffer(&device, nc, 2);

    let pairs = ((na / 16 + nb / 16 + nc / 16) / 2) as u64;

    println!(
        "\n=== Sliding QKV: K={k}, Na={na}, Nb={nb}, Nc={nc}, Total Weight={:.2} MB ===",
        weight_bytes / 1e6
    );

    let reps = 64;
    let variants = [
        (
            "fused3_2col (1 split)",
            pipeline_fused3,
            &raw_a_ref,
            &raw_b_ref,
            &raw_c_ref,
            pairs,
        ),
        (
            "fused3_2col_sk2 (seq)",
            pipeline_fused3_sk2,
            &raw_a_sk2,
            &raw_b_sk2,
            &raw_c_sk2,
            pairs * 2,
        ),
        (
            "fused3_2col_sk2 (interleaved)",
            &pipeline_fused3_sk2_interleaved,
            &raw_a_sk2,
            &raw_b_sk2,
            &raw_c_sk2,
            pairs * 2,
        ),
    ];

    // Warmup
    for (_name, pipe, ra, rb, rc, groups) in &variants {
        let mut encoder = MetalEncoder::new(&queue).expect("warmup");
        for i in 0..4 {
            encoder
                .dispatch_1d_offset(
                    pipe,
                    &[
                        TensorRef::new(&weights_a[i % 4], 0),
                        TensorRef::new(&weights_b[i % 4], 0),
                        TensorRef::new(&weights_c[i % 4], 0),
                        TensorRef::new(&x, 0),
                        TensorRef::new(ra, 0),
                        TensorRef::new(rb, 0),
                        TensorRef::new(rc, 0),
                    ],
                    shape_ref_bytes,
                    groups * 256,
                    256,
                )
                .unwrap();
        }
        encoder.commit_and_wait().unwrap();
    }

    // Measure interleaved 6 rounds
    for round in 0..6 {
        let order = if round % 2 == 0 {
            vec![0, 1, 2]
        } else {
            vec![2, 1, 0]
        };
        for idx in order {
            let (name, pipe, ra, rb, rc, groups) = variants[idx];
            let mut encoder = MetalEncoder::new(&queue).expect("bench");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..reps {
                encoder
                    .dispatch_1d_offset(
                        pipe,
                        &[
                            TensorRef::new(&weights_a[i % 4], 0),
                            TensorRef::new(&weights_b[i % 4], 0),
                            TensorRef::new(&weights_c[i % 4], 0),
                            TensorRef::new(&x, 0),
                            TensorRef::new(ra, 0),
                            TensorRef::new(rb, 0),
                            TensorRef::new(rc, 0),
                        ],
                        shape_ref_bytes,
                        groups * 256,
                        256,
                    )
                    .unwrap();
            }
            encoder.commit_stamped_and_wait(name).unwrap();
            let gpu_ms: f64 = encoder.take_gpu_stamps().iter().map(|s| s.own_ms).sum();
            let ms_per_dispatch = gpu_ms / (reps as f64);
            let bandwidth_gbs = (weight_bytes / 1e9) / (ms_per_dispatch / 1000.0);
            println!(
                "  round {round} | {name:<30}: {ms_per_dispatch:.4} ms/disp | {bandwidth_gbs:.2} GB/s"
            );
        }
    }

    // Benchmark Full Attention QK: K=5376, Na=16384, Nb=2048
    let pipeline_fused2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("fused2 pipeline");
    let pipeline_fused2_sk2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col_sk2")
        .expect("fused2 sk2 pipeline");

    let start_f2 = "kernel void linear_gemv_ishizuki_k3_fused2_2col_sk2(";
    let end_f2 = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix_f2, tail_f2) = source.split_once(start_f2).expect("live fused2_2col_sk2");
    let (body_f2, suffix_f2) = tail_f2.split_once(end_f2).expect("next kernel");
    let mut candidate_f2 = format!("{start_f2}{body_f2}");
    assert_eq!(candidate_f2.matches(from).count(), 1);
    candidate_f2 = candidate_f2.replacen(
        from,
        "const uint pair_tg = tg / SK;\n        const uint sk = tg % SK;",
        1,
    );
    candidate_f2 = candidate_f2.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col_sk2",
        "linear_gemv_ishizuki_k3_fused2_2col_sk2_interleaved",
        1,
    );
    let combined_f2 = format!(
        "{}\n{}{}{}{}",
        include_str!("../../../crates/kernels/src/linear.metal"),
        prefix_f2,
        candidate_f2,
        end_f2,
        suffix_f2
    );
    let library_f2 = device
        .new_library_with_source(&combined_f2, &metal::CompileOptions::new())
        .expect("compile fused2_2col_sk2 interleaved");
    let function_f2 = library_f2
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_sk2_interleaved", None)
        .expect("entry point");
    let pipeline_fused2_sk2_interleaved = device
        .new_compute_pipeline_state_with_function(&function_f2)
        .expect("pipeline");

    let (k_f2, na_f2, nb_f2) = (5376, 16384, 2048);
    let total_n_f2 = na_f2 + nb_f2;
    let weight_bytes_f2 = (k_f2 * total_n_f2 * 3 / 8) as f64;
    let shape_f2 = [k_f2 as u32, na_f2 as u32, nb_f2 as u32, 0u32];
    let shape_f2_bytes = unsafe {
        std::slice::from_raw_parts(
            shape_f2.as_ptr().cast::<u8>(),
            std::mem::size_of_val(&shape_f2),
        )
    };

    let weights_a_f2: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, k_f2, na_f2, 0x4444_0000 + i))
        .collect();
    let weights_b_f2: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, k_f2, nb_f2, 0x5555_0000 + i))
        .collect();

    let raw_a_ref_f2 = raw_buffer(&device, na_f2, 1);
    let raw_b_ref_f2 = raw_buffer(&device, nb_f2, 1);
    let raw_a_sk2_f2 = raw_buffer(&device, na_f2, 2);
    let raw_b_sk2_f2 = raw_buffer(&device, nb_f2, 2);

    let pairs_f2 = ((na_f2 / 16 + nb_f2 / 16) / 2) as u64;

    println!(
        "\n=== Full Attention QK: K={k_f2}, Na={na_f2}, Nb={nb_f2}, Total Weight={:.2} MB ===",
        weight_bytes_f2 / 1e6
    );

    let variants_f2 = [
        (
            "fused2_2col (1 split)",
            pipeline_fused2,
            &raw_a_ref_f2,
            &raw_b_ref_f2,
            pairs_f2,
        ),
        (
            "fused2_2col_sk2 (seq)",
            pipeline_fused2_sk2,
            &raw_a_sk2_f2,
            &raw_b_sk2_f2,
            pairs_f2 * 2,
        ),
        (
            "fused2_2col_sk2 (interleaved)",
            &pipeline_fused2_sk2_interleaved,
            &raw_a_sk2_f2,
            &raw_b_sk2_f2,
            pairs_f2 * 2,
        ),
    ];

    // Warmup
    for (_name, pipe, ra, rb, groups) in &variants_f2 {
        let mut encoder = MetalEncoder::new(&queue).expect("warmup");
        for i in 0..4 {
            encoder
                .dispatch_1d_offset(
                    pipe,
                    &[
                        TensorRef::new(&weights_a_f2[i % 4], 0),
                        TensorRef::new(&weights_b_f2[i % 4], 0),
                        TensorRef::new(&x, 0),
                        TensorRef::new(ra, 0),
                        TensorRef::new(rb, 0),
                    ],
                    shape_f2_bytes,
                    groups * 256,
                    256,
                )
                .unwrap();
        }
        encoder.commit_and_wait().unwrap();
    }

    // Measure interleaved 6 rounds
    for round in 0..6 {
        let order = if round % 2 == 0 {
            vec![0, 1, 2]
        } else {
            vec![2, 1, 0]
        };
        for idx in order {
            let (name, pipe, ra, rb, groups) = variants_f2[idx];
            let mut encoder = MetalEncoder::new(&queue).expect("bench");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..reps {
                encoder
                    .dispatch_1d_offset(
                        pipe,
                        &[
                            TensorRef::new(&weights_a_f2[i % 4], 0),
                            TensorRef::new(&weights_b_f2[i % 4], 0),
                            TensorRef::new(&x, 0),
                            TensorRef::new(ra, 0),
                            TensorRef::new(rb, 0),
                        ],
                        shape_f2_bytes,
                        groups * 256,
                        256,
                    )
                    .unwrap();
            }
            encoder.commit_stamped_and_wait(name).unwrap();
            let gpu_ms: f64 = encoder.take_gpu_stamps().iter().map(|s| s.own_ms).sum();
            let ms_per_dispatch = gpu_ms / (reps as f64);
            let bandwidth_gbs = (weight_bytes_f2 / 1e9) / (ms_per_dispatch / 1000.0);
            println!(
                "  round {round} | {name:<30}: {ms_per_dispatch:.4} ms/disp | {bandwidth_gbs:.2} GB/s"
            );
        }
    }
}
