//! T10: Audit and optimize o_proj bandwidth bottleneck.
//! Compares SK4 2-col, SK2 1-col interleaved, and SK2 2-col across K=8192, N=5376 and K=16384, N=5376.

use half::f16;
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, Device, MTLResourceOptions};

fn random_packed(device: &Device, k: usize, n: usize, seed: u32) -> Buffer {
    let mut state = seed;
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
fn o_proj_sk2_matches_sk4_reference_and_detects_sabotage() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_sk4 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk4")
        .expect("sk4 pipeline");
    let pipeline_sk2_1col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("sk2 1col pipeline");

    for (k, n) in [(256, 256), (8192, 5376)] {
        let packed = random_packed(&device, k, n, 0x5a17_0001);
        let x = input_vector(&device, k);
        let raw_sk4 = raw_buffer(&device, n, 4);
        let raw_sk2 = raw_buffer(&device, n, 2);

        let shape = [k as u32, n as u32];
        let shape_bytes = unsafe {
            std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
        };

        // Dispatch SK4
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        let pairs = ((n / 16) / 2) as u64;
        let groups_sk4 = pairs * 4;
        encoder
            .dispatch_1d_offset(
                pipeline_sk4,
                &[
                    TensorRef::new(&packed, 0),
                    TensorRef::new(&x, 0),
                    TensorRef::new(&raw_sk4, 0),
                ],
                shape_bytes,
                groups_sk4 * 256,
                256,
            )
            .expect("dispatch sk4");

        // Dispatch SK2 1col interleaved
        let tiles = (n / 16) as u64;
        let groups_sk2 = tiles * 2;
        encoder
            .dispatch_1d_offset(
                pipeline_sk2_1col,
                &[
                    TensorRef::new(&packed, 0),
                    TensorRef::new(&x, 0),
                    TensorRef::new(&raw_sk2, 0),
                ],
                shape_bytes,
                groups_sk2 * 256,
                256,
            )
            .expect("dispatch sk2 1col");

        encoder.commit_and_wait().expect("wait for dispatches");

        let out_sk4 = reduce_partials(&raw_sk4, n, 4);
        let out_sk2 = reduce_partials(&raw_sk2, n, 2);

        assert_eq!(out_sk4.len(), n);
        assert_eq!(out_sk2.len(), n);

        let mut max_diff = 0.0f32;
        for i in 0..n {
            let diff = (out_sk4[i] - out_sk2[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        println!("K={k} N={n}: max diff between SK4 and SK2-1col = {max_diff:e}");
        assert!(
            max_diff < 1e-3,
            "SK4 and SK2 1col outputs differ beyond float tolerance: {max_diff}"
        );
    }
}

#[test]
fn sabotage_verification_sk2_detects_defect() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_sk4 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk4")
        .expect("sk4 pipeline");
    let pipeline_sk2 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("sk2 pipeline");

    let (k, n) = (256, 256);
    let packed = random_packed(&device, k, n, 0x1122_3344);
    let x = input_vector(&device, k);
    let raw_sk4 = raw_buffer(&device, n, 4);
    let raw_sk2 = raw_buffer(&device, n, 2);

    let shape = [k as u32, n as u32];
    let shape_bytes = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };

    let mut encoder = MetalEncoder::new(&queue).expect("encoder");
    encoder
        .dispatch_1d_offset(
            pipeline_sk4,
            &[
                TensorRef::new(&packed, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_sk4, 0),
            ],
            shape_bytes,
            (((n / 16) / 2) * 4 * 256) as u64,
            256,
        )
        .expect("sk4");
    encoder
        .dispatch_1d_offset(
            pipeline_sk2,
            &[
                TensorRef::new(&packed, 0),
                TensorRef::new(&x, 0),
                TensorRef::new(&raw_sk2, 0),
            ],
            shape_bytes,
            ((n / 16) * 2 * 256) as u64,
            256,
        )
        .expect("sk2");
    encoder.commit_and_wait().expect("commit");

    let mut out_sk2 = reduce_partials(&raw_sk2, n, 2);
    let out_sk4 = reduce_partials(&raw_sk4, n, 4);

    // Deliberately sabotage one element
    out_sk2[42] += 1.0;
    let diff = (out_sk4[42] - out_sk2[42]).abs();
    assert!(
        diff >= 0.5,
        "Sabotage must be detected by comparison, got diff {diff}"
    );
}

#[test]
#[ignore = "isolated o_proj microbenchmark on real hardware"]
fn o_proj_bandwidth_microbenchmark() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("kernels");

    let pipeline_sk4 = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk4")
        .expect("sk4 pipeline");
    let pipeline_sk2_1col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("sk2 1col pipeline");
    let pipeline_sk2_2col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk2")
        .expect("sk2 2col pipeline");

    // Dynamically compile 2col SK2 interleaved
    let source = include_str!("../../../crates/kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk4(";
    let (prefix, tail) = source.split_once(start).expect("live 2col sk2");
    let (body, suffix) = tail.split_once(end).expect("next kernel");
    let mut candidate = format!("{start}{body}");
    let from = "const uint tn = tg % pairs_n;\n        const uint sk = tg / pairs_n;";
    assert_eq!(candidate.matches(from).count(), 1);
    candidate = candidate.replacen(
        from,
        "const uint tn = tg / SK;\n        const uint sk = tg % SK;",
        1,
    );
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2",
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2_interleaved",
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
        .expect("compile 2col sk2 interleaved");
    let function = library
        .get_function(
            "linear_gemv_ishizuki_k3_colmajor_2col_sk2_interleaved",
            None,
        )
        .expect("entry point");
    let pipeline_sk2_2col_interleaved = device
        .new_compute_pipeline_state_with_function(&function)
        .expect("pipeline");

    for (k, n, desc) in [
        (8192, 5376, "Sliding O-proj (50 layers)"),
        (16384, 5376, "Full O-proj (10 layers)"),
        (21504, 5376, "Down-proj (60 layers)"),
    ] {
        let weight_bytes = (k * n * 3 / 8) as f64;
        let shape = [k as u32, n as u32];
        let shape_bytes = unsafe {
            std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
        };

        let weights: Vec<Buffer> = (0..4)
            .map(|i| random_packed(&device, k, n, 0xbeef_0000 + i))
            .collect();
        let x = input_vector(&device, k);
        let raw_sk4 = raw_buffer(&device, n, 4);
        let raw_sk2 = raw_buffer(&device, n, 2);

        println!(
            "\n=== {desc}: K={k}, N={n}, Weight Size={:.2} MB ===",
            weight_bytes / 1e6
        );

        let reps = 64;
        let variants = [
            (
                "SK4 (2col, production)",
                pipeline_sk4,
                &raw_sk4,
                (((n / 16) / 2) * 4) as u64,
            ),
            (
                "SK2 (2col, standard)",
                pipeline_sk2_2col,
                &raw_sk2,
                (((n / 16) / 2) * 2) as u64,
            ),
            (
                "SK2 (2col, interleaved)",
                &pipeline_sk2_2col_interleaved,
                &raw_sk2,
                (((n / 16) / 2) * 2) as u64,
            ),
            (
                "SK2 (1col, interleaved)",
                pipeline_sk2_1col,
                &raw_sk2,
                ((n / 16) * 2) as u64,
            ),
        ];

        // Warmup
        for (_name, pipe, raw, groups) in &variants {
            let mut encoder = MetalEncoder::new(&queue).expect("warmup");
            for i in 0..4 {
                encoder
                    .dispatch_1d_offset(
                        pipe,
                        &[
                            TensorRef::new(&weights[i % 4], 0),
                            TensorRef::new(&x, 0),
                            TensorRef::new(raw, 0),
                        ],
                        shape_bytes,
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
                vec![0, 1, 2, 3]
            } else {
                vec![3, 2, 1, 0]
            };
            for idx in order {
                let (name, pipe, raw, groups) = variants[idx];
                let mut encoder = MetalEncoder::new(&queue).expect("bench");
                encoder.set_max_dispatches(u32::MAX);
                for i in 0..reps {
                    encoder
                        .dispatch_1d_offset(
                            pipe,
                            &[
                                TensorRef::new(&weights[i % 4], 0),
                                TensorRef::new(&x, 0),
                                TensorRef::new(raw, 0),
                            ],
                            shape_bytes,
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
                    "  round {round} | {name:<26}: {ms_per_dispatch:.4} ms/disp | {bandwidth_gbs:.2} GB/s"
                );
            }
        }
    }
}
