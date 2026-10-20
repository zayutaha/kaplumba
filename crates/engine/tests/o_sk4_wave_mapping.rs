//! Compare SK4 O-projection workgroup order without changing production routing.

use half::f16;
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

fn interleaved_pipeline(device: &Device, corrupt_output: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk4(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_4col(";
    let (prefix, tail) = source.split_once(start).expect("live SK4 kernel");
    let (body, suffix) = tail.split_once(end).expect("next kernel");
    let mut candidate = format!("{start}{body}");
    let from = "const uint tn = tg % pairs_n;\n        const uint sk = tg / pairs_n;";
    assert_eq!(candidate.matches(from).count(), 1);
    candidate = candidate.replacen(
        from,
        "const uint tn = tg / SK;\n        const uint sk = tg % SK;",
        1,
    );
    if corrupt_output {
        let from = "y[sk * N + out_tn * 16u + out_lane] = sum;";
        assert_eq!(candidate.matches(from).count(), 1);
        candidate =
            candidate.replacen(from, "y[sk * N + out_tn * 16u + out_lane] = sum + 1.0f;", 1);
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_2col_sk4",
        "linear_gemv_ishizuki_k3_colmajor_2col_sk4_interleaved",
        1,
    );
    let combined = format!(
        "{}\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        candidate,
        end,
        suffix
    );
    let library = device
        .new_library_with_source(&combined, &CompileOptions::new())
        .expect("compile SK4 order variant");
    let function = library
        .get_function(
            "linear_gemv_ishizuki_k3_colmajor_2col_sk4_interleaved",
            None,
        )
        .expect("SK4 order variant entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("SK4 order variant pipeline")
}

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

fn input(device: &Device, k: usize) -> Buffer {
    let values: Vec<u16> = (0..k)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        (values.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn output(device: &Device, n: usize) -> Buffer {
    let poison = vec![f32::NAN; n * 4];
    device.new_buffer_with_data(
        poison.as_ptr().cast(),
        (poison.len() * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read_bits(buffer: &Buffer, n: usize) -> Vec<u32> {
    let ptr = buffer.contents() as *const f32;
    (0..n)
        .map(|i| unsafe { ptr.add(i).read().to_bits() })
        .collect()
}

fn dispatch(
    encoder: &mut MetalEncoder,
    pipeline: &ComputePipelineState,
    packed: &Buffer,
    x: &Buffer,
    raw: &Buffer,
    k: usize,
    n: usize,
) {
    let shape = [k as u32, n as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed, 0),
                TensorRef::new(x, 0),
                TensorRef::new(raw, 0),
            ],
            params,
            (n / 32 * 4 * 256) as u64,
            256,
        )
        .expect("SK4 dispatch");
}

#[test]
fn interleaved_sk4_matches_live_partials_and_detects_bad_store() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("live kernels");
    let live = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk4")
        .expect("live SK4 pipeline");
    let interleaved = interleaved_pipeline(&device, false);
    let sabotaged = interleaved_pipeline(&device, true);

    for (k, n) in [(256, 256), (8192, 5376)] {
        let packed = random_packed(&device, k, n, 0x1289_75ad);
        let x = input(&device, k);
        let reference = output(&device, n);
        let candidate = output(&device, n);
        let mut encoder = MetalEncoder::new(&queue).expect("encoder");
        dispatch(&mut encoder, live, &packed, &x, &reference, k, n);
        dispatch(&mut encoder, &interleaved, &packed, &x, &candidate, k, n);
        encoder.commit_and_wait().expect("wait for SK4 outputs");
        let expected = read_bits(&reference, n * 4);
        let actual = read_bits(&candidate, n * 4);
        assert!(
            expected.iter().all(|&v| v != f32::NAN.to_bits()),
            "reference left unwritten partials"
        );
        assert_eq!(actual, expected, "SK4 partials differ at K={k} N={n}");
        if k == 8192 {
            let bad = output(&device, n);
            let mut encoder = MetalEncoder::new(&queue).expect("sabotage encoder");
            dispatch(&mut encoder, &sabotaged, &packed, &x, &bad, k, n);
            encoder.commit_and_wait().expect("wait for sabotage");
            assert_ne!(
                read_bits(&bad, n * 4),
                expected,
                "bad SK4 store escaped comparison"
            );
        }
    }
}

#[test]
#[ignore = "isolated O-projection SK4 workgroup order benchmark"]
fn interleaved_sk4_o_projection_microbenchmark() {
    const K: usize = 8192;
    const N: usize = 5376;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("live kernels");
    let live = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk4")
        .expect("live SK4 pipeline");
    let interleaved = interleaved_pipeline(&device, false);
    let weights: Vec<Buffer> = (0..4)
        .map(|i| random_packed(&device, K, N, 0x1289_75ad + i))
        .collect();
    let x = input(&device, K);
    let raw = output(&device, N);
    for pipeline in [live, &interleaved] {
        let mut encoder = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut encoder, pipeline, &weights[i % 4], &x, &raw, K, N);
        }
        encoder.commit_and_wait().expect("warmup");
    }
    for sample in 0..10 {
        for (label, pipeline) in if sample % 2 == 0 {
            [("live", live), ("interleaved", &interleaved)]
        } else {
            [("interleaved", &interleaved), ("live", live)]
        } {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, &weights[i % 4], &x, &raw, K, N);
            }
            encoder.commit_stamped_and_wait(label).expect("benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            println!("sample={sample} variant={label} gpu_ms={gpu_ms:.3}");
        }
    }
}
