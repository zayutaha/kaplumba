use half::f16;
#[cfg(target_arch = "aarch64")]
use kaplumba_engine::exl3::decode_mcg_state4_simd;
use kaplumba_engine::exl3::{
    BitRate, Codebook, TILE_SIZE, decode_tile, pack_integer_states, reorder_tensor_to_colmajor,
    unpack_trellis, unpermute_tile,
};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, Device, MTLResourceOptions};
use std::hint::black_box;
use std::time::{Duration, Instant};

const MCG: u8 = 3;

fn upload(device: &Device, bytes: &[u8]) -> Buffer {
    device.new_buffer_with_data(
        bytes.as_ptr().cast(),
        bytes.len() as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn raw_float_bits(buffer: &Buffer, count: usize) -> Vec<u32> {
    let ptr = buffer.contents() as *const f32;
    (0..count)
        .map(|index| unsafe { ptr.add(index).read() }.to_bits())
        .collect()
}

fn decode_mcg_tile_simd(packed: &[u16]) -> [f32; TILE_SIZE] {
    #[cfg(target_arch = "aarch64")]
    {
        let states = unpack_trellis(packed, BitRate::Integer(MCG)).expect("unpack SIMD tile");
        let mut values = [0.0f32; TILE_SIZE];
        for (index, chunk) in states.chunks_exact(4).enumerate() {
            let decoded = decode_mcg_state4_simd(chunk.try_into().expect("four codes"));
            values[index * 4..index * 4 + 4].copy_from_slice(&decoded);
        }
        unpermute_tile(&values)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        decode_tile(packed, BitRate::Integer(MCG), Codebook::Mcg).expect("decode MCG tile")
    }
}

fn cpu_accumulate_tile(
    lane_acc: &mut [[[f32; 4]; 16]; 8],
    lane_acc_second: &mut [[[f32; 4]; 16]; 8],
    row_major_tiles: &[u16],
    x: &[f16],
    tiles_n: usize,
    output_tile: usize,
    sg: usize,
    tile_k: usize,
    second_bank: bool,
    use_simd_decode: bool,
) {
    let tile_index = (tile_k * tiles_n + output_tile) * 48;
    let tile = if use_simd_decode {
        decode_mcg_tile_simd(&row_major_tiles[tile_index..tile_index + 48])
    } else {
        decode_tile(
            &row_major_tiles[tile_index..tile_index + 48],
            BitRate::Integer(MCG),
            Codebook::Mcg,
        )
        .expect("decode packed tile")
    };
    for output_lane in 0..16 {
        for quad in 0..4 {
            let r0 = quad * 2;
            let inputs = [r0, r0 + 1, r0 + 8, r0 + 9];
            let mut dot = 0.0f32;
            for input_lane in inputs {
                let input = tile_k * 16 + input_lane;
                let weight = f16::from_f32(tile[input_lane * 16 + output_lane]).to_f32();
                dot += x[input].to_f32() * weight;
            }
            let acc = if second_bank {
                &mut lane_acc_second[sg][output_lane][quad]
            } else {
                &mut lane_acc[sg][output_lane][quad]
            };
            *acc += dot;
        }
    }
}

fn cpu_tile_partials_production_order(
    row_major_tiles: &[u16],
    x: &[f16],
    k: usize,
    n: usize,
    split_double_unroll_accumulators: bool,
    tile_start: usize,
    tile_end: usize,
    use_simd_decode: bool,
) -> Vec<f32> {
    const SG: usize = 8;
    const SK: usize = 2;
    let tiles_k = k / 16;
    let tiles_n = n / 16;
    let mut raw = vec![0.0f32; n * 2];
    for split in 0..SK {
        let k_start = split * (tiles_k / SK);
        let k_end = k_start + tiles_k / SK;
        let step = SG * 2;
        let k_unroll_end = k_start + ((k_end - k_start) / step) * step;
        for output_tile in tile_start..tile_end {
            let mut lane_acc = [[[0.0f32; 4]; 16]; SG];
            let mut lane_acc_second = [[[0.0f32; 4]; 16]; SG];
            for sg in 0..SG {
                let mut tk = k_start + sg * 2;
                while tk + step < k_unroll_end {
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tk,
                        false,
                        use_simd_decode,
                    );
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tk + 1,
                        false,
                        use_simd_decode,
                    );
                    let tkx = tk + step;
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tkx,
                        split_double_unroll_accumulators,
                        use_simd_decode,
                    );
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tkx + 1,
                        split_double_unroll_accumulators,
                        use_simd_decode,
                    );
                    tk += 2 * step;
                }
                while tk < k_unroll_end {
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tk,
                        false,
                        use_simd_decode,
                    );
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tk + 1,
                        false,
                        use_simd_decode,
                    );
                    tk += step;
                }
                if split_double_unroll_accumulators {
                    for output_lane in 0..16 {
                        for quad in 0..4 {
                            lane_acc[sg][output_lane][quad] +=
                                lane_acc_second[sg][output_lane][quad];
                        }
                    }
                }
                let mut tail = k_unroll_end + sg;
                while tail < k_end {
                    cpu_accumulate_tile(
                        &mut lane_acc,
                        &mut lane_acc_second,
                        row_major_tiles,
                        x,
                        tiles_n,
                        output_tile,
                        sg,
                        tail,
                        false,
                        use_simd_decode,
                    );
                    tail += SG;
                }
            }
            for output_lane in 0..16 {
                let mut sum = 0.0f32;
                for q in lane_acc {
                    sum += (q[output_lane][0] + q[output_lane][1])
                        + (q[output_lane][2] + q[output_lane][3]);
                }
                raw[split * n + output_tile * 16 + output_lane] = sum;
            }
        }
    }
    raw
}

fn cpu_tile_partials_fused3_sk2(
    row_major_tiles: &[u16],
    x: &[f16],
    k: usize,
    n: usize,
) -> Vec<f32> {
    const SG_VIRTUAL: usize = 8;
    const SK: usize = 2;
    let tiles_k = k / 16;
    let tiles_n = n / 16;
    let k_per_split = ((tiles_k / SK) / 32) * 32;
    let mut raw = vec![0.0f32; n * SK];
    for split in 0..SK {
        let k_start = split * k_per_split;
        let k_end = if split == SK - 1 {
            tiles_k
        } else {
            k_start + k_per_split
        };
        let step = 32;
        let k_unroll_end = k_start + ((k_end - k_start) / step) * step;
        for output_tile in 0..tiles_n {
            let mut red = [[0.0f32; 16]; SG_VIRTUAL];
            for vsg in 0..SG_VIRTUAL {
                let mut part = [[0.0f32; 4]; 16];
                let mut add_tile = |tile_k: usize| {
                    let tile_index = (tile_k * tiles_n + output_tile) * 48;
                    let tile = decode_tile(
                        &row_major_tiles[tile_index..tile_index + 48],
                        BitRate::Integer(MCG),
                        Codebook::Mcg,
                    )
                    .expect("decode packed QKV tile");
                    for output_lane in 0..16 {
                        for quad in 0..4 {
                            let r0 = quad * 2;
                            let inputs = [r0, r0 + 1, r0 + 8, r0 + 9];
                            let input = inputs.map(|lane| x[tile_k * 16 + lane].to_f32());
                            let w = inputs
                                .map(|lane| f16::from_f32(tile[lane * 16 + output_lane]).to_f32());
                            let product_sum = input[0] * w[0]
                                + input[1] * w[1]
                                + input[2] * w[2]
                                + input[3] * w[3];
                            part[output_lane][quad] += product_sum;
                        }
                    }
                };
                let mut tk = k_start + vsg * 4;
                while tk < k_unroll_end {
                    for offset in 0..4 {
                        add_tile(tk + offset);
                    }
                    tk += step;
                }
                let mut tail = k_unroll_end + vsg;
                while tail < k_end {
                    add_tile(tail);
                    tail += SG_VIRTUAL;
                }
                for output_lane in 0..16 {
                    let q = part[output_lane];
                    let sum = (q[0] + q[1]) + (q[2] + q[3]);
                    red[vsg][output_lane] = sum;
                }
            }
            for output_lane in 0..16 {
                let mut sum = 0.0f32;
                for group in &red {
                    sum += group[output_lane];
                }
                raw[split * n + output_tile * 16 + output_lane] = sum;
            }
        }
    }
    raw
}

fn cpu_finalize_sk2_reference(raw: &[u32], n: usize) -> Vec<u16> {
    let mut output = Vec::with_capacity(n);
    for block in 0..n / 128 {
        let mut values = (0..128)
            .map(|lane| {
                f32::from_bits(raw[block * 128 + lane])
                    + f32::from_bits(raw[n + block * 128 + lane])
            })
            .collect::<Vec<_>>();
        let mut width = 1;
        while width < 128 {
            for start in (0..128).step_by(width * 2) {
                for offset in 0..width {
                    let left = values[start + offset];
                    let right = values[start + offset + width];
                    values[start + offset] = left + right;
                    values[start + offset + width] = left - right;
                }
            }
            width *= 2;
        }
        output.extend(
            values
                .into_iter()
                .map(|value| f16::from_f32(value * 0.08838834764831845f32).to_bits()),
        );
    }
    output
}

fn assert_production_finalize_sk2(device: &Device, raw: &Buffer, n: usize) {
    assert_eq!(n % 128, 0);
    let kernels = LinearKernels::new().expect("production finalizer pipelines");
    let signs_words = vec![f16::from_f32(1.0).to_bits(); n];
    let signs = upload(device, bytemuck_u16_bytes(&signs_words));
    const CANARY: u16 = 0x7e55;
    const CANARY_WORDS: usize = 32;
    let output = device.new_buffer(
        ((n + CANARY_WORDS) * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    unsafe {
        let ptr = output.contents() as *mut u16;
        for index in 0..n + CANARY_WORDS {
            ptr.add(index).write(CANARY);
        }
    }
    let blocks = (n / 128) as u32;
    let params = unsafe {
        std::slice::from_raw_parts(
            (&blocks as *const u32).cast::<u8>(),
            std::mem::size_of::<u32>(),
        )
    };
    let queue = device.new_command_queue();
    let mut encoder = MetalEncoder::new(&queue).expect("finalizer encoder");
    encoder
        .dispatch_1d(
            &kernels.finalize_simd_sk2_pipeline,
            &[Some(raw), Some(&signs), Some(&output)],
            params,
            (blocks * 32) as u64,
            32,
        )
        .expect("dispatch production SK2 finalizer");
    encoder.commit_and_wait().expect("wait for SK2 finalizer");
    let ptr = output.contents() as *const u16;
    let actual = (0..n)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect::<Vec<_>>();
    let actual_canary = (n..n + CANARY_WORDS)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect::<Vec<_>>();
    assert!(
        actual_canary.iter().all(|&value| value == CANARY),
        "production SK2 finalizer overwrote output canary"
    );
    let raw_bits = raw_float_bits(raw, n * 2);
    let expected = cpu_finalize_sk2_reference(&raw_bits, n);
    assert_eq!(expected, actual, "production SK2 finalizer FP16 mismatch");
}

fn assert_production_finalize_gated_gelu_sk2(
    device: &Device,
    raw_gate: &Buffer,
    raw_up: &Buffer,
    cpu_gate: &[f32],
    cpu_up: &[f32],
    n: usize,
) {
    assert_eq!(n % 128, 0);
    assert_eq!(cpu_gate.len(), n * 2);
    assert_eq!(cpu_up.len(), n * 2);
    let kernels = LinearKernels::new().expect("production Gate/Up finalizer pipelines");
    let signs_words = vec![f16::from_f32(1.0).to_bits(); n];
    let signs_gate = upload(device, bytemuck_u16_bytes(&signs_words));
    let signs_up = upload(device, bytemuck_u16_bytes(&signs_words));
    const CANARY: u16 = 0x7e55;
    const CANARY_WORDS: usize = 32;
    let blocks = (n / 128) as u32;
    let params = unsafe {
        std::slice::from_raw_parts(
            (&blocks as *const u32).cast::<u8>(),
            std::mem::size_of::<u32>(),
        )
    };
    let queue = device.new_command_queue();
    let run_finalizer = |gate: &Buffer, up: &Buffer| {
        let output = device.new_buffer(
            ((n + CANARY_WORDS) * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let ptr = output.contents() as *mut u16;
            for index in 0..n + CANARY_WORDS {
                ptr.add(index).write(CANARY);
            }
        }
        let mut encoder = MetalEncoder::new(&queue).expect("Gate/Up finalizer encoder");
        encoder
            .dispatch_1d(
                &kernels.finalize_gated_gelu_sk2_pipeline,
                &[
                    Some(gate),
                    Some(&signs_gate),
                    Some(up),
                    Some(&signs_up),
                    Some(&output),
                ],
                params,
                (blocks * 32) as u64,
                32,
            )
            .expect("dispatch production fused Gate/Up finalizer");
        encoder
            .commit_and_wait()
            .expect("wait for Gate/Up finalizer");
        let ptr = output.contents() as *const u16;
        let actual = (0..n)
            .map(|index| unsafe { ptr.add(index).read() })
            .collect::<Vec<_>>();
        let canary = (n..n + CANARY_WORDS)
            .map(|index| unsafe { ptr.add(index).read() })
            .collect::<Vec<_>>();
        assert!(canary.iter().all(|&value| value == CANARY));
        actual
    };
    let production = run_finalizer(raw_gate, raw_up);
    let cpu_gate_buffer = upload(device, bytemuck_f32_bytes(cpu_gate));
    let cpu_up_buffer = upload(device, bytemuck_f32_bytes(cpu_up));
    let candidate = run_finalizer(&cpu_gate_buffer, &cpu_up_buffer);
    assert_eq!(
        candidate, production,
        "CPU Gate/Up output after production finalizer"
    );
}

#[test]
fn cpu_tile_candidate_matches_active_production_sk2_raw_partials() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping CPU/GPU GEMV oracle");
        return;
    };
    for (case, (k, n)) in [
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (32, 16),
        (256, 16),
        (512, 32),
        (1024, 16),
        (5376, 5376),
    ]
    .into_iter()
    .enumerate()
    {
        let mut seed = 0x1234_5678u32 ^ case as u32;
        let mut row_major_tiles = Vec::with_capacity((k / 16) * (n / 16) * 48);
        for _ in 0..(k / 16) * (n / 16) {
            let mut states = [0u16; 256];
            for state in &mut states {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *state = ((seed >> 29) & 7) as u16;
            }
            row_major_tiles.extend(pack_integer_states(&states, MCG).expect("pack MCG tile").0);
        }
        let column_major =
            reorder_tensor_to_colmajor(&row_major_tiles, k, n).expect("reorder tiles");
        let packed = upload(&device, bytemuck_u16_bytes(&column_major));

        let x = (0..k)
            .map(|index| f16::from_f32(((index * 11 % 37) as f32 - 18.0) / 19.0))
            .collect::<Vec<_>>();
        let x_bits = x.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let x_buffer = upload(&device, bytemuck_u16_bytes(&x_bits));
        let shape = [k as u32, n as u32];
        let shape_bytes = unsafe {
            std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
        };
        const CANARY: u32 = 0x7fc0_1234;
        const CANARY_WORDS: usize = 32;
        let raw = device.new_buffer(
            ((n * 2 + CANARY_WORDS) * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        unsafe {
            let ptr = raw.contents() as *mut f32;
            for index in 0..n * 2 + CANARY_WORDS {
                ptr.add(index).write(f32::NAN);
            }
            for index in n * 2..n * 2 + CANARY_WORDS {
                ptr.add(index).write(f32::from_bits(CANARY));
            }
        }

        let queue = device.new_command_queue();
        let kernels = LinearKernels::new().expect("compile production linear kernels");
        // Current production dispatches the two-column kernel whenever N is
        // divisible by 32. Keep the one-column kernel only for toy N=16 cases
        // that cannot enter the production SK2 dispatcher.
        let (pipeline_name, groups, uses_dual_accumulator_banks) = if n % 32 == 0 {
            (
                "linear_gemv_ishizuki_k3_colmajor_2col_sk2",
                (n / 32 * 2) as u64,
                true,
            )
        } else {
            (
                "linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved",
                (n / 16 * 2) as u64,
                false,
            )
        };
        let pipeline = kernels
            .ishizuki_gemv_pipeline_by_name(pipeline_name)
            .expect("active production SK2 pipeline");
        let mut encoder = MetalEncoder::new(&queue).expect("Metal encoder");
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&packed, 0),
                    TensorRef::new(&x_buffer, 0),
                    TensorRef::new(&raw, 0),
                ],
                shape_bytes,
                groups * 256,
                256,
            )
            .expect("dispatch active production SK2 kernel");
        encoder
            .commit_and_wait()
            .expect("wait for active production SK2");
        let gpu = raw_float_bits(&raw, n * 2);
        let all_output = raw_float_bits(&raw, n * 2 + CANARY_WORDS);
        assert!(
            all_output[n * 2..].iter().all(|&word| word == CANARY),
            "active production SK2 kernel overwrote output canary for shape ({k}, {n})"
        );
        let cpu = cpu_tile_partials_production_order(
            &row_major_tiles,
            &x,
            k,
            n,
            uses_dual_accumulator_banks,
            0,
            n / 16,
            false,
        );
        let simd_cpu = cpu_tile_partials_production_order(
            &row_major_tiles,
            &x,
            k,
            n,
            uses_dual_accumulator_banks,
            0,
            n / 16,
            true,
        );
        assert_eq!(
            cpu.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            simd_cpu
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "scalar/SIMD CPU GEMV mismatch for shape ({k}, {n})"
        );
        for (index, (expected, actual)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(
                f32::from_bits(*actual).is_finite(),
                "raw output {index} retained NaN poison"
            );
            assert_eq!(
                expected.to_bits(),
                *actual,
                "raw SK2 partial mismatch for shape ({k}, {n}) at split {}, output {}",
                index / n,
                index % n,
            );
        }
        for output in 0..n {
            let cpu_final = f16::from_f32(cpu[output] + cpu[n + output]);
            let gpu_final =
                f16::from_f32(f32::from_bits(gpu[output]) + f32::from_bits(gpu[n + output]));
            assert_eq!(
                cpu_final.to_bits(),
                gpu_final.to_bits(),
                "finalized FP16 mismatch at output {output} for shape ({k}, {n})"
            );
        }
        if n >= 128 && n % 128 == 0 {
            assert_production_finalize_sk2(&device, &raw, n);
        }
    }
}

#[test]
fn cpu_tile_candidate_matches_production_fused_gate_up_sk2() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping fused Gate/Up CPU/GPU GEMV oracle");
        return;
    };
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("compile production linear kernels");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col_sk2")
        .expect("production fused Gate/Up SK2 pipeline");

    for (case, (k, n)) in [(512, 32), (5376, 21504)].into_iter().enumerate() {
        let make_tiles = |mut seed: u32| {
            let mut tiles = Vec::with_capacity((k / 16) * (n / 16) * 48);
            for _ in 0..(k / 16) * (n / 16) {
                let mut states = [0u16; 256];
                for state in &mut states {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    *state = ((seed >> 29) & 7) as u16;
                }
                tiles.extend(pack_integer_states(&states, MCG).expect("pack MCG tile").0);
            }
            tiles
        };
        let gate = make_tiles(0x9137_0041 ^ case as u32);
        let up = make_tiles(0x73a1_007f ^ case as u32);
        let gate_col = reorder_tensor_to_colmajor(&gate, k, n).expect("reorder Gate tiles");
        let up_col = reorder_tensor_to_colmajor(&up, k, n).expect("reorder Up tiles");
        let gate_buffer = upload(&device, bytemuck_u16_bytes(&gate_col));
        let up_buffer = upload(&device, bytemuck_u16_bytes(&up_col));
        let x = (0..k)
            .map(|index| f16::from_f32(((index * 13 % 53) as f32 - 26.0) / 23.0))
            .collect::<Vec<_>>();
        let x_words = x.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
        let x_buffer = upload(&device, bytemuck_u16_bytes(&x_words));
        const CANARY: u32 = 0x7fc0_1234;
        const CANARY_WORDS: usize = 32;
        let new_raw = || {
            let buffer = device.new_buffer(
                ((n * 2 + CANARY_WORDS) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            unsafe {
                let ptr = buffer.contents() as *mut f32;
                for index in 0..n * 2 {
                    ptr.add(index).write(f32::NAN);
                }
                for index in n * 2..n * 2 + CANARY_WORDS {
                    ptr.add(index).write(f32::from_bits(CANARY));
                }
            }
            buffer
        };
        let raw_gate = new_raw();
        let raw_up = new_raw();
        let shape = [k as u32, n as u32, n as u32, 0u32];
        let shape_bytes = unsafe {
            std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
        };
        let groups = (n / 32 * 4) as u64;
        let mut encoder = MetalEncoder::new(&queue).expect("Metal encoder");
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&gate_buffer, 0),
                    TensorRef::new(&up_buffer, 0),
                    TensorRef::new(&x_buffer, 0),
                    TensorRef::new(&raw_gate, 0),
                    TensorRef::new(&raw_up, 0),
                ],
                shape_bytes,
                groups * 256,
                256,
            )
            .expect("dispatch production fused Gate/Up SK2 kernel");
        encoder
            .commit_and_wait()
            .expect("wait for fused Gate/Up SK2");

        let mut cpu_gate_final = None;
        let mut cpu_up_final = None;
        for (name, packed, raw) in [("Gate", &gate, &raw_gate), ("Up", &up, &raw_up)] {
            let gpu = raw_float_bits(raw, n * 2);
            let guarded = raw_float_bits(raw, n * 2 + CANARY_WORDS);
            assert!(
                guarded[n * 2..].iter().all(|&word| word == CANARY),
                "fused {name} SK2 output canary overwritten for shape ({k}, {n})"
            );
            let cpu = cpu_tile_partials_production_order(packed, &x, k, n, true, 0, n / 16, false);
            let simd_cpu =
                cpu_tile_partials_production_order(packed, &x, k, n, true, 0, n / 16, true);
            assert_eq!(
                cpu.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                simd_cpu
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "scalar/SIMD fused {name} GEMV mismatch for ({k}, {n})"
            );
            if name == "Gate" {
                cpu_gate_final = Some(cpu.clone());
            } else {
                cpu_up_final = Some(cpu.clone());
            }
            for (index, (expected, actual)) in cpu.iter().zip(&gpu).enumerate() {
                assert!(
                    f32::from_bits(*actual).is_finite(),
                    "fused {name} raw output {index} retained NaN poison"
                );
                assert_eq!(
                    expected.to_bits(),
                    *actual,
                    "fused {name} raw SK2 mismatch at split {}, output {} for ({k}, {n})",
                    index / n,
                    index % n,
                );
            }
            for output in 0..n {
                let cpu_final = f16::from_f32(cpu[output] + cpu[n + output]);
                let gpu_final =
                    f16::from_f32(f32::from_bits(gpu[output]) + f32::from_bits(gpu[n + output]));
                assert_eq!(
                    cpu_final.to_bits(),
                    gpu_final.to_bits(),
                    "fused {name} finalized FP16 mismatch at output {output}"
                );
            }
            if n % 128 == 0 {
                assert_production_finalize_sk2(&device, raw, n);
            }
        }
        if n >= 128 && n % 128 == 0 {
            assert_production_finalize_gated_gelu_sk2(
                &device,
                &raw_gate,
                &raw_up,
                cpu_gate_final.as_ref().expect("CPU Gate partials"),
                cpu_up_final.as_ref().expect("CPU Up partials"),
                n,
            );
        }
    }
}

#[test]
fn cpu_tile_candidate_is_disqualified_by_production_fused_qkv_sk2() {
    // This is a negative eligibility test, not an exactness success claim. The
    // scalar transcription must continue to demonstrate raw and finalized
    // mismatches so QKV cannot accidentally be admitted to the hybrid plan.
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping fused QKV CPU/GPU GEMV oracle");
        return;
    };
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("compile production linear kernels");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8")
        .expect("active production fused QKV SK2 pipeline");
    let k = 5376;
    let dimensions = [8192usize, 4096, 4096];
    let mut packed_cpu = Vec::new();
    let mut packed_gpu = Vec::new();
    for (matrix, &n) in dimensions.iter().enumerate() {
        let mut seed = 0x5a17_9001u32 ^ (matrix as u32).wrapping_mul(0x9e37_79b9);
        let mut tiles = Vec::with_capacity((k / 16) * (n / 16) * 48);
        for _ in 0..(k / 16) * (n / 16) {
            let mut states = [0u16; 256];
            for state in &mut states {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *state = ((seed >> 29) & 7) as u16;
            }
            tiles.extend(
                pack_integer_states(&states, MCG)
                    .expect("pack QKV MCG tile")
                    .0,
            );
        }
        let column_major = reorder_tensor_to_colmajor(&tiles, k, n).expect("reorder QKV tiles");
        packed_gpu.push(upload(&device, bytemuck_u16_bytes(&column_major)));
        packed_cpu.push(tiles);
    }
    let x = (0..k)
        .map(|index| f16::from_f32(((index * 17 % 2001) as f32 - 1000.0) / 1000.0))
        .collect::<Vec<_>>();
    let x_words = x.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let x_buffer = upload(&device, bytemuck_u16_bytes(&x_words));
    const CANARY: u32 = 0x7fc0_1234;
    const CANARY_WORDS: usize = 32;
    let raw_buffers = dimensions
        .iter()
        .map(|&n| {
            let buffer = device.new_buffer(
                ((n * 2 + CANARY_WORDS) * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            unsafe {
                let ptr = buffer.contents() as *mut f32;
                for index in 0..n * 2 {
                    ptr.add(index).write(f32::NAN);
                }
                for index in n * 2..n * 2 + CANARY_WORDS {
                    ptr.add(index).write(f32::from_bits(CANARY));
                }
            }
            buffer
        })
        .collect::<Vec<_>>();
    let shape = [
        k as u32,
        dimensions[0] as u32,
        dimensions[1] as u32,
        dimensions[2] as u32,
        0,
    ];
    let shape_bytes = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (dimensions.iter().sum::<usize>() / 16 * 2) as u64;
    let mut encoder = MetalEncoder::new(&queue).expect("Metal encoder");
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(&packed_gpu[0], 0),
                TensorRef::new(&packed_gpu[1], 0),
                TensorRef::new(&packed_gpu[2], 0),
                TensorRef::new(&x_buffer, 0),
                TensorRef::new(&raw_buffers[0], 0),
                TensorRef::new(&raw_buffers[1], 0),
                TensorRef::new(&raw_buffers[2], 0),
            ],
            shape_bytes,
            groups * 256,
            256,
        )
        .expect("dispatch active fused QKV SK2 kernel");
    encoder.commit_and_wait().expect("wait for fused QKV SK2");

    for matrix in 0..3 {
        let n = dimensions[matrix];
        let gpu = raw_float_bits(&raw_buffers[matrix], n * 2);
        let guarded = raw_float_bits(&raw_buffers[matrix], n * 2 + CANARY_WORDS);
        assert!(
            guarded[n * 2..].iter().all(|&word| word == CANARY),
            "fused QKV matrix {matrix} overwrote output canary"
        );
        let cpu = cpu_tile_partials_fused3_sk2(&packed_cpu[matrix], &x, k, n);
        let mut mismatches = Vec::new();
        for (index, (expected, actual)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(
                f32::from_bits(*actual).is_finite(),
                "QKV matrix {matrix} raw output {index} retained NaN poison"
            );
            if expected.to_bits() != *actual {
                mismatches.push((index, expected.to_bits(), *actual));
            }
        }
        let mut finalized_mismatches = Vec::new();
        for output in 0..n {
            let cpu_final = f16::from_f32(cpu[output] + cpu[n + output]);
            let gpu_final =
                f16::from_f32(f32::from_bits(gpu[output]) + f32::from_bits(gpu[n + output]));
            if cpu_final.to_bits() != gpu_final.to_bits() {
                finalized_mismatches.push((output, cpu_final.to_bits(), gpu_final.to_bits()));
            }
        }
        assert!(
            !mismatches.is_empty(),
            "expected the current scalar QKV candidate to remain disqualified by raw-bit mismatch"
        );
        assert!(
            !finalized_mismatches.is_empty(),
            "expected the current scalar QKV candidate to remain disqualified by finalized-half mismatch"
        );
        eprintln!(
            "QKV matrix {matrix}: CPU candidate disqualified on {} raw partial mismatches and {} finalized-half mismatches; first raw at split {}, output {} (CPU 0x{:08x}, Metal 0x{:08x}); first final at output {} (CPU 0x{:04x}, Metal 0x{:04x})",
            mismatches.len(),
            finalized_mismatches.len(),
            mismatches[0].0 / n,
            mismatches[0].0 % n,
            mismatches[0].1,
            mismatches[0].2,
            finalized_mismatches[0].0,
            finalized_mismatches[0].1,
            finalized_mismatches[0].2,
        );
    }
}

fn bytemuck_u16_bytes(values: &[u16]) -> &[u8] {
    // SAFETY: u16 is padding-free; the slice borrows the source only while the
    // shared-buffer copy is created.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 2) }
}

fn bytemuck_f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: f32 is padding-free; the slice borrows the source only while the
    // shared-buffer copy is created.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}

fn synthetic_mcg_matrix(k: usize, n: usize, mut seed: u32) -> Vec<u16> {
    let mut tiles = Vec::with_capacity((k / 16) * (n / 16) * 48);
    for _ in 0..(k / 16) * (n / 16) {
        let mut states = [0u16; 256];
        for state in &mut states {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *state = ((seed >> 29) & 7) as u16;
        }
        tiles.extend(
            pack_integer_states(&states, MCG)
                .expect("pack benchmark MCG tile")
                .0,
        );
    }
    tiles
}

fn time_cpu_output_share(
    gate: &[u16],
    up: Option<&[u16]>,
    x: &[f16],
    k: usize,
    n: usize,
    workers: usize,
    use_simd_decode: bool,
    tile_share_numerator: usize,
    tile_share_denominator: usize,
) -> Duration {
    let tiles_n = n / 16;
    let share_tiles = (tiles_n * tile_share_numerator)
        .div_ceil(tile_share_denominator)
        .max(1)
        .min(tiles_n);
    let started = Instant::now();
    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for worker in 0..workers {
            let first_tile = share_tiles * worker / workers;
            let end_tile = share_tiles * (worker + 1) / workers;
            joins.push(scope.spawn(move || {
                let gate_output = cpu_tile_partials_production_order(
                    gate,
                    x,
                    k,
                    n,
                    true,
                    first_tile,
                    end_tile,
                    use_simd_decode,
                );
                black_box(gate_output);
                if let Some(up) = up {
                    let up_output = cpu_tile_partials_production_order(
                        up,
                        x,
                        k,
                        n,
                        true,
                        first_tile,
                        end_tile,
                        use_simd_decode,
                    );
                    black_box(up_output);
                }
            }));
        }
        for join in joins {
            join.join().expect("CPU throughput worker");
        }
    });
    started.elapsed()
}

#[test]
#[ignore = "T4 CPU throughput; run explicitly in release mode"]
fn t4_measure_scalar_and_simd_cpu_throughput() {
    const WORKERS: [usize; 6] = [1, 2, 4, 6, 8, 9];
    const SAMPLES: usize = 5;
    let cases = [
        ("o_proj_sliding", 8192usize, 5376usize, false),
        ("o_proj_full", 16384, 5376, false),
        ("down_proj", 21504, 5376, false),
        ("gate_up", 5376, 21504, true),
    ];
    for (family, k, n, paired) in cases {
        let mut rotations = Vec::new();
        for rotation in 0..4 {
            let gate = synthetic_mcg_matrix(
                k,
                n,
                0xC0DE_0001u32 ^ (rotation as u32).wrapping_mul(0x9e37_79b9),
            );
            let up = paired.then(|| {
                synthetic_mcg_matrix(
                    k,
                    n,
                    0xC0DE_1001u32 ^ (rotation as u32).wrapping_mul(0x85eb_ca6b),
                )
            });
            rotations.push((gate, up));
        }
        let x = (0..k)
            .map(|index| f16::from_f32(((index * 17 % 2001) as f32 - 1000.0) / 1000.0))
            .collect::<Vec<_>>();
        eprintln!(
            "T4 fixture family={family} K={k} N={n} packed_bytes_per_rotation={} working_set_bytes={} (4 rotating weight sets)",
            ((k * n * 3) / 8) * if paired { 2 } else { 1 },
            rotations
                .iter()
                .map(|(gate, up)| gate.len() * 2 + up.as_ref().map_or(0, |v| v.len() * 2))
                .sum::<usize>()
        );
        for use_simd_decode in [false, true] {
            for workers in WORKERS {
                let mut samples = Vec::with_capacity(SAMPLES);
                for sample in 0..SAMPLES {
                    let (gate, up) = &rotations[sample % rotations.len()];
                    let elapsed = time_cpu_output_share(
                        gate,
                        up.as_deref(),
                        &x,
                        k,
                        n,
                        workers,
                        use_simd_decode,
                        1,
                        1,
                    );
                    samples.push(elapsed);
                }
                samples.sort_unstable();
                let median = samples[SAMPLES / 2];
                let p95 = samples[SAMPLES - 1];
                let weight_bytes = ((k * n * 3) / 8) * if paired { 2 } else { 1 };
                let codes = k * n * if paired { 2 } else { 1 };
                eprintln!(
                    "T4 family={family} decoder={} workers={workers} p50_ms={:.3} max5_ms={:.3} bytes_per_s={:.0} codes_per_s={:.0} rows_per_s={:.0}",
                    if use_simd_decode { "simd" } else { "scalar" },
                    median.as_secs_f64() * 1e3,
                    p95.as_secs_f64() * 1e3,
                    weight_bytes as f64 / median.as_secs_f64(),
                    codes as f64 / median.as_secs_f64(),
                    (n * if paired { 2 } else { 1 }) as f64 / median.as_secs_f64(),
                );
            }
        }
    }
}

#[test]
#[ignore = "T4 aligned CPU-share feasibility; run explicitly in release mode"]
fn t4_measure_simd_cpu_one32_row_share() {
    const WORKERS: [usize; 3] = [1, 4, 9];
    const SAMPLES: usize = 5;
    let cases = [
        ("o_proj_sliding", 8192usize, 5376usize, false),
        ("o_proj_full", 16384, 5376, false),
        ("down_proj", 21504, 5376, false),
        ("gate_up", 5376, 21504, true),
    ];
    for (family, k, n, paired) in cases {
        let gate = synthetic_mcg_matrix(k, n, 0x51A2_0001);
        let up = paired.then(|| synthetic_mcg_matrix(k, n, 0x51A2_1001));
        let x = (0..k)
            .map(|index| f16::from_f32(((index * 17 % 2001) as f32 - 1000.0) / 1000.0))
            .collect::<Vec<_>>();
        let share_tiles = (n / 16).div_ceil(32).max(1);
        let share_rows = share_tiles * 16;
        let share_weight_bytes = k * share_rows * 3 / 8 * if paired { 2 } else { 1 };
        eprintln!(
            "T4 1/32 CPU share family={family} K={k} N={n} tiles={share_tiles}/{} rows={share_rows}/{} weight_bytes={share_weight_bytes}",
            n / 16,
            n
        );
        for workers in WORKERS {
            let mut samples = Vec::with_capacity(SAMPLES);
            for _ in 0..SAMPLES {
                samples.push(time_cpu_output_share(
                    &gate,
                    up.as_deref(),
                    &x,
                    k,
                    n,
                    workers,
                    true,
                    1,
                    32,
                ));
            }
            samples.sort_unstable();
            let median = samples[SAMPLES / 2];
            let max = samples[SAMPLES - 1];
            eprintln!(
                "T4 1/32 CPU share family={family} decoder=simd workers={workers} p50_ms={:.3} max5_ms={:.3} share_bytes_per_s={:.0} decoded_codes_per_s={:.0} rows_per_s={:.0}",
                median.as_secs_f64() * 1e3,
                max.as_secs_f64() * 1e3,
                share_weight_bytes as f64 / median.as_secs_f64(),
                (k * share_rows * if paired { 2 } else { 1 }) as f64 / median.as_secs_f64(),
                (share_rows * if paired { 2 } else { 1 }) as f64 / median.as_secs_f64(),
            );
        }
    }
}
