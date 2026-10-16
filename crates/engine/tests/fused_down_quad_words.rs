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

fn raw_output_f32(buffer: &Buffer, elements: usize) -> Vec<u32> {
    let ptr = buffer.as_ref().contents() as *const f32;
    (0..elements)
        .map(|index| unsafe { ptr.add(index).read() }.to_bits())
        .collect()
}

fn baseline_colmajor_1col_sk2_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk2(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production 1col_sk2 kernel start");
    let (_body, suffix) = tail
        .split_once(end)
        .expect("production 2col_sk2 kernel end");

    let baseline_body = r#"kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_baseline(
    const device ushort *packed [[buffer(0)]],
    const device half *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant const uint *shape [[buffer(3)]],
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
    const uint N = shape[1];
    const uint tiles_n = N / 16u;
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

    const uint total_groups = tiles_n * SK;
    for (uint tg = tgid; tg < total_groups; tg += ntg) {
        const uint tn = tg % tiles_n;
        const uint sk = tg / tiles_n;

        const uint k_per_split = tiles_k / SK;
        const uint k_start = sk * k_per_split;
        const uint k_end = k_start + k_per_split;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        const device uint *col0 = (const device uint *)packed + tn * (tiles_k * WORDS);
        const uint stride = WORDS;

        const uint step = SG * 2u;
        const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;

        uint tk = k_start + sg * 2u;
        for (; tk + step < k_unroll_end; tk += 2u * step) {
            const device half *xr0 = x + (tk + 0u) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);
            const device half *xr1 = x + (tk + 1u) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t0_0 = col0 + (tk + 0u) * stride;
            const device uint *t1_0 = col0 + (tk + 1u) * stride;

            float v[8];

            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];

            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];

            extract_v_mcg_32(w1_0_0, w1_0_1, sh0, rsh0, v);
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];

            {
                const uint tkx = tk + step;
                const device half *xr0b = x + (tkx + 0u) * 16u + r0;
                const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);
                const device half *xr1b = x + (tkx + 1u) * 16u + r0;
                const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);

                const device uint *u0_0 = col0 + (tkx + 0u) * stride;
                const device uint *u1_0 = col0 + (tkx + 1u) * stride;

                const uint x0_0_0 = u0_0[j0], x0_0_1 = u0_0[j1];
                const uint x1_0_0 = u1_0[j0], x1_0_1 = u1_0[j1];

                extract_v_mcg_32(x0_0_0, x0_0_1, sh0, rsh0, v);
                acc0 += q00 * v[0] + q01 * v[1] + q02 * v[2] + q03 * v[3];
                acc1 += q00 * v[4] + q01 * v[5] + q02 * v[6] + q03 * v[7];

                extract_v_mcg_32(x1_0_0, x1_0_1, sh0, rsh0, v);
                acc0 += q10 * v[0] + q11 * v[1] + q12 * v[2] + q13 * v[3];
                acc1 += q10 * v[4] + q11 * v[5] + q12 * v[6] + q13 * v[7];
            }
        }

        for (; tk < k_unroll_end; tk += step) {
            const device half *xr0 = x + (tk + 0u) * 16u + r0;
            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);
            const device half *xr1 = x + (tk + 1u) * 16u + r0;
            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);

            const device uint *t0_0 = col0 + (tk + 0u) * stride;
            const device uint *t1_0 = col0 + (tk + 1u) * stride;

            float v[8];

            const uint w0_0_0 = t0_0[j0], w0_0_1 = t0_0[j1];
            const uint w1_0_0 = t1_0[j0], w1_0_1 = t1_0[j1];

            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];
            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];

            extract_v_mcg_32(w1_0_0, w1_0_1, sh0, rsh0, v);
            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];
            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];
        }

        for (tk = k_unroll_end + sg; tk < k_end; tk += SG) {
            const device half *xr0 = x + tk * 16u + r0;
            const float p0 = float(xr0[0]), p1 = float(xr0[1]), p2 = float(xr0[8]), p3 = float(xr0[9]);
            const device uint *t0_0 = col0 + tk * stride;
            const uint a0 = t0_0[j0], a1 = t0_0[j1];
            float v[8];
            extract_v_mcg_32(a0, a1, sh0, rsh0, v);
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
            y[(sk * N) + tn * 16u + lid] = sum;
        }
    }
}
"#;

    let combined = format!(
        "{}\n{}\n{}\n{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        baseline_body,
        end,
        suffix
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile reconstructed baseline library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_colmajor_1col_sk2_baseline", None)
        .expect("baseline entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile baseline pipeline")
}

fn dispatch_sk2(
    pipeline: &ComputePipelineState,
    queue: &metal::CommandQueue,
    packed: &Buffer,
    input: &Buffer,
    raw_output: &Buffer,
    in_features: usize,
    out_features: usize,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    let shape = [in_features as u32, out_features as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((out_features / 16) as u64) * 2;
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed, 0),
                TensorRef::new(input, 0),
                TensorRef::new(raw_output, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("dispatch");
    encoder.commit_and_wait().expect("wait");
}

#[test]
fn colmajor_1col_sk2_indexed_quad_words_match_baseline_split_partials() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let baseline = baseline_colmajor_1col_sk2_pipeline(&device);
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("candidate 1col_sk2 pipeline");
    let queue = device.new_command_queue().to_owned();

    // Test cases:
    // 1024: exact 2 trips of paired unroll loop (k_per_split = 32), 0 trailing tiles.
    // 1056: 2 trips of paired unroll loop + 1 trailing tile (k_per_split = 33).
    // 5376: production o_proj K dimension.
    // 21504: production down_proj K dimension.
    for (case, in_features) in [1024usize, 1056, 5376, 21504].into_iter().enumerate() {
        let out_features = N;
        let packed_data = packed_projection(in_features, out_features, 0x4321 + case as u32);
        let packed = upload_u16(&device, &packed_data);
        let input_data: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 13 + 7) as f32 * 0.019).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);

        // Buffer holds 2 splits of N f32 values = 2 * N * 4 bytes = 512 f32 values.
        let raw_baseline = device.new_buffer(
            (out_features * 4 * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let raw_candidate = device.new_buffer(
            (out_features * 4 * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        dispatch_sk2(
            &baseline,
            &queue,
            &packed,
            &input,
            &raw_baseline,
            in_features,
            out_features,
        );
        dispatch_sk2(
            &candidate,
            &queue,
            &packed,
            &input,
            &raw_candidate,
            in_features,
            out_features,
        );

        let baseline_f32 = raw_output_f32(&raw_baseline, out_features * 2);
        let candidate_f32 = raw_output_f32(&raw_candidate, out_features * 2);

        let mut diffs = 0;
        for i in 0..out_features * 2 {
            if baseline_f32[i] != candidate_f32[i] {
                diffs += 1;
            }
        }
        assert_eq!(
            diffs,
            0,
            "K={in_features}: {diffs}/{} split partials differed between baseline and candidate",
            out_features * 2
        );
    }
}
