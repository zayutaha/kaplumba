use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;
const NA: usize = 256;
const NB: usize = 64;
const NC: usize = 64;

fn replace_once(source: &mut String, from: &str, to: &str) {
    assert_eq!(
        source.matches(from).count(),
        1,
        "source anchor must occur exactly once: {from}"
    );
    *source = source.replacen(from, to, 1);
}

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

fn output_half_bits(buffer: &Buffer, elements: usize) -> Vec<u16> {
    let ptr = buffer.as_ref().contents() as *const u16;
    (0..elements)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect()
}

fn dispatch_fused3_route(
    kernels: &LinearKernels,
    queue: &metal::CommandQueue,
    split_k: bool,
    qkv_sg4: bool,
    packed: [&Buffer; 3],
    signs: [&Buffer; 3],
    outputs: [&Buffer; 3],
    input: &Buffer,
    raw: [&Buffer; 3],
    in_features: usize,
    widths: [usize; 3],
    stride_x: u32,
) {
    let previous_no_split = std::env::var_os("KAPLUMBA_NO_QKV_SK2");
    let previous_force_split = std::env::var_os("KAPLUMBA_USE_SK");
    let previous_qkv_sg4 = std::env::var_os("KAPLUMBA_QKV_SG4_SK2");
    unsafe {
        std::env::remove_var("KAPLUMBA_USE_SK");
        if split_k {
            std::env::remove_var("KAPLUMBA_NO_QKV_SK2");
        } else {
            std::env::set_var("KAPLUMBA_NO_QKV_SK2", "1");
        }
        if qkv_sg4 {
            std::env::set_var("KAPLUMBA_QKV_SG4_SK2", "1");
        } else {
            std::env::remove_var("KAPLUMBA_QKV_SG4_SK2");
        }
    }
    let mut encoder = MetalEncoder::new(queue).expect("QKV route encoder");
    let result = kernels.encode_gemv_fused3(
        &mut encoder,
        packed[0],
        0,
        widths[0],
        signs[0],
        outputs[0],
        packed[1],
        0,
        widths[1],
        signs[1],
        outputs[1],
        packed[2],
        0,
        widths[2],
        signs[2],
        outputs[2],
        input,
        input,
        input,
        raw[0],
        raw[1],
        raw[2],
        in_features,
        true,
        stride_x,
    );
    unsafe {
        match previous_no_split {
            Some(value) => std::env::set_var("KAPLUMBA_NO_QKV_SK2", value),
            None => std::env::remove_var("KAPLUMBA_NO_QKV_SK2"),
        }
        match previous_force_split {
            Some(value) => std::env::set_var("KAPLUMBA_USE_SK", value),
            None => std::env::remove_var("KAPLUMBA_USE_SK"),
        }
        match previous_qkv_sg4 {
            Some(value) => std::env::set_var("KAPLUMBA_QKV_SG4_SK2", value),
            None => std::env::remove_var("KAPLUMBA_QKV_SG4_SK2"),
        }
    }
    result.expect("encode QKV route");
    encoder.commit_and_wait().expect("wait for QKV route");
}

fn baseline_fused3_sk2_pipeline(device: &Device) -> ComputePipelineState {
    let baseline_body = r#"kernel void linear_gemv_ishizuki_k3_fused3_sk2_baseline(
    const device ushort *packed_a [[buffer(0)]],
    const device ushort *packed_b [[buffer(1)]],
    const device ushort *packed_c [[buffer(2)]],
    const device half *x [[buffer(3)]],
    device float *y_a [[buffer(4)]],
    device float *y_b [[buffer(5)]],
    device float *y_c [[buffer(6)]],
    constant const uint *shape [[buffer(7)]],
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
    const uint N_a = shape[1];
    const uint N_b = shape[2];
    const uint N_c = shape[3];
    const uint tiles_a = N_a / 16u;
    const uint tiles_b = N_b / 16u;
    const uint tiles_c = N_c / 16u;
    const uint total_tiles = tiles_a + tiles_b + tiles_c;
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

    const uint tg_tile = tgid % total_tiles;
    const uint sk = tgid / total_tiles;
    if (sk >= SK) return;

    const device ushort *packed;
    device float *y;
    uint tn;
    uint N_curr;

    if (tg_tile < tiles_a) {
        packed = packed_a;
        y = y_a;
        tn = tg_tile;
        N_curr = N_a;
    } else if (tg_tile < tiles_a + tiles_b) {
        packed = packed_b;
        y = y_b;
        tn = tg_tile - tiles_a;
        N_curr = N_b;
    } else {
        packed = packed_c;
        y = y_c;
        tn = tg_tile - (tiles_a + tiles_b);
        N_curr = N_c;
        if (tn >= tiles_c) return;
    }

    const uint stride_x = shape[4];
    const device half *x_cur = (stride_x == 0u) ? x : (
        (tg_tile < tiles_a) ? x : (
            (tg_tile < tiles_a + tiles_b) ? (x + stride_x) : (x + 2u * stride_x)
        )
    );

    const uint k_per_split = ((tiles_k / SK) / 32u) * 32u;
    const uint k_start = sk * k_per_split;
    const uint k_end = (sk == SK - 1u) ? tiles_k : (k_start + k_per_split);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const device uint *column = (const device uint *)packed + tn * (tiles_k * WORDS);
    const uint stride = WORDS;

    const uint step = SG * 4u;
    const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;

    uint tk = k_start + sg * 4u;
    for (; tk < k_unroll_end; tk += step) {
        const device uint *t0 = column + (tk + 0u) * stride;
        const device uint *t1 = column + (tk + 1u) * stride;
        const device uint *t2 = column + (tk + 2u) * stride;
        const device uint *t3 = column + (tk + 3u) * stride;

        const device half2 *xr0 = (const device half2 *)(x_cur + (tk + 0u) * 16u + r0);
        const half2 xr0_01 = xr0[0];
        const half2 xr0_89 = xr0[4];
        const float p00 = float(xr0_01.x), p01 = float(xr0_01.y), p02 = float(xr0_89.x), p03 = float(xr0_89.y);

        const device half2 *xr1 = (const device half2 *)(x_cur + (tk + 1u) * 16u + r0);
        const half2 xr1_01 = xr1[0];
        const half2 xr1_89 = xr1[4];
        const float p10 = float(xr1_01.x), p11 = float(xr1_01.y), p12 = float(xr1_89.x), p13 = float(xr1_89.y);

        const device half2 *xr2 = (const device half2 *)(x_cur + (tk + 2u) * 16u + r0);
        const half2 xr2_01 = xr2[0];
        const half2 xr2_89 = xr2[4];
        const float p20 = float(xr2_01.x), p21 = float(xr2_01.y), p22 = float(xr2_89.x), p23 = float(xr2_89.y);

        const device half2 *xr3 = (const device half2 *)(x_cur + (tk + 3u) * 16u + r0);
        const half2 xr3_01 = xr3[0];
        const half2 xr3_89 = xr3[4];
        const float p30 = float(xr3_01.x), p31 = float(xr3_01.y), p32 = float(xr3_89.x), p33 = float(xr3_89.y);

        const mcg_v8 v0 = extract_v_mcg_32(t0[j0], t0[j1], sh0, rsh0);
        acc0 += p00 * v0.lo.x + p01 * v0.lo.y + p02 * v0.lo.z + p03 * v0.lo.w;
        acc1 += p00 * v0.hi.x + p01 * v0.hi.y + p02 * v0.hi.z + p03 * v0.hi.w;

        const mcg_v8 v1 = extract_v_mcg_32(t1[j0], t1[j1], sh0, rsh0);
        acc0 += p10 * v1.lo.x + p11 * v1.lo.y + p12 * v1.lo.z + p13 * v1.lo.w;
        acc1 += p10 * v1.hi.x + p11 * v1.hi.y + p12 * v1.hi.z + p13 * v1.hi.w;

        const mcg_v8 v2 = extract_v_mcg_32(t2[j0], t2[j1], sh0, rsh0);
        acc0 += p20 * v2.lo.x + p21 * v2.lo.y + p22 * v2.lo.z + p23 * v2.lo.w;
        acc1 += p20 * v2.hi.x + p21 * v2.hi.y + p22 * v2.hi.z + p23 * v2.hi.w;

        const mcg_v8 v3 = extract_v_mcg_32(t3[j0], t3[j1], sh0, rsh0);
        acc0 += p30 * v3.lo.x + p31 * v3.lo.y + p32 * v3.lo.z + p33 * v3.lo.w;
        acc1 += p30 * v3.hi.x + p31 * v3.hi.y + p32 * v3.hi.z + p33 * v3.hi.w;
    }

    for (tk = k_unroll_end + sg; tk < k_end; tk += SG) {
        const device uint *t0 = column + tk * stride;
        const device half2 *xr0 = (const device half2 *)(x_cur + tk * 16u + r0);
        const half2 xr0_01 = xr0[0];
        const half2 xr0_89 = xr0[4];
        const float p0 = float(xr0_01.x), p1 = float(xr0_01.y), p2 = float(xr0_89.x), p3 = float(xr0_89.y);
        const mcg_v8 v0 = extract_v_mcg_32(t0[j0], t0[j1], sh0, rsh0);
        acc0 += p0 * v0.lo.x + p1 * v0.lo.y + p2 * v0.lo.z + p3 * v0.lo.w;
        acc1 += p0 * v0.hi.x + p1 * v0.hi.y + p2 * v0.hi.z + p3 * v0.hi.w;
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
        y[(sk * N_curr) + tn * 16u + lid] = sum;
    }
}
"#;

    let combined = format!(
        "{}\n{}\n{}",
        include_str!("../../kernels/src/linear.metal"),
        include_str!("../../kernels/src/linear_repacked.metal"),
        baseline_body
    );
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile reconstructed baseline library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused3_sk2_baseline", None)
        .expect("baseline entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile baseline pipeline")
}

fn fused3_sk2_sg4_virtual8_pipeline(device: &Device, corrupt_word: bool) -> ComputePipelineState {
    if !corrupt_word {
        let kernels = LinearKernels::new().expect("compile production kernels");
        return kernels
            .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8")
            .expect("production SG4 virtual-eight QKV pipeline")
            .clone();
    }
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused3_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_stream(";
    let (prefix, tail) = source.split_once(start).expect("production fused3_sk2");
    let (body, suffix) = tail.split_once(end).expect("next repacked kernel");
    let mut candidate = format!("{start}{body}");
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused3_sk2",
        if corrupt_word {
            "linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8_bad_word"
        } else {
            "linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8"
        },
        1,
    );
    replace_once(
        &mut candidate,
        "    constexpr int SG = 8;\n    constexpr uint SK = 2u;\n    threadgroup float red[SG][16];",
        "    constexpr int SG = 4;\n    constexpr uint SK = 2u;\n    threadgroup float red[8][16];",
    );
    let loop_start = candidate
        .find("    const uint step = SG * 4u;")
        .expect("fused3 K-split loop");
    let barrier_start = loop_start
        + candidate[loop_start..]
            .find("    threadgroup_barrier(mem_flags::mem_threadgroup);")
            .expect("fused3 partial reduction barrier");
    let loop_source = candidate[loop_start..barrier_start].to_owned();
    let tile_loop_start = loop_source
        .find("    uint tk = k_start + sg * 4u;")
        .expect("fused3 tile loop start");
    let shuffle_start = loop_source
        .find("    acc0 += simd_shuffle_xor(acc0, 1u);")
        .expect("fused3 simdgroup reduction");
    let store_start = loop_source
        .find("    if (lane % 4u == 0u) {")
        .expect("fused3 partial store");
    let mut tile_loops = loop_source[tile_loop_start..shuffle_start].to_owned();
    tile_loops = tile_loops
        .replace(
            "uint tk = k_start + sg * 4u;",
            "uint tk = k_start + vsg * 4u;",
        )
        .replace(
            "for (tk = k_unroll_end + sg; tk < k_end; tk += SG)",
            "for (tk = k_unroll_end + vsg; tk < k_end; tk += 8u)",
        );
    tile_loops = tile_loops.replace("acc0", "part0").replace("acc1", "part1");
    let shuffles = loop_source[shuffle_start..store_start]
        .replace("acc0", "part0")
        .replace("acc1", "part1");
    let store_end = loop_source.len();
    let stores = loop_source[store_start..store_end]
        .replace("red[sg]", "red[vsg]")
        .replace("acc0", "part0")
        .replace("acc1", "part1");
    let partitioned = format!(
        "    const uint step = 32u;\n\
             const uint k_unroll_end = k_start + ((k_end - k_start) / step) * step;\n\
             for (uint vsg = sg; vsg < 8u; vsg += 4u) {{\n\
                 float part0 = 0.0f;\n\
                 float part1 = 0.0f;\n\
                 {tile_loops}{shuffles}{stores}\n\
             }}\n",
    );
    candidate.replace_range(loop_start..barrier_start, &partitioned);
    replace_once(
        &mut candidate,
        "for (int g = 0; g < SG; ++g)",
        "for (int g = 0; g < 8; ++g)",
    );
    if corrupt_word {
        replace_once(
            &mut candidate,
            "const uint2 w0 = load_indexed_quad_words(t0, word, target_lane, last_lane);",
            "const uint2 w0 = load_indexed_quad_words(t0, word ^ 1u, target_lane, last_lane);",
        );
    }
    let combined = format!(
        "{}\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        candidate,
        end,
        suffix
    );
    let name = if corrupt_word {
        "linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8_bad_word"
    } else {
        "linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8"
    };
    let library = device
        .new_library_with_source(&combined, &CompileOptions::new())
        .expect("compile four-simdgroup virtual-eight QKV candidate");
    let function = library
        .get_function(name, None)
        .expect("four-simdgroup virtual-eight QKV entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile four-simdgroup virtual-eight QKV pipeline")
}

fn dispatch_fused3_sk2(
    pipeline: &ComputePipelineState,
    queue: &metal::CommandQueue,
    packed_a: &Buffer,
    packed_b: &Buffer,
    packed_c: &Buffer,
    input: &Buffer,
    raw_output_a: &Buffer,
    raw_output_b: &Buffer,
    raw_output_c: &Buffer,
    in_features: usize,
    na: usize,
    nb: usize,
    nc: usize,
) {
    let mut encoder = MetalEncoder::new(queue).expect("encoder");
    let shape = [
        in_features as u32,
        na as u32,
        nb as u32,
        nc as u32,
        0u32, // stride_x = 0
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let total_tiles = (na / 16) + (nb / 16) + (nc / 16);
    let groups = (total_tiles as u64) * 2;
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed_a, 0),
                TensorRef::new(packed_b, 0),
                TensorRef::new(packed_c, 0),
                TensorRef::new(input, 0),
                TensorRef::new(raw_output_a, 0),
                TensorRef::new(raw_output_b, 0),
                TensorRef::new(raw_output_c, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("dispatch");
    encoder.commit_and_wait().expect("wait");
}

#[test]
fn fused3_sk2_indexed_quad_words_match_baseline_split_partials() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let baseline = baseline_fused3_sk2_pipeline(&device);
    let kernels = LinearKernels::new().expect("compile candidate kernels");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2")
        .expect("candidate fused3_sk2 pipeline");
    let queue = device.new_command_queue().to_owned();

    // Test cases:
    // 1024: exact 4-unroll trips (k_per_split = 32), 0 trailing tiles.
    // 1056: unroll trips + 2 trailing tiles on sk=1.
    // 5376: production qkv_proj K dimension (5 unroll trips + 16 trailing tiles on sk=1).
    for (case, in_features) in [1024usize, 1056, 5376].into_iter().enumerate() {
        let packed_data_a = packed_projection(in_features, NA, 0x1111 + case as u32);
        let packed_data_b = packed_projection(in_features, NB, 0x2222 + case as u32);
        let packed_data_c = packed_projection(in_features, NC, 0x3333 + case as u32);

        let packed_a = upload_u16(&device, &packed_data_a);
        let packed_b = upload_u16(&device, &packed_data_b);
        let packed_c = upload_u16(&device, &packed_data_c);

        let input_data: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 17 + 11) as f32 * 0.013).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);

        // Buffers hold 2 splits of N f32 values:
        let raw_base_a =
            device.new_buffer((NA * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_a =
            device.new_buffer((NA * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_base_b =
            device.new_buffer((NB * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_b =
            device.new_buffer((NB * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_base_c =
            device.new_buffer((NC * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);
        let raw_cand_c =
            device.new_buffer((NC * 4 * 2) as u64, MTLResourceOptions::StorageModeShared);

        dispatch_fused3_sk2(
            &baseline,
            &queue,
            &packed_a,
            &packed_b,
            &packed_c,
            &input,
            &raw_base_a,
            &raw_base_b,
            &raw_base_c,
            in_features,
            NA,
            NB,
            NC,
        );
        dispatch_fused3_sk2(
            &candidate,
            &queue,
            &packed_a,
            &packed_b,
            &packed_c,
            &input,
            &raw_cand_a,
            &raw_cand_b,
            &raw_cand_c,
            in_features,
            NA,
            NB,
            NC,
        );

        for (name, base_buf, cand_buf, n_elems) in [
            ("A", &raw_base_a, &raw_cand_a, NA * 2),
            ("B", &raw_base_b, &raw_cand_b, NB * 2),
            ("C", &raw_base_c, &raw_cand_c, NC * 2),
        ] {
            let base_f32 = raw_output_f32(base_buf, n_elems);
            let cand_f32 = raw_output_f32(cand_buf, n_elems);
            let mut diffs = 0;
            for i in 0..n_elems {
                if base_f32[i] != cand_f32[i] {
                    if diffs < 5 {
                        eprintln!(
                            "diff at {i}: base=0x{:08x} (f32={:?}) cand=0x{:08x} (f32={:?})",
                            base_f32[i],
                            f32::from_bits(base_f32[i]),
                            cand_f32[i],
                            f32::from_bits(cand_f32[i])
                        );
                    }
                    diffs += 1;
                }
            }
            assert_eq!(
                diffs, 0,
                "K={in_features} proj={name}: {diffs}/{n_elems} split partials differed between baseline and candidate"
            );
        }
    }
}

#[test]
fn fused3_sk2_sg4_virtual8_matches_partials_and_detects_bad_word() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production kernels");
    let active = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2")
        .expect("active split-K fused3 QKV pipeline");
    let candidate = fused3_sk2_sg4_virtual8_pipeline(&device, false);
    let sabotaged = fused3_sk2_sg4_virtual8_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, [na, nb, nc])) in [
        (1_024usize, [256usize, 64usize, 64usize]),
        (1_056usize, [256usize, 64usize, 64usize]),
        (5_376usize, [8_192usize, 4_096usize, 4_096usize]),
    ]
    .into_iter()
    .enumerate()
    {
        let packed_a = upload_u16(
            &device,
            &packed_projection(in_features, na, 0x2b17 + case as u32),
        );
        let packed_b = upload_u16(
            &device,
            &packed_projection(in_features, nb, 0x4d29 + case as u32),
        );
        let packed_c = upload_u16(
            &device,
            &packed_projection(in_features, nc, 0x8a63 + case as u32),
        );
        let input = upload_u16(
            &device,
            &(0..in_features)
                .map(|i| f16::from_f32(((i * 31 % 2003) as f32 - 1001.0) / 1001.0).to_bits())
                .collect::<Vec<_>>(),
        );
        let dimensions = [na, nb, nc];
        let mut active_outputs = Vec::with_capacity(3);
        let mut candidate_outputs = Vec::with_capacity(3);
        let mut bad_outputs = Vec::with_capacity(3);
        for width in dimensions {
            let bytes = (width * 2 * std::mem::size_of::<f32>()) as u64;
            for outputs in [
                &mut active_outputs,
                &mut candidate_outputs,
                &mut bad_outputs,
            ] {
                let buffer = device.new_buffer(bytes, MTLResourceOptions::StorageModeShared);
                let ptr = buffer.as_ref().contents() as *mut f32;
                for i in 0..width * 2 {
                    unsafe { ptr.add(i).write(f32::NAN) };
                }
                outputs.push(buffer);
            }
        }
        let shape = [in_features as u32, na as u32, nb as u32, nc as u32, 0u32];
        let params = unsafe {
            std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
        };
        let groups = ((na + nb + nc) / 16 * 2) as u64;
        let dispatch = |pipeline: &ComputePipelineState, outputs: &[Buffer], threads: u64| {
            let mut encoder = MetalEncoder::new(&queue).expect("fused3 comparator encoder");
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed_a, 0),
                        TensorRef::new(&packed_b, 0),
                        TensorRef::new(&packed_c, 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&outputs[0], 0),
                        TensorRef::new(&outputs[1], 0),
                        TensorRef::new(&outputs[2], 0),
                    ],
                    params,
                    groups * threads,
                    threads,
                )
                .expect("encode fused3 comparator");
            encoder
                .commit_and_wait()
                .expect("wait for fused3 comparator");
        };
        dispatch(active, &active_outputs, 256);
        dispatch(&candidate, &candidate_outputs, 128);
        for (projection, width) in dimensions.into_iter().enumerate() {
            let expected = raw_output_f32(&active_outputs[projection], width * 2);
            let actual = raw_output_f32(&candidate_outputs[projection], width * 2);
            assert!(
                expected
                    .iter()
                    .chain(&actual)
                    .all(|bits| f32::from_bits(*bits).is_finite()),
                "active or candidate left split partials unwritten/non-finite at case {case}, projection {projection}"
            );
            let mismatch = actual
                .iter()
                .zip(&expected)
                .enumerate()
                .find(|(_, (actual, expected))| actual != expected)
                .map(|(index, (actual, expected))| (index, *actual, *expected));
            assert!(
                mismatch.is_none(),
                "SG4 virtual-eight split partial mismatch at K={in_features}, projection {projection}: {mismatch:?}"
            );
        }
        if case == 2 {
            dispatch(&sabotaged, &bad_outputs, 128);
            assert_ne!(
                raw_output_f32(&bad_outputs[0], na * 2),
                raw_output_f32(&active_outputs[0], na * 2),
                "fail-first SG4 packed-word mutation unexpectedly preserved Q partials"
            );
        }
    }
}

#[test]
#[ignore = "candidate-only four-simdgroup QKV split-K streaming benchmark"]
fn fused3_sk2_sg4_virtual8_streaming_microbenchmark() {
    const K: usize = 5_376;
    const NA: usize = 8_192;
    const NB: usize = 4_096;
    const NC: usize = 4_096;
    const ROTATIONS: usize = 4;
    const REPS: usize = 32;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let active = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused3_sk2")
        .expect("active split-K fused3 QKV pipeline");
    let candidate = fused3_sk2_sg4_virtual8_pipeline(&device, false);
    let mut state = 0x4a73_91c5u32;
    let mut make_weights = |width: usize| {
        let count = (K / 16) * (width / 16) * 48;
        let mut words = Vec::with_capacity(count);
        for _ in 0..count {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights(NA)).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights(NB)).collect();
    let packed_c: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights(NC)).collect();
    let input = upload_u16(
        &device,
        &(0..K)
            .map(|i| f16::from_f32(((i * 23 % 2003) as f32 - 1001.0) / 1001.0).to_bits())
            .collect::<Vec<_>>(),
    );
    let output_a = device.new_buffer((NA * 8) as u64, MTLResourceOptions::StorageModeShared);
    let output_b = device.new_buffer((NB * 8) as u64, MTLResourceOptions::StorageModeShared);
    let output_c = device.new_buffer((NC * 8) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, NA as u32, NB as u32, NC as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((NA + NB + NC) / 16 * 2) as u64;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, threads: u64, i: usize| {
            let rotation = i % ROTATIONS;
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed_a[rotation], 0),
                        TensorRef::new(&packed_b[rotation], 0),
                        TensorRef::new(&packed_c[rotation], 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&output_a, 0),
                        TensorRef::new(&output_b, 0),
                        TensorRef::new(&output_c, 0),
                    ],
                    params,
                    groups * threads,
                    threads,
                )
                .expect("encode QKV split-K timing dispatch");
        };
    for (pipeline, threads) in [(active, 256u64), (&candidate, 128u64)] {
        let mut warmup = MetalEncoder::new(&queue).expect("QKV timing warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, threads, i);
        }
        warmup.commit_and_wait().expect("wait for QKV warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("sg4_virtual8_a", &candidate, 128u64),
                ("active", active, 256u64),
                ("sg4_virtual8_b", &candidate, 128u64),
            ]
        } else {
            [
                ("active_a", active, 256u64),
                ("sg4_virtual8", &candidate, 128u64),
                ("active_b", active, 256u64),
            ]
        };
        for (label, pipeline, threads) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("QKV timing encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, threads, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish QKV timing command buffer");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * (NA + NB + NC) * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} threads={threads} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn fused3_split_and_nonsplit_routes_match_final_fp16_and_detect_stride_mutation() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, widths)) in [
        (256usize, [256usize, 128usize, 128usize]),
        (5_376usize, [8_192usize, 4_096usize, 4_096usize]),
    ]
    .into_iter()
    .enumerate()
    {
        let packed_data = [
            packed_projection(in_features, widths[0], 0x7311 + case as u32),
            packed_projection(in_features, widths[1], 0x8a27 + case as u32),
            packed_projection(in_features, widths[2], 0xb3d9 + case as u32),
        ];
        let packed = [
            upload_u16(&device, &packed_data[0]),
            upload_u16(&device, &packed_data[1]),
            upload_u16(&device, &packed_data[2]),
        ];
        let input_data: Vec<u16> = (0..=in_features)
            .map(|i| f16::from_f32(((i * 19 + 3) as f32 * 0.017).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_data);
        let signs = widths.map(|width| {
            let ones = vec![f16::from_f32(1.0).to_bits(); width];
            upload_u16(&device, &ones)
        });
        let outputs = widths.map(|width| {
            let buffer =
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = buffer.as_ref().contents() as *mut u16;
            for i in 0..width {
                unsafe { ptr.add(i).write(0x7e00) };
            }
            buffer
        });
        let raw = widths.map(|width| {
            device.new_buffer(
                (width * 2 * 4) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        });

        dispatch_fused3_route(
            &kernels,
            &queue,
            true,
            std::env::var_os("KAPLUMBA_QKV_SG4_SK2").is_some(),
            [&packed[0], &packed[1], &packed[2]],
            [&signs[0], &signs[1], &signs[2]],
            [&outputs[0], &outputs[1], &outputs[2]],
            &input,
            [&raw[0], &raw[1], &raw[2]],
            in_features,
            widths,
            0,
        );
        let split_bits = [
            output_half_bits(&outputs[0], widths[0]),
            output_half_bits(&outputs[1], widths[1]),
            output_half_bits(&outputs[2], widths[2]),
        ];

        let outputs_sg4 = widths.map(|width| {
            let buffer =
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = buffer.as_ref().contents() as *mut u16;
            for i in 0..width {
                unsafe { ptr.add(i).write(0x7e00) };
            }
            buffer
        });
        dispatch_fused3_route(
            &kernels,
            &queue,
            true,
            true,
            [&packed[0], &packed[1], &packed[2]],
            [&signs[0], &signs[1], &signs[2]],
            [&outputs_sg4[0], &outputs_sg4[1], &outputs_sg4[2]],
            &input,
            [&raw[0], &raw[1], &raw[2]],
            in_features,
            widths,
            0,
        );
        let sg4_bits = [
            output_half_bits(&outputs_sg4[0], widths[0]),
            output_half_bits(&outputs_sg4[1], widths[1]),
            output_half_bits(&outputs_sg4[2], widths[2]),
        ];
        for projection in 0..3 {
            assert_eq!(
                sg4_bits[projection], split_bits[projection],
                "SG4 finalized fp16 differs for QKV projection {projection} at K={in_features}"
            );
        }

        let outputs_nonsplit = widths.map(|width| {
            let buffer =
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = buffer.as_ref().contents() as *mut u16;
            for i in 0..width {
                unsafe { ptr.add(i).write(0x7e00) };
            }
            buffer
        });
        dispatch_fused3_route(
            &kernels,
            &queue,
            false,
            false,
            [&packed[0], &packed[1], &packed[2]],
            [&signs[0], &signs[1], &signs[2]],
            [
                &outputs_nonsplit[0],
                &outputs_nonsplit[1],
                &outputs_nonsplit[2],
            ],
            &input,
            [&raw[0], &raw[1], &raw[2]],
            in_features,
            widths,
            0,
        );
        let nonsplit_bits = [
            output_half_bits(&outputs_nonsplit[0], widths[0]),
            output_half_bits(&outputs_nonsplit[1], widths[1]),
            output_half_bits(&outputs_nonsplit[2], widths[2]),
        ];
        for projection in 0..3 {
            assert!(
                nonsplit_bits[projection]
                    .iter()
                    .all(|bits| f16::from_bits(*bits).is_finite()),
                "non-split route left QKV projection {projection} unwritten at case {case}"
            );
            assert_eq!(
                nonsplit_bits[projection], split_bits[projection],
                "finalized fp16 differs for QKV projection {projection} at K={in_features}"
            );
        }

        if case == 0 {
            let bad_outputs = widths.map(|width| {
                device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared)
            });
            dispatch_fused3_route(
                &kernels,
                &queue,
                false,
                false,
                [&packed[0], &packed[1], &packed[2]],
                [&signs[0], &signs[1], &signs[2]],
                [&bad_outputs[0], &bad_outputs[1], &bad_outputs[2]],
                &input,
                [&raw[0], &raw[1], &raw[2]],
                in_features,
                widths,
                1,
            );
            assert_ne!(
                output_half_bits(&bad_outputs[1], widths[1]),
                nonsplit_bits[1],
                "fail-first stride mutation unexpectedly preserved K projection"
            );
            assert_ne!(
                output_half_bits(&bad_outputs[2], widths[2]),
                nonsplit_bits[2],
                "fail-first stride mutation unexpectedly preserved V projection"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after finalized fp16 parity passes"]
fn fused3_split_vs_nonsplit_qkv_streaming_microbenchmark() {
    const K: usize = 5_376;
    const WIDTHS: [usize; 3] = [8_192, 4_096, 4_096];
    const ROTATIONS: usize = 4;
    const REPS: usize = 128;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let mut state = 0x629d_3a17u32;
    let mut make_weights = |width: usize| {
        let mut words = Vec::with_capacity((K / 16) * (width / 16) * 48);
        for _ in 0..(K / 16) * (width / 16) * 48 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weight_sets: Vec<[Buffer; 3]> = (0..ROTATIONS)
        .map(|_| {
            [
                make_weights(WIDTHS[0]),
                make_weights(WIDTHS[1]),
                make_weights(WIDTHS[2]),
            ]
        })
        .collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let input_signs = upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); K]);
    let signs: [Buffer; 3] =
        WIDTHS.map(|width| upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); width]));
    let outputs: [Buffer; 3] = WIDTHS
        .map(|width| device.new_buffer((width * 2) as u64, MTLResourceOptions::StorageModeShared));
    let raw: [Buffer; 3] = WIDTHS.map(|width| {
        device.new_buffer(
            (width * 2 * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    });

    let run_batch = |split_k: bool, sample: usize, label: &str| {
        let previous_no_split = std::env::var_os("KAPLUMBA_NO_QKV_SK2");
        let previous_force_split = std::env::var_os("KAPLUMBA_USE_SK");
        unsafe {
            std::env::remove_var("KAPLUMBA_USE_SK");
            if split_k {
                std::env::remove_var("KAPLUMBA_NO_QKV_SK2");
            } else {
                std::env::set_var("KAPLUMBA_NO_QKV_SK2", "1");
            }
        }
        let mut encoder = MetalEncoder::new(&queue).expect("QKV benchmark encoder");
        encoder.set_max_dispatches(u32::MAX);
        for i in 0..REPS {
            let weights = &weight_sets[(i + sample * REPS) % ROTATIONS];
            kernels
                .encode_gemv_fused3(
                    &mut encoder,
                    &weights[0],
                    0,
                    WIDTHS[0],
                    &signs[0],
                    &outputs[0],
                    &weights[1],
                    0,
                    WIDTHS[1],
                    &signs[1],
                    &outputs[1],
                    &weights[2],
                    0,
                    WIDTHS[2],
                    &signs[2],
                    &outputs[2],
                    &input,
                    &input_signs,
                    &input,
                    &raw[0],
                    &raw[1],
                    &raw[2],
                    K,
                    true,
                    0,
                )
                .expect("encode QKV benchmark route");
        }
        unsafe {
            match previous_no_split {
                Some(value) => std::env::set_var("KAPLUMBA_NO_QKV_SK2", value),
                None => std::env::remove_var("KAPLUMBA_NO_QKV_SK2"),
            }
            match previous_force_split {
                Some(value) => std::env::set_var("KAPLUMBA_USE_SK", value),
                None => std::env::remove_var("KAPLUMBA_USE_SK"),
            }
        }
        encoder
            .commit_stamped_and_wait(label)
            .expect("finish QKV benchmark batch");
        let gpu_ms: f64 = encoder
            .take_gpu_stamps()
            .iter()
            .map(|stamp| stamp.own_ms)
            .sum();
        let bytes = (K * WIDTHS.iter().sum::<usize>() * 3 * REPS) as f64 / 8.0;
        let gbps = bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
        println!(
            "sample={sample} variant={label} reps={REPS} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
        );
    };

    run_batch(true, 0, "split_k_warmup");
    run_batch(false, 0, "non_split_warmup");
    let split_first = [
        true, false, false, true, false, true, true, false, true, false,
    ];
    for (sample, split_first) in split_first.into_iter().enumerate() {
        if split_first {
            run_batch(true, sample + 1, "split_k_a");
            run_batch(false, sample + 1, "non_split");
            run_batch(true, sample + 1, "split_k_b");
        } else {
            run_batch(false, sample + 1, "non_split_a");
            run_batch(true, sample + 1, "split_k");
            run_batch(false, sample + 1, "non_split_b");
        }
    }
}
