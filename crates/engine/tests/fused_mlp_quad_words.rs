use half::f16;
use kaplumba_engine::exl3::{pack_integer_states, reorder_tensor_to_colmajor};
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const BITS: u8 = 3;
const N: usize = 256;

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
    let original_schedule = r#"            float v[8];
            extract_v_mcg_32(w0_0_0, w0_0_1, sh0, rsh0, v);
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
        .map(str::to_owned);
    assert_eq!(
        no_unroll.matches("#pragma unroll(").count(),
        usize::from(pragma.is_some()),
        "the direct comparison must find at most one K-loop unroll directive"
    );
    if let Some(pragma) = pragma {
        no_unroll = no_unroll.replacen(&format!("{pragma}\n"), "", 1);
    }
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

fn scalar_quad_fused2_pipeline(device: &Device, corrupt_word: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut candidate = format!("{start}{body}");
    for (name, words) in [
        ("qw0", ["raw_w0_0", "raw_w1_0", "raw_w0_1", "raw_w1_1"]),
        ("qx0", ["raw_x0_0", "raw_x1_0", "raw_x0_1", "raw_x1_1"]),
        ("qw_tail", ["raw_w0_0", "raw_w1_0", "raw_w0_1", "raw_w1_1"]),
    ] {
        let from = format!(
            "const quad_words4 {name} = make_indexed_quad_words4(\n                uint4({}, {}, {}, {}), target_lane, last_lane);",
            words[0], words[1], words[2], words[3]
        );
        let to = format!(
            "const quad_words4 {name} = quad_words4 {{\n                make_indexed_quad_words({}, target_lane, last_lane),\n                make_indexed_quad_words({}, target_lane, last_lane),\n                make_indexed_quad_words({}, target_lane, last_lane),\n                make_indexed_quad_words({}, target_lane, last_lane)\n            }};",
            words[0], words[1], words[2], words[3]
        );
        assert_eq!(candidate.matches(&from).count(), 2, "{name} source count");
        candidate = candidate.replace(&from, &to);
    }
    if corrupt_word {
        let from = "const quad_words4 qw_tail = quad_words4 {\n                make_indexed_quad_words(raw_w0_0, target_lane, last_lane)";
        let to = "const quad_words4 qw_tail = quad_words4 {\n                make_indexed_quad_words(raw_w0_0 ^ 0xffffffffu, target_lane, last_lane)";
        assert_eq!(candidate.matches(from).count(), 2);
        candidate = candidate.replacen(from, to, 1);
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_scalar_quad",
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
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile scalar-quad comparison library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_scalar_quad", None)
        .expect("scalar-quad fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile scalar-quad fused2 pipeline")
}

fn interleaved_mcg_fused2_pipeline(device: &Device, corrupt_decode: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_2col_sk2(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production SK2 kernel");
    let mut candidate = format!("{start}{body}");
    // T14k moved the decode into `accumulate_mcg_32`, so the four independent
    // Gate/Up decode blocks are now delimited by the first call of each block
    // rather than by the `extract_v_mcg_32` temporaries.
    let anchors = [
        "            accumulate_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, p0, acc0_0_a, acc0_1_a);",
        "            accumulate_mcg_32(w1_0.x, w1_0.y, sh0, rsh0, p1, acc0_0_a, acc0_1_a);",
        "            accumulate_mcg_32(x0_0.x, x0_0.y, sh0, rsh0, q0, acc0_0_b, acc0_1_b);",
        "            accumulate_mcg_32(x1_0.x, x1_0.y, sh0, rsh0, q1, acc0_0_b, acc0_1_b);",
        "            ptr_col0 += 2u * step_stride;",
    ];
    let positions: Vec<usize> = anchors
        .iter()
        .map(|anchor| candidate.find(anchor).expect("MCG block"))
        .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    let blocks: Vec<String> = positions
        .windows(2)
        .map(|pair| candidate[pair[0]..pair[1]].to_string())
        .collect();
    let reordered = [0, 2, 1, 3]
        .into_iter()
        .map(|index| blocks[index].as_str())
        .collect::<String>();
    candidate.replace_range(positions[0]..positions[4], &reordered);
    if corrupt_decode {
        let from = "accumulate_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, p0, acc0_0_a, acc0_1_a)";
        assert_eq!(candidate.matches(from).count(), 2);
        candidate = candidate.replacen(from, &from.replace("w0_0.x", "w0_0.x ^ 0xffffffffu"), 1);
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_mcg_interleaved",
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
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile interleaved MCG library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_mcg_interleaved", None)
        .expect("interleaved MCG entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile interleaved MCG pipeline")
}

fn interleaved_fused2_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "        const bool is_b = (tg >= pairs_a);\n        const uint pair_idx = is_b ? (tg - pairs_a) : tg;",
        "        const bool is_b = ((tg & 1u) != 0u);\n        const uint pair_idx = tg / 2u;",
    );
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        "linear_gemv_ishizuki_k3_fused2_2col_interleaved",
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
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&combined, &options)
        .expect("compile interleaved fused2 library");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_2col_interleaved", None)
        .expect("interleaved fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile interleaved fused2 pipeline")
}

fn fused2_weight_load_first_pipeline(device: &Device, corrupt_tile: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    let old = concat!(
        "            const device half *xr0 = x_cur + (tk + 0u) * 16u + r0;\n",
        "            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);\n",
        "            const device half *xr1 = x_cur + (tk + 1u) * 16u + r0;\n",
        "            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);\n\n",
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n\n",
        "            const device uint *t0_1 = col1 + (tk + 0u) * stride;\n",
        "            const device uint *t1_1 = col1 + (tk + 1u) * stride;\n\n",
        "            float v0[8];\n",
        "            float v1[8];\n\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n",
        "            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);\n",
        "            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);"
    );
    let new = concat!(
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n\n",
        "            const device uint *t0_1 = col1 + (tk + 0u) * stride;\n",
        "            const device uint *t1_1 = col1 + (tk + 1u) * stride;\n\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n",
        "            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);\n",
        "            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);\n\n",
        "            const device half *xr0 = x_cur + (tk + 0u) * 16u + r0;\n",
        "            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);\n",
        "            const device half *xr1 = x_cur + (tk + 1u) * 16u + r0;\n",
        "            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);\n\n",
        "            float v0[8];\n",
        "            float v1[8];"
    );
    replace_once(&mut candidate, old, new);
    if corrupt_tile {
        replace_once(
            &mut candidate,
            "const device uint *t0_0 = col0 + (tk + 0u) * stride;",
            "const device uint *t0_0 = col0 + (tk + 1u) * stride;",
        );
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        if corrupt_tile {
            "linear_gemv_ishizuki_k3_fused2_2col_weight_first_bad_tile"
        } else {
            "linear_gemv_ishizuki_k3_fused2_2col_weight_first"
        },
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
        .expect("compile fused2 weight-load-first candidate");
    let name = if corrupt_tile {
        "linear_gemv_ishizuki_k3_fused2_2col_weight_first_bad_tile"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_weight_first"
    };
    let function = library
        .get_function(name, None)
        .expect("fused2 weight-load-first entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fused2 weight-load-first pipeline")
}

fn fused2_second_activation_prefetch_pipeline(
    device: &Device,
    corrupt_second_activation: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    let delayed_loads = concat!(
        "            // Second trip of the pair (tkx + 0u, tkx + 1u)\n",
        "            {\n",
        "                const device half2 *xr0b = (const device half2 *)(x_cur + (tkx + 0u) * 16u + r0);\n",
        "                const half2 xr0b_01 = xr0b[0];\n",
        "                const half2 xr0b_89 = xr0b[4];\n",
        "                const float q00 = float(xr0b_01.x), q01 = float(xr0b_01.y), q02 = float(xr0b_89.x), q03 = float(xr0b_89.y);\n",
        "\n",
        "                const device half2 *xr1b = (const device half2 *)(x_cur + (tkx + 1u) * 16u + r0);\n",
        "                const half2 xr1b_01 = xr1b[0];\n",
        "                const half2 xr1b_89 = xr1b[4];\n",
        "                const float q10 = float(xr1b_01.x), q11 = float(xr1b_01.y), q12 = float(xr1b_89.x), q13 = float(xr1b_89.y);\n",
    );
    let early_loads = concat!(
        "            const device half2 *xr0b = (const device half2 *)(x_cur + (tkx + 0u) * 16u + r0);\n",
        "            const half2 xr0b_01 = xr0b[0];\n",
        "            const half2 xr0b_89 = xr0b[4];\n",
        "            const float q00 = float(xr0b_01.x), q01 = float(xr0b_01.y), q02 = float(xr0b_89.x), q03 = float(xr0b_89.y);\n",
        "\n",
        "            const device half2 *xr1b = (const device half2 *)(x_cur + (tkx + 1u) * 16u + r0);\n",
        "            const half2 xr1b_01 = xr1b[0];\n",
        "            const half2 xr1b_89 = xr1b[4];\n",
        "            const float q10 = float(xr1b_01.x), q11 = float(xr1b_01.y), q12 = float(xr1b_89.x), q13 = float(xr1b_89.y);\n",
        "\n",
        "            // Second-trip activation reads are issued before first-trip MCG decode.\n",
    );
    replace_once(&mut candidate, delayed_loads, "");
    replace_once(
        &mut candidate,
        "                acc1_1 += q10 * vx1_1.hi.x + q11 * vx1_1.hi.y + q12 * vx1_1.hi.z + q13 * vx1_1.hi.w;\n            }\n",
        "                acc1_1 += q10 * vx1_1.hi.x + q11 * vx1_1.hi.y + q12 * vx1_1.hi.z + q13 * vx1_1.hi.w;\n",
    );
    replace_once(
        &mut candidate,
        "            // First trip of the pair (tk + 0u, tk + 1u)\n",
        &format!("{early_loads}            // First trip of the pair (tk + 0u, tk + 1u)\n"),
    );
    if corrupt_second_activation {
        replace_once(
            &mut candidate,
            "const device half2 *xr0b = (const device half2 *)(x_cur + (tkx + 0u) * 16u + r0);",
            "const device half2 *xr0b = (const device half2 *)(x_cur + (tkx + 1u) * 16u + r0);",
        );
    }
    let kernel_name = if corrupt_second_activation {
        "linear_gemv_ishizuki_k3_fused2_2col_activation_prefetch_corrupt"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_activation_prefetch"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_fused2_2col", kernel_name, 1);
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
        .expect("compile fused2 second-activation-prefetch candidate");
    let function = library
        .get_function(kernel_name, None)
        .expect("fused2 activation-prefetch entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fused2 activation-prefetch pipeline")
}

fn colmajor_1col_sk2_second_activation_prefetch_pipeline(
    device: &Device,
    corrupt_second_activation: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk2(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production onecol SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production two-column SK2 boundary");
    let mut candidate = format!("{start}{body}");
    let delayed_loads = concat!(
        "            // Second trip of the pair — tiles tk+step, tk+step+1 (same order).\n",
        "            {\n",
        "                const device half2 *xr0b = (const device half2 *)(x + (tkx + 0u) * 16u + r0);\n",
        "                const half2 xr0b_01 = xr0b[0];\n",
        "                const half2 xr0b_89 = xr0b[4];\n",
        "                const float4 q0 = float4(float(xr0b_01.x), float(xr0b_01.y), float(xr0b_89.x), float(xr0b_89.y));\n",
        "\n",
        "                const device half2 *xr1b = (const device half2 *)(x + (tkx + 1u) * 16u + r0);\n",
        "                const half2 xr1b_01 = xr1b[0];\n",
        "                const half2 xr1b_89 = xr1b[4];\n",
        "                const float4 q1 = float4(float(xr1b_01.x), float(xr1b_01.y), float(xr1b_89.x), float(xr1b_89.y));\n",
    );
    let early_loads = concat!(
        "            const device half2 *xr0b = (const device half2 *)(x + (tkx + 0u) * 16u + r0);\n",
        "            const half2 xr0b_01 = xr0b[0];\n",
        "            const half2 xr0b_89 = xr0b[4];\n",
        "            const float4 q0 = float4(float(xr0b_01.x), float(xr0b_01.y), float(xr0b_89.x), float(xr0b_89.y));\n",
        "\n",
        "            const device half2 *xr1b = (const device half2 *)(x + (tkx + 1u) * 16u + r0);\n",
        "            const half2 xr1b_01 = xr1b[0];\n",
        "            const half2 xr1b_89 = xr1b[4];\n",
        "            const float4 q1 = float4(float(xr1b_01.x), float(xr1b_01.y), float(xr1b_89.x), float(xr1b_89.y));\n",
        "\n",
        "            // Second-pair activations are issued before first-pair MCG decode.\n",
    );
    replace_once(&mut candidate, delayed_loads, "");
    replace_once(
        &mut candidate,
        "                acc1 += dot(q1, vx1_0.hi);\n            }\n",
        "                acc1 += dot(q1, vx1_0.hi);\n",
    );
    replace_once(
        &mut candidate,
        "            const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n\n            const mcg_v8 v0_0 = extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0);\n",
        &format!(
            "            const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n\n{early_loads}            const mcg_v8 v0_0 = extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0);\n"
        ),
    );
    if corrupt_second_activation {
        replace_once(
            &mut candidate,
            "const device half2 *xr0b = (const device half2 *)(x + (tkx + 0u) * 16u + r0);",
            "const device half2 *xr0b = (const device half2 *)(x + (tkx + 1u) * 16u + r0);",
        );
    }
    let kernel_name = if corrupt_second_activation {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved_prefetch_corrupt"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved_prefetch"
    };
    candidate = candidate.replacen(
        start
            .trim_start_matches("kernel void ")
            .trim_end_matches('('),
        kernel_name,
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
        .expect("compile onecol SK2 second-activation-prefetch candidate");
    let function = library
        .get_function(kernel_name, None)
        .expect("onecol SK2 activation-prefetch entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile onecol SK2 activation-prefetch pipeline")
}

fn assert_colmajor_second_activation_prefetch_bits(
    device: &Device,
    production: &ComputePipelineState,
    candidate: &ComputePipelineState,
    k: usize,
    n: usize,
) {
    let queue = device.new_command_queue().to_owned();
    let packed = upload_u16(device, &packed_projection_xorshift(k, n, 0xd31b));
    let input_words: Vec<u16> = (0..k)
        .map(|i| f16::from_f32(((i * 23 + 17) as f32 * 0.011).sin()).to_bits())
        .collect();
    let input = upload_u16(device, &input_words);
    let expected = dispatch_colmajor_1col_sk2(production, device, &queue, &packed, &input, k, n);
    let actual = dispatch_colmajor_1col_sk2(candidate, device, &queue, &packed, &input, k, n);
    let expected_bits = raw_output(&expected, n * 2);
    let actual_bits = raw_output(&actual, n * 2);
    assert!(
        expected_bits
            .iter()
            .all(|bits| f32::from_bits(*bits).is_finite()),
        "production left NaN-prefilled split output at K={k}, N={n}"
    );
    assert!(
        actual_bits
            .iter()
            .all(|bits| f32::from_bits(*bits).is_finite()),
        "candidate left NaN-prefilled split output at K={k}, N={n}"
    );
    if let Some(index) = actual_bits
        .iter()
        .zip(&expected_bits)
        .position(|(actual, expected)| actual != expected)
    {
        panic!(
            "onecol SK2 prefetched raw split partials differ at K={k}, N={n}, index={index}: candidate=0x{:08x} ({:?}), production=0x{:08x} ({:?})",
            actual_bits[index],
            f32::from_bits(actual_bits[index]),
            expected_bits[index],
            f32::from_bits(expected_bits[index]),
        );
    }
}

#[test]
fn colmajor_1col_sk2_second_activation_prefetch_matches_raw_outputs() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active interleaved one-column SK2 kernel");
    let candidate = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, false);
    for (k, n) in [(1_024usize, 256usize), (5_376, 5_376)] {
        assert_colmajor_second_activation_prefetch_bits(&device, production, &candidate, k, n);
    }
}

#[test]
#[should_panic(expected = "onecol SK2 prefetched raw split partials differ")]
fn colmajor_1col_sk2_second_activation_prefetch_sabotage_fails() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active interleaved one-column SK2 kernel");
    let sabotaged = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, true);
    assert_colmajor_second_activation_prefetch_bits(&device, production, &sabotaged, 1_024, 256);
}

#[test]
#[ignore = "isolated GPU scheduling benchmark"]
fn colmajor_1col_sk2_second_activation_prefetch_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 5_376;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active interleaved one-column SK2 kernel");
    let candidate = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x3d71_842bu32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let output = device.new_buffer((N * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 16) * 2) as u64;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, iteration: usize| {
            let rotation = iteration % ROTATIONS;
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed_a[rotation], 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&output, 0),
                    ],
                    params,
                    groups * 256,
                    256,
                )
                .expect("encode one-column prefetch benchmark dispatch");
        };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("one-column prefetch warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for one-column warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("candidate_a", &candidate),
                ("production", production),
                ("candidate_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("candidate", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("one-column prefetch encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish one-column prefetch sample");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let streamed_bytes = (K * N * 3 * REPS) as f64 / 8.0;
            let gbps = streamed_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} weight_GBps={gbps:.2}"
            );
        }
    }
}

fn fused2_4col_bad_column_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_co(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production fused2 4col kernel");
    let (body, suffix) = tail.split_once(end).expect("production fused2 co boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "const uint tn1 = tn0 + 1u;",
        "const uint tn1 = tn0 + 2u;",
    );
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_4col",
        "linear_gemv_ishizuki_k3_fused2_4col_bad_column",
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
        .expect("compile fail-first fused2 4col pipeline");
    let function = library
        .get_function("linear_gemv_ishizuki_k3_fused2_4col_bad_column", None)
        .expect("fail-first fused2 4col entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fail-first fused2 4col pipeline")
}

fn fused2_mcg_overlap_pipeline(device: &Device, corrupt_decode: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let mut repacked = source.to_owned();
    let old_helper = r#"static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
    c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
    half2 h0 = as_type<half2>(c0.x), h1 = as_type<half2>(c0.y), h2 = as_type<half2>(c0.z), h3 = as_type<half2>(c0.w);
    v[0] = float(h0.x + h0.y); v[1] = float(h1.x + h1.y); v[2] = float(h2.x + h2.y); v[3] = float(h3.x + h3.y);
    uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
    c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
    half2 h4 = as_type<half2>(c1.x), h5 = as_type<half2>(c1.y), h6 = as_type<half2>(c1.z), h7 = as_type<half2>(c1.w);
    v[4] = float(h4.x + h4.y); v[5] = float(h5.x + h5.y); v[6] = float(h6.x + h6.y); v[7] = float(h7.x + h7.y);
}"#;
    let new_helper = r#"static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    uint4 c0 = uint4((A_hi >> 16) & 0xffffu, (A_hi >> 13) & 0xffffu, (A_hi >> 10) & 0xffffu, (A_hi >> 7) & 0xffffu);
    c0 = 0x3b603b60u ^ ((c0 * 0xCBAC1FEDu) & 0x8fff8fffu);
    uint4 c1 = uint4((A_hi >> 4) & 0xffffu, (A_hi >> 1) & 0xffffu, ((A_hi << 2) | (A_lo >> 30)) & 0xffffu, ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
    c1 = 0x3b603b60u ^ ((c1 * 0xCBAC1FEDu) & 0x8fff8fffu);
    half2 h0 = as_type<half2>(c0.x), h1 = as_type<half2>(c0.y), h2 = as_type<half2>(c0.z), h3 = as_type<half2>(c0.w);
    v[0] = float(h0.x + h0.y); v[1] = float(h1.x + h1.y); v[2] = float(h2.x + h2.y); v[3] = float(h3.x + h3.y);
    half2 h4 = as_type<half2>(c1.x), h5 = as_type<half2>(c1.y), h6 = as_type<half2>(c1.z), h7 = as_type<half2>(c1.w);
    v[4] = float(h4.x + h4.y); v[5] = float(h5.x + h5.y); v[6] = float(h6.x + h6.y); v[7] = float(h7.x + h7.y);
}"#;
    replace_once(&mut repacked, old_helper, new_helper);
    if corrupt_decode {
        replace_once(
            &mut repacked,
            "v[4] = float(h4.x + h4.y);",
            "v[4] = float(h4.x + h4.y) + 1.0f;",
        );
    }
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = repacked
        .split_once(start)
        .expect("production fused2 kernel after helper rewrite");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        if corrupt_decode {
            "linear_gemv_ishizuki_k3_fused2_2col_mcg_overlap_bad_decode"
        } else {
            "linear_gemv_ishizuki_k3_fused2_2col_mcg_overlap"
        },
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
        .expect("compile fused2 MCG-overlap candidate");
    let name = if corrupt_decode {
        "linear_gemv_ishizuki_k3_fused2_2col_mcg_overlap_bad_decode"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_mcg_overlap"
    };
    let function = library
        .get_function(name, None)
        .expect("fused2 MCG-overlap entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fused2 MCG-overlap pipeline")
}

fn fused2_pointer_recurrence_pipeline(
    device: &Device,
    corrupt_pointer: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "        const uint k_unroll_end = (tiles_k / step) * step;\n\n        uint tk = sg * 2u;",
        "        const uint k_unroll_end = (tiles_k / step) * step;\n\n        uint tk = sg * 2u;\n        const uint x_step = step * 16u;\n        const uint packed_step = step * stride;\n        const device half *xr0 = x_cur + tk * 16u + r0;\n        const device half *xr1 = xr0 + 16u;\n        const device uint *t0_0 = col0 + tk * stride;\n        const device uint *t1_0 = t0_0 + stride;\n        const device uint *t0_1 = col1 + tk * stride;\n        const device uint *t1_1 = t0_1 + stride;",
    );
    replace_once(
        &mut candidate,
        "            const device half *xr0 = x_cur + (tk + 0u) * 16u + r0;\n            const float p00",
        "            const float p00",
    );
    replace_once(
        &mut candidate,
        "            const device half *xr1 = x_cur + (tk + 1u) * 16u + r0;\n            const float p10",
        "            const float p10",
    );
    replace_once(
        &mut candidate,
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n\n            const device uint *t0_1 = col1 + (tk + 0u) * stride;\n            const device uint *t1_1 = col1 + (tk + 1u) * stride;\n\n",
        "",
    );
    replace_once(
        &mut candidate,
        "            acc1_1 += p10 * v1[4] + p11 * v1[5] + p12 * v1[6] + p13 * v1[7];\n            // T2b independent-column schedule end.",
        "            acc1_1 += p10 * v1[4] + p11 * v1[5] + p12 * v1[6] + p13 * v1[7];\n            xr0 += x_step;\n            xr1 += x_step;\n            t0_0 += packed_step;\n            t1_0 += packed_step;\n            t0_1 += packed_step;\n            t1_1 += packed_step;\n            // T2b independent-column schedule end.",
    );
    if corrupt_pointer {
        replace_once(
            &mut candidate,
            "        const device uint *t0_0 = col0 + tk * stride;\n        const device uint *t1_0 = t0_0 + stride;",
            "        const device uint *t0_0 = col0 + (tk + 1u) * stride;\n        const device uint *t1_0 = t0_0 + stride;",
        );
    }
    let name = if corrupt_pointer {
        "linear_gemv_ishizuki_k3_fused2_2col_pointer_recurrence_bad_pointer"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_pointer_recurrence"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_fused2_2col", name, 1);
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
        .expect("compile fused2 pointer-recurrence candidate");
    let function = library
        .get_function(name, None)
        .expect("fused2 pointer-recurrence entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fused2 pointer-recurrence pipeline")
}

fn fused2_full_decode_overlap_pipeline(
    device: &Device,
    corrupt_decode: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    let old_schedule = r#"            float v0[8];
            float v1[8];

            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);
            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);
            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);
            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);

            // T2b independent-column schedule begin.
            extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, v0);
            extract_v_mcg_32(w0_1.x, w0_1.y, sh0, rsh0, v1);
            acc0_0 += p00 * v0[0] + p01 * v0[1] + p02 * v0[2] + p03 * v0[3];
            acc0_1 += p00 * v0[4] + p01 * v0[5] + p02 * v0[6] + p03 * v0[7];
            acc1_0 += p00 * v1[0] + p01 * v1[1] + p02 * v1[2] + p03 * v1[3];
            acc1_1 += p00 * v1[4] + p01 * v1[5] + p02 * v1[6] + p03 * v1[7];

            extract_v_mcg_32(w1_0.x, w1_0.y, sh0, rsh0, v0);
            extract_v_mcg_32(w1_1.x, w1_1.y, sh0, rsh0, v1);
            acc0_0 += p10 * v0[0] + p11 * v0[1] + p12 * v0[2] + p13 * v0[3];
            acc0_1 += p10 * v0[4] + p11 * v0[5] + p12 * v0[6] + p13 * v0[7];
            acc1_0 += p10 * v1[0] + p11 * v1[1] + p12 * v1[2] + p13 * v1[3];
            acc1_1 += p10 * v1[4] + p11 * v1[5] + p12 * v1[6] + p13 * v1[7];
            // T2b independent-column schedule end."#;
    let new_schedule = r#"            float v0_0[8];
            float v0_1[8];
            float v1_0[8];
            float v1_1[8];

            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);
            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);
            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);
            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);

            // Decode all four independent tiles before the unchanged FP updates.
            extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, v0_0);
            extract_v_mcg_32(w0_1.x, w0_1.y, sh0, rsh0, v0_1);
            extract_v_mcg_32(w1_0.x, w1_0.y, sh0, rsh0, v1_0);
            extract_v_mcg_32(w1_1.x, w1_1.y, sh0, rsh0, v1_1);
            acc0_0 += p00 * v0_0[0] + p01 * v0_0[1] + p02 * v0_0[2] + p03 * v0_0[3];
            acc0_1 += p00 * v0_0[4] + p01 * v0_0[5] + p02 * v0_0[6] + p03 * v0_0[7];
            acc1_0 += p00 * v0_1[0] + p01 * v0_1[1] + p02 * v0_1[2] + p03 * v0_1[3];
            acc1_1 += p00 * v0_1[4] + p01 * v0_1[5] + p02 * v0_1[6] + p03 * v0_1[7];

            acc0_0 += p10 * v1_0[0] + p11 * v1_0[1] + p12 * v1_0[2] + p13 * v1_0[3];
            acc0_1 += p10 * v1_0[4] + p11 * v1_0[5] + p12 * v1_0[6] + p13 * v1_0[7];
            acc1_0 += p10 * v1_1[0] + p11 * v1_1[1] + p12 * v1_1[2] + p13 * v1_1[3];
            acc1_1 += p10 * v1_1[4] + p11 * v1_1[5] + p12 * v1_1[6] + p13 * v1_1[7];
            // T2b independent-column schedule end."#;
    replace_once(&mut candidate, old_schedule, new_schedule);
    if corrupt_decode {
        replace_once(
            &mut candidate,
            "extract_v_mcg_32(w1_1.x, w1_1.y, sh0, rsh0, v1_1);",
            "extract_v_mcg_32(w1_1.x, w1_1.y, sh0, rsh0, v1_1); v1_1[4] += 1.0f;",
        );
    }
    let name = if corrupt_decode {
        "linear_gemv_ishizuki_k3_fused2_2col_full_decode_overlap_bad_decode"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_full_decode_overlap"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_fused2_2col", name, 1);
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
        .expect("compile fused2 full-decode-overlap candidate");
    let function = library
        .get_function(name, None)
        .expect("fused2 full-decode-overlap entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile fused2 full-decode-overlap pipeline")
}

fn fused2_compact_quad_load_pipeline(device: &Device, corrupt_lane: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let helper_end = r#"static inline uint2 load_indexed_quad_words(
    const device uint *tile,
    uint word,
    uint target_lane,
    bool last_lane) {
    const uint own = tile[word];
    const uint neighbor = quad_shuffle(own, ushort(target_lane));
    return last_lane ? uint2(neighbor, own) : uint2(own, neighbor);
}"#;
    let compact_helper = r#"static inline uint2 load_compact_simdgroup_words(
    const device uint *tile,
    uint word,
    uint lane,
    uint quad_lane) {
    const bool last_lane = quad_lane == 3u;
    uint own = 0u;
    if (!last_lane) own = tile[word];
    const uint next_lane = lane == 30u ? 0u : (quad_lane == 2u ? lane + 2u : lane + 1u);
    const uint next = simd_shuffle(own, ushort(next_lane));
    if (last_lane) {
        const uint previous = simd_shuffle(own, ushort(lane - 1u));
        return uint2(previous, next);
    }
    return uint2(own, next);
}"#;
    let mut repacked = source.to_owned();
    replace_once(
        &mut repacked,
        helper_end,
        &format!("{helper_end}\n\n{compact_helper}"),
    );
    if corrupt_lane {
        replace_once(
            &mut repacked,
            "lane == 30u ? 0u : (quad_lane == 2u ? lane + 2u : lane + 1u)",
            "lane == 29u ? 0u : (quad_lane == 2u ? lane + 2u : lane + 1u)",
        );
    }
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = repacked
        .split_once(start)
        .expect("production fused2 kernel after compact helper insertion");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);\n            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);",
        "            const uint2 w0_0 = load_compact_simdgroup_words(t0_0, word, lane, quad_lane);\n            const uint2 w1_0 = load_compact_simdgroup_words(t1_0, word, lane, quad_lane);\n            const uint2 w0_1 = load_compact_simdgroup_words(t0_1, word, lane, quad_lane);\n            const uint2 w1_1 = load_compact_simdgroup_words(t1_1, word, lane, quad_lane);",
    );
    let name = if corrupt_lane {
        "linear_gemv_ishizuki_k3_fused2_2col_compact_quad_bad_lane"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_compact_quad"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_fused2_2col", name, 1);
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
        .expect("compile compact fused2 quad-load candidate");
    let function = library
        .get_function(name, None)
        .expect("compact fused2 quad-load entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile compact fused2 quad-load pipeline")
}

fn fused2_shared_input_pipeline(device: &Device, corrupt_input: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production fused2 4col boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "        const uint stride_x = shape[3];\n        const device half *x_cur = (is_b && stride_x != 0u) ? (x + stride_x) : x;",
        "        const device half *x_cur = x;",
    );
    if corrupt_input {
        replace_once(
            &mut candidate,
            "const device half *x_cur = x;",
            "const device half *x_cur = x + 1;",
        );
    }
    let name = if corrupt_input {
        "linear_gemv_ishizuki_k3_fused2_2col_shared_input_bad_offset"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_shared_input"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_fused2_2col", name, 1);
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
        .expect("compile shared-input fused2 candidate");
    let function = library
        .get_function(name, None)
        .expect("shared-input fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile shared-input fused2 pipeline")
}

fn single_job_no_post_barrier_fused2_pipeline(
    device: &Device,
    corrupt_output: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
    let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
    let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
    let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
    let mut candidate = format!("{start}{body}");
    let barrier = "        threadgroup_barrier(mem_flags::mem_threadgroup);";
    assert_eq!(candidate.matches(barrier).count(), 2);
    let barrier_at = candidate.rfind(barrier).expect("post-store barrier");
    candidate.replace_range(barrier_at..barrier_at + barrier.len(), "");
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_fused2_2col",
        if corrupt_output {
            "linear_gemv_ishizuki_k3_fused2_2col_single_job_bad_output"
        } else {
            "linear_gemv_ishizuki_k3_fused2_2col_single_job_no_barrier"
        },
        1,
    );
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[out_tn * 16u + out_lane] = sum;",
            "y[out_tn * 16u + out_lane] = sum + 1.0f;",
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
    let library = device
        .new_library_with_source(&combined, &CompileOptions::new())
        .expect("compile one-job no-barrier fused2 library");
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_fused2_2col_single_job_bad_output"
    } else {
        "linear_gemv_ishizuki_k3_fused2_2col_single_job_no_barrier"
    };
    let function = library
        .get_function(name, None)
        .expect("one-job no-barrier fused2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-job no-barrier fused2 pipeline")
}

fn sk2_loads_before_activations_pipeline(
    device: &Device,
    corrupt_word: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk4(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production colmajor SK4 kernel");
    let mut candidate = format!("{start}{body}");
    let old_schedule = concat!(
        "            const device half2 *xr0 = (const device half2 *)(x + (tk + 0u) * 16u + r0);\n",
        "            const half2 xr0_01 = xr0[0], xr0_89 = xr0[4];\n",
        "            const float4 p0 = float4(float(xr0_01.x), float(xr0_01.y), float(xr0_89.x), float(xr0_89.y));\n",
        "            const device half2 *xr1 = (const device half2 *)(x + (tk + 1u) * 16u + r0);\n",
        "            const half2 xr1_01 = xr1[0], xr1_89 = xr1[4];\n",
        "            const float4 p1 = float4(float(xr1_01.x), float(xr1_01.y), float(xr1_89.x), float(xr1_89.y));\n\n",
        "            const uint tkx = tk + step;\n",
        "            const device half2 *xr0b = (const device half2 *)(x + (tkx + 0u) * 16u + r0);\n",
        "            const half2 xr0b_01 = xr0b[0], xr0b_89 = xr0b[4];\n",
        "            const float4 q0 = float4(float(xr0b_01.x), float(xr0b_01.y), float(xr0b_89.x), float(xr0b_89.y));\n",
        "            const device half2 *xr1b = (const device half2 *)(x + (tkx + 1u) * 16u + r0);\n",
        "            const half2 xr1b_01 = xr1b[0], xr1b_89 = xr1b[4];\n",
        "            const float4 q1 = float4(float(xr1b_01.x), float(xr1b_01.y), float(xr1b_89.x), float(xr1b_89.y));\n\n",
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n",
        "            const device uint *t0_1 = col1 + (tk + 0u) * stride;\n",
        "            const device uint *t1_1 = col1 + (tk + 1u) * stride;\n\n",
        "            const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n",
        "            const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n",
        "            const device uint *u0_1 = col1 + (tkx + 0u) * stride;\n",
        "            const device uint *u1_1 = col1 + (tkx + 1u) * stride;\n\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n",
        "            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);\n",
        "            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);\n\n",
        "            const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n",
        "            const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n",
        "            const uint2 x0_1 = load_indexed_quad_words(u0_1, word, target_lane, last_lane);\n",
        "            const uint2 x1_1 = load_indexed_quad_words(u1_1, word, target_lane, last_lane);"
    );
    let new_schedule = concat!(
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n",
        "            const device uint *t0_1 = col1 + (tk + 0u) * stride;\n",
        "            const device uint *t1_1 = col1 + (tk + 1u) * stride;\n\n",
        "            const uint tkx = tk + step;\n",
        "            const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n",
        "            const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n",
        "            const device uint *u0_1 = col1 + (tkx + 0u) * stride;\n",
        "            const device uint *u1_1 = col1 + (tkx + 1u) * stride;\n\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n",
        "            const uint2 w0_1 = load_indexed_quad_words(t0_1, word, target_lane, last_lane);\n",
        "            const uint2 w1_1 = load_indexed_quad_words(t1_1, word, target_lane, last_lane);\n\n",
        "            const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n",
        "            const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n",
        "            const uint2 x0_1 = load_indexed_quad_words(u0_1, word, target_lane, last_lane);\n",
        "            const uint2 x1_1 = load_indexed_quad_words(u1_1, word, target_lane, last_lane);\n\n",
        "            const device half2 *xr0 = (const device half2 *)(x + (tk + 0u) * 16u + r0);\n",
        "            const half2 xr0_01 = xr0[0], xr0_89 = xr0[4];\n",
        "            const float4 p0 = float4(float(xr0_01.x), float(xr0_01.y), float(xr0_89.x), float(xr0_89.y));\n",
        "            const device half2 *xr1 = (const device half2 *)(x + (tk + 1u) * 16u + r0);\n",
        "            const half2 xr1_01 = xr1[0], xr1_89 = xr1[4];\n",
        "            const float4 p1 = float4(float(xr1_01.x), float(xr1_01.y), float(xr1_89.x), float(xr1_89.y));\n\n",
        "            const device half2 *xr0b = (const device half2 *)(x + (tkx + 0u) * 16u + r0);\n",
        "            const half2 xr0b_01 = xr0b[0], xr0b_89 = xr0b[4];\n",
        "            const float4 q0 = float4(float(xr0b_01.x), float(xr0b_01.y), float(xr0b_89.x), float(xr0b_89.y));\n",
        "            const device half2 *xr1b = (const device half2 *)(x + (tkx + 1u) * 16u + r0);\n",
        "            const half2 xr1b_01 = xr1b[0], xr1b_89 = xr1b[4];\n",
        "            const float4 q1 = float4(float(xr1b_01.x), float(xr1b_01.y), float(xr1b_89.x), float(xr1b_89.y));"
    );
    replace_once(&mut candidate, old_schedule, new_schedule);
    if corrupt_word {
        replace_once(
            &mut candidate,
            "word = word >= WORDS ? word - WORDS : word;",
            "word = (word >= WORDS ? word - WORDS : word) ^ 1u;",
        );
        assert!(candidate.contains("word = (word >= WORDS ? word - WORDS : word) ^ 1u;"));
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2",
        if corrupt_word {
            "linear_gemv_ishizuki_k3_colmajor_2col_sk2_bad_word"
        } else {
            "linear_gemv_ishizuki_k3_colmajor_2col_sk2_hoisted"
        },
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
        .expect("compile SK2 load schedule candidate");
    let name = if corrupt_word {
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2_bad_word"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2_hoisted"
    };
    let function = library
        .get_function(name, None)
        .expect("SK2 candidate entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile SK2 candidate pipeline")
}

fn sk2_interleaved_mapping_pipeline(device: &Device, corrupt_output: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_2col_sk4(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production colmajor SK4 kernel");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "        const uint tn = tg % pairs_n;\n        const uint sk = tg / pairs_n;",
        "        const uint tn = tg / SK;\n        const uint sk = tg % SK;",
    );
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[sk * N + out_tn * 16u + out_lane] = sum;",
            "y[sk * N + out_tn * 16u + out_lane] = sum + 1.0f;",
        );
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2",
        if corrupt_output {
            "linear_gemv_ishizuki_k3_colmajor_2col_sk2_bad_output"
        } else {
            "linear_gemv_ishizuki_k3_colmajor_2col_sk2_interleaved"
        },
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
        .expect("compile SK2 interleaved mapping");
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2_bad_output"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_2col_sk2_interleaved"
    };
    let function = library
        .get_function(name, None)
        .expect("SK2 mapping entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile SK2 mapping pipeline")
}

fn sk2_1col_interleaved_mapping_pipeline(
    device: &Device,
    corrupt_output: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor 1col SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("production colmajor 2col SK2 kernel");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "        const uint tn = tg % tiles_n;\n        const uint sk = tg / tiles_n;",
        "        const uint tn = tg / SK;\n        const uint sk = tg % SK;",
    );
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[sk * N + tn * 16u + lid] = sum;",
            "y[sk * N + tn * 16u + lid] = sum + 1.0f;",
        );
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2",
        if corrupt_output {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_output"
        } else {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved"
        },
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
        .expect("compile one-column SK2 interleaved mapping");
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_output"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved"
    };
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 mapping entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 mapping pipeline")
}

fn sk2_1col_load_hoisted_pipeline(device: &Device, corrupt_output: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor 1col SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 candidate boundary");
    let mut candidate = format!("{start}{body}");

    let activations_then_weights = concat!(
        "            const device half *xr0 = x + (tk + 0u) * 16u + r0;\n",
        "            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);\n",
        "            const device half *xr1 = x + (tk + 1u) * 16u + r0;\n",
        "            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);\n\n",
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n\n",
        "            float v[8];\n\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);"
    );
    let weights_then_activations = concat!(
        "            const device uint *t0_0 = col0 + (tk + 0u) * stride;\n",
        "            const device uint *t1_0 = col0 + (tk + 1u) * stride;\n",
        "            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n\n",
        "            const device half *xr0 = x + (tk + 0u) * 16u + r0;\n",
        "            const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);\n",
        "            const device half *xr1 = x + (tk + 1u) * 16u + r0;\n",
        "            const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);\n\n",
        "            float v[8];"
    );
    assert_eq!(candidate.matches(activations_then_weights).count(), 2);
    candidate = candidate.replace(activations_then_weights, weights_then_activations);

    let second_trip_activations_then_weights = concat!(
        "                const device half *xr0b = x + (tkx + 0u) * 16u + r0;\n",
        "                const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);\n",
        "                const device half *xr1b = x + (tkx + 1u) * 16u + r0;\n",
        "                const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);\n\n",
        "                const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n",
        "                const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n\n",
        "                const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n",
        "                const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);"
    );
    let second_trip_weights_then_activations = concat!(
        "                const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n",
        "                const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n",
        "                const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n",
        "                const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n\n",
        "                const device half *xr0b = x + (tkx + 0u) * 16u + r0;\n",
        "                const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);\n",
        "                const device half *xr1b = x + (tkx + 1u) * 16u + r0;\n",
        "                const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);"
    );
    replace_once(
        &mut candidate,
        second_trip_activations_then_weights,
        second_trip_weights_then_activations,
    );

    let scalar_tail_activations_then_weight = concat!(
        "            const device half *xr0 = x + tk * 16u + r0;\n",
        "            const float p0 = float(xr0[0]), p1 = float(xr0[1]), p2 = float(xr0[8]), p3 = float(xr0[9]);\n",
        "            const device uint *t0_0 = col0 + tk * stride;\n",
        "            const uint2 a0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);"
    );
    let scalar_tail_weight_then_activations = concat!(
        "            const device uint *t0_0 = col0 + tk * stride;\n",
        "            const uint2 a0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n",
        "            const device half *xr0 = x + tk * 16u + r0;\n",
        "            const float p0 = float(xr0[0]), p1 = float(xr0[1]), p2 = float(xr0[8]), p3 = float(xr0[9]);"
    );
    replace_once(
        &mut candidate,
        scalar_tail_activations_then_weight,
        scalar_tail_weight_then_activations,
    );
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[sk * N + tn * 16u + lid] = sum;",
            "y[sk * N + tn * 16u + lid] = sum + 1.0f;",
        );
    }
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2",
        if corrupt_output {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_hoist"
        } else {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_load_hoisted"
        },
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
        .expect("compile one-column SK2 load-hoisted variant");
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_hoist"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_load_hoisted"
    };
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 load-hoisted entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 load-hoisted pipeline")
}

fn sk2_1col_unroll8_pipeline(device: &Device, corrupt_duplicate: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor 1col SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 candidate boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "for (; tk + step < k_unroll_end; tk += 2u * step) {",
        "for (; tk + 3u * step < k_unroll_end; tk += 4u * step) {",
    );

    let block_start = candidate
        .find("            // Second trip of the pair")
        .expect("existing second-pair unroll block");
    let loop_end = candidate[block_start..]
        .find("\n        }\n\n        for (; tk < k_unroll_end;")
        .map(|relative| block_start + relative)
        .expect("main K loop end after unrolled pair");
    let block = candidate[block_start..loop_end].to_string();
    let mut third_pair = block.clone();
    replace_once(
        &mut third_pair,
        "const uint tkx = tk + step;",
        "const uint tkx = tk + 2u * step;",
    );
    let mut fourth_pair = block;
    replace_once(
        &mut fourth_pair,
        "const uint tkx = tk + step;",
        "const uint tkx = tk + 3u * step;",
    );
    if corrupt_duplicate {
        replace_once(
            &mut third_pair,
            "const uint tkx = tk + 2u * step;",
            "const uint tkx = tk + 3u * step;",
        );
    }
    candidate.insert_str(loop_end, &format!("\n{third_pair}\n{fourth_pair}"));
    let bad_name = if corrupt_duplicate {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_unroll8"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_unroll8"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", bad_name, 1);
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
        .expect("compile one-column SK2 unroll8 variant");
    let function = library
        .get_function(bad_name, None)
        .expect("one-column SK2 unroll8 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 unroll8 pipeline")
}

fn sk2_1col_unroll2_pipeline(device: &Device, corrupt_output: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor 1col SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 candidate boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "for (; tk + step < k_unroll_end; tk += 2u * step) {",
        "for (; tk < k_unroll_end; tk += step) {",
    );
    let block_start = candidate
        .find("            // Second trip of the pair")
        .expect("existing second-pair unroll block");
    let loop_end = candidate[block_start..]
        .find("\n        }\n\n        for (; tk < k_unroll_end;")
        .map(|relative| block_start + relative)
        .expect("main K loop end after unrolled pair");
    candidate.replace_range(block_start..loop_end, "");
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[sk * N + tn * 16u + lid] = sum;",
            "y[sk * N + tn * 16u + lid] = sum + 1.0f;",
        );
    }
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_unroll2_bad_output"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_unroll2"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile one-column SK2 unroll2 variant");
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 unroll2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 unroll2 pipeline")
}

fn sk2_1col_unroll6_pipeline(device: &Device, corrupt_output: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production colmajor 1col SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 candidate boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "for (; tk + step < k_unroll_end; tk += 2u * step) {",
        "for (; tk + 2u * step < k_unroll_end; tk += 3u * step) {",
    );
    let block_start = candidate
        .find("            // Second trip of the pair")
        .expect("existing second-pair unroll block");
    let loop_end = candidate[block_start..]
        .find("\n        }\n\n        for (; tk < k_unroll_end;")
        .map(|relative| block_start + relative)
        .expect("main K loop end after unrolled pair");
    let block = candidate[block_start..loop_end].to_string();
    let mut third_pair = block;
    replace_once(
        &mut third_pair,
        "const uint tkx = tk + step;",
        "const uint tkx = tk + 2u * step;",
    );
    candidate.insert_str(loop_end, &format!("\n{third_pair}"));
    if corrupt_output {
        replace_once(
            &mut candidate,
            "y[sk * N + tn * 16u + lid] = sum;",
            "y[sk * N + tn * 16u + lid] = sum + 1.0f;",
        );
    }
    let name = if corrupt_output {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_unroll6_bad_output"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_unroll6"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile one-column SK2 unroll6 variant");
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 unroll6 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 unroll6 pipeline")
}

fn onecol_sk2_bad_output_pipeline(device: &Device) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "y[sk * N + tn * 16u + lid] = sum;",
        "y[sk * N + tn * 16u + lid] = sum + 1.0f;",
    );
    let name = "linear_gemv_ishizuki_k3_colmajor_1col_sk2_bad_grid_output";
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile one-column SK2 output mutation");
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 bad output entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 bad output pipeline")
}

fn onecol_sk2_sg2_virtual8_pipeline(device: &Device, corrupt_word: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 candidate boundary");
    let mut candidate = format!("{start}{body}");
    replace_once(
        &mut candidate,
        "constexpr int SG = 8;",
        "constexpr int SG = 2;",
    );
    replace_once(
        &mut candidate,
        "threadgroup float red[SG][16];",
        "threadgroup float red[8][16];",
    );
    replace_once(
        &mut candidate,
        "const uint step = SG * 2u;",
        "const uint step = 16u;",
    );
    let compute_start = candidate
        .find("        float acc0 = 0.0f;")
        .expect("accumulator start");
    let compute_end = candidate[compute_start..]
        .find("        threadgroup_barrier(mem_flags::mem_threadgroup);")
        .map(|i| compute_start + i)
        .expect("barrier after partial store");
    let mut compute = candidate[compute_start..compute_end].to_string();
    replace_once(
        &mut compute,
        "uint tk = k_start + sg * 2u;",
        "uint tk = k_start + vsg * 2u;",
    );
    replace_once(
        &mut compute,
        "k_unroll_end + sg; tk < k_end; tk += SG",
        "k_unroll_end + vsg; tk < k_end; tk += 8u",
    );
    replace_once(&mut compute, "red[sg][lane / 4u]", "red[vsg][lane / 4u]");
    replace_once(
        &mut compute,
        "red[sg][lane / 4u + 8u]",
        "red[vsg][lane / 4u + 8u]",
    );
    if corrupt_word {
        let needle = "load_indexed_quad_words(t0_0, word, target_lane, last_lane)";
        let offset = compute.find(needle).expect("first packed word load");
        compute.replace_range(
            offset..offset + needle.len(),
            "load_indexed_quad_words(t0_0, word ^ 1u, target_lane, last_lane)",
        );
    }
    candidate.replace_range(
        compute_start..compute_end,
        &format!(
            "        for (uint vsg = sg; vsg < 8u; vsg += 2u) {{\n{}\n        }}\n",
            compute
        ),
    );
    replace_once(
        &mut candidate,
        "for (int g = 0; g < SG; ++g)",
        "for (int g = 0; g < 8; ++g)",
    );
    let name = if corrupt_word {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_sg2_virtual8_bad_word"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_sg2_virtual8"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile one-column SK2 SG2 virtual-eight variant");
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 SG2 virtual-eight entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 SG2 virtual-eight pipeline")
}

#[test]
fn onecol_sk2_sg2_virtual8_matches_and_detects_bad_word() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active one-column SK2 kernel");
    let candidate = onecol_sk2_sg2_virtual8_pipeline(&device, false);
    let sabotaged = onecol_sk2_sg2_virtual8_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (k, n)) in [(256usize, 256usize), (592, 256), (21_504, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed = upload_u16(
            &device,
            &packed_projection_xorshift(k, n, 0x91d3 + case as u32),
        );
        let input_words: Vec<u16> = (0..k)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected =
            dispatch_colmajor_1col_sk2(&production, &device, &queue, &packed, &input, k, n);
        let run_candidate = |pipeline: &ComputePipelineState| {
            let output =
                device.new_buffer((n * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
            let ptr = output.as_ref().contents() as *mut f32;
            for i in 0..n * 2 {
                unsafe { ptr.add(i).write(f32::NAN) };
            }
            let shape = [k as u32, n as u32];
            let params = unsafe {
                std::slice::from_raw_parts(
                    shape.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&shape),
                )
            };
            let groups = (n / 16 * 2) as u64;
            let mut encoder = MetalEncoder::new(&queue).expect("SG2 virtual-eight encoder");
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed, 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&output, 0),
                    ],
                    params,
                    groups * 64,
                    64,
                )
                .expect("encode SG2 virtual-eight projection");
            encoder
                .commit_and_wait()
                .expect("wait for SG2 virtual-eight projection");
            output
        };
        let actual = run_candidate(&candidate);
        let expected_bits = raw_output(&expected, n * 2);
        let actual_bits = raw_output(&actual, n * 2);
        assert!(
            expected_bits.iter().all(|x| f32::from_bits(*x).is_finite()),
            "production left NaN partial at K={k}"
        );
        assert!(
            actual_bits.iter().all(|x| f32::from_bits(*x).is_finite()),
            "SG2 route left NaN partial at K={k}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "SG2 virtual-eight raw split partials differ at K={k}, N={n}"
        );
        let signs = upload_u16(&device, &vec![f16::ONE.to_bits(); n]);
        let finalize = |raw: &Buffer| {
            let output = device.new_buffer((n * 2) as u64, MTLResourceOptions::StorageModeShared);
            let blocks = (n / 128) as u32;
            let params =
                unsafe { std::slice::from_raw_parts((&blocks as *const u32).cast::<u8>(), 4) };
            let mut encoder = MetalEncoder::new(&queue).expect("SK2 finalizer encoder");
            encoder
                .dispatch_1d_offset(
                    &kernels.finalize_simd_sk2_pipeline,
                    &[
                        TensorRef::new(raw, 0),
                        TensorRef::new(&signs, 0),
                        TensorRef::new(&output, 0),
                    ],
                    params,
                    (blocks * 32) as u64,
                    32,
                )
                .expect("encode SK2 finalizer");
            encoder.commit_and_wait().expect("wait for SK2 finalizer");
            let ptr = output.as_ref().contents() as *const u16;
            (0..n)
                .map(|i| unsafe { ptr.add(i).read() })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            finalize(&actual),
            finalize(&expected),
            "SG2 finalized FP16 output differs at K={k}, N={n}"
        );
        if case == 2 {
            let bad = run_candidate(&sabotaged);
            assert_ne!(
                raw_output(&bad, n * 2),
                expected_bits,
                "fail-first packed-word mutation preserved raw partials"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after parity passes"]
fn onecol_sk2_sg2_virtual8_streaming_microbenchmark() {
    const K: usize = 21_504;
    const N: usize = 5_376;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active SK2 kernel");
    let candidate = onecol_sk2_sg2_virtual8_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x29b7_4e31u32;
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
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let output = device.new_buffer((N * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (N / 16 * 2) as u64;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, threads: u64, i: usize| {
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&weights[i % ROTATIONS], 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&output, 0),
                    ],
                    params,
                    groups * threads,
                    threads,
                )
                .expect("encode SG2 streaming dispatch");
        };
    for (pipeline, threads) in [(production, 256), (&candidate, 64)] {
        let mut encoder = MetalEncoder::new(&queue).expect("SG2 warmup encoder");
        for i in 0..8 {
            dispatch(&mut encoder, pipeline, threads, i);
        }
        encoder.commit_and_wait().expect("wait for SG2 warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("sg2_a", &candidate, 64),
                ("production", production, 256),
                ("sg2_b", &candidate, 64),
            ]
        } else {
            [
                ("production_a", production, 256),
                ("sg2", &candidate, 64),
                ("production_b", production, 256),
            ]
        };
        for (label, pipeline, threads) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("SG2 streaming encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, threads, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish SG2 streaming batch");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * REPS) as f64 / 8.0;
            println!(
                "sample={sample} variant={label} groups={groups} threads={threads} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={:.2}",
                weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9
            );
        }
    }
}

fn sk2_1col_direct_neighbor_pipeline(
    device: &Device,
    corrupt_neighbor: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    assert!(candidate.contains("load_indexed_quad_words("));
    candidate = candidate.replace("load_indexed_quad_words(", "load_direct_quad_words(");
    candidate = candidate.replacen(
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2",
        if corrupt_neighbor {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_direct_neighbor_bad_index"
        } else {
            "linear_gemv_ishizuki_k3_colmajor_1col_sk2_direct_neighbor"
        },
        1,
    );
    let helper = if corrupt_neighbor {
        "static inline uint2 load_direct_quad_words(const device uint *tile, uint word, uint target_lane, bool last_lane) {\n    constexpr uint WORDS = 24u;\n    const uint own = tile[word];\n    const uint neighbor_word = word;\n    const uint neighbor = tile[neighbor_word];\n    return last_lane ? uint2(neighbor, own) : uint2(own, neighbor);\n}\n"
    } else {
        "static inline uint2 load_direct_quad_words(const device uint *tile, uint word, uint target_lane, bool last_lane) {\n    constexpr uint WORDS = 24u;\n    const uint own = tile[word];\n    const uint neighbor_word = last_lane ? (word == 0u ? WORDS - 1u : word - 1u) : (word + 1u == WORDS ? 0u : word + 1u);\n    const uint neighbor = tile[neighbor_word];\n    return last_lane ? uint2(neighbor, own) : uint2(own, neighbor);\n}\n"
    };
    let combined = format!(
        "{}\n{}\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        helper,
        prefix,
        candidate,
        end,
        suffix
    );
    let name = if corrupt_neighbor {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_direct_neighbor_bad_index"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_direct_neighbor"
    };
    let library = device
        .new_library_with_source(&combined, &CompileOptions::new())
        .expect("compile one-column SK2 direct-neighbor candidate");
    let function = library
        .get_function(name, None)
        .expect("one-column SK2 direct-neighbor entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column SK2 direct-neighbor pipeline")
}

fn sk2_1col_scalar_mcg_pipeline(device: &Device, corrupt_state: bool) -> ComputePipelineState {
    let mut source = include_str!("../../kernels/src/linear_repacked.metal").to_owned();
    let function_start = source
        .find("static inline void extract_v_mcg_32(")
        .expect("vector MCG helper");
    let function_end = source[function_start..]
        .find("\n}\n")
        .map(|relative| function_start + relative + 3)
        .expect("vector MCG helper end");
    let helper = if corrupt_state {
        "static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {\n    const ulong A = ((((ulong)wa << 32) | ulong(wb)) << sh0) ^ (1ul << 63);\n    extract_v_mcg_fast(A, v);\n}"
    } else {
        "static inline void extract_v_mcg_32(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {\n    const ulong A = (((ulong(wa) << 32) | ulong(wb)) << sh0);\n    extract_v_mcg_fast(A, v);\n}"
    };
    source.replace_range(function_start..function_end, helper);
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .as_str()
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    let name = if corrupt_state {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_scalar_mcg_bad_state"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_scalar_mcg"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
    let combined = format!(
        "{}\nstatic inline void extract_v_mcg_fast(ulong, thread float v[8]);\n{}{}{}{}",
        include_str!("../../kernels/src/linear.metal"),
        prefix,
        candidate,
        end,
        suffix
    );
    let library = device
        .new_library_with_source(&combined, &CompileOptions::new())
        .expect("compile one-column scalar MCG candidate");
    let function = library
        .get_function(name, None)
        .expect("one-column scalar MCG entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile one-column scalar MCG pipeline")
}

fn sk2_1col_pair_load_hoisted_pipeline(
    device: &Device,
    corrupt_hoisted_tile: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    let block_start = candidate
        .find("            // Second trip of the pair")
        .expect("second K-pair block");
    let compute_start = candidate[block_start..]
        .find("                extract_v_mcg_32(x0_0.x, x0_0.y, sh0, rsh0, v);")
        .map(|relative| block_start + relative)
        .expect("second K-pair first dequantization");
    let mut loads = candidate[block_start..compute_start].to_string();
    if corrupt_hoisted_tile {
        replace_once(
            &mut loads,
            "const uint tkx = tk + step;",
            "const uint tkx = tk + 2u * step;",
        );
    }
    candidate.replace_range(block_start..compute_start, "");
    let insert_after =
        "const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);";
    let insert_at = candidate
        .find(insert_after)
        .expect("first K-pair packed word load")
        + insert_after.len();
    candidate.insert_str(insert_at, &format!("\n{loads}"));
    let name = if corrupt_hoisted_tile {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_pair_load_hoisted_bad_tile"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_pair_load_hoisted"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile second-pair load-hoisted SK2 candidate");
    let function = library
        .get_function(name, None)
        .expect("second-pair load-hoisted SK2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile second-pair load-hoisted SK2 pipeline")
}

fn sk2_1col_dual_decode_pipeline(device: &Device, corrupt_second: bool) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    let old_block = "            float v[8];\n\n            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n\n            extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, v);\n            acc0 += p00 * v[0] + p01 * v[1] + p02 * v[2] + p03 * v[3];\n            acc1 += p00 * v[4] + p01 * v[5] + p02 * v[6] + p03 * v[7];\n\n            extract_v_mcg_32(w1_0.x, w1_0.y, sh0, rsh0, v);\n            acc0 += p10 * v[0] + p11 * v[1] + p12 * v[2] + p13 * v[3];\n            acc1 += p10 * v[4] + p11 * v[5] + p12 * v[6] + p13 * v[7];\n\n            // Second trip of the pair — tiles tk+step, tk+step+1 (same order).\n            {\n                const uint tkx = tk + step;\n                const device half *xr0b = x + (tkx + 0u) * 16u + r0;\n                const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);\n                const device half *xr1b = x + (tkx + 1u) * 16u + r0;\n                const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);\n\n                const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n                const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n\n                const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n                const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n\n                extract_v_mcg_32(x0_0.x, x0_0.y, sh0, rsh0, v);\n                acc0 += q00 * v[0] + q01 * v[1] + q02 * v[2] + q03 * v[3];\n                acc1 += q00 * v[4] + q01 * v[5] + q02 * v[6] + q03 * v[7];\n\n                extract_v_mcg_32(x1_0.x, x1_0.y, sh0, rsh0, v);\n                acc0 += q10 * v[0] + q11 * v[1] + q12 * v[2] + q13 * v[3];\n                acc1 += q10 * v[4] + q11 * v[5] + q12 * v[6] + q13 * v[7];\n            }";
    let new_block = "            float v0[8], v1[8];\n\n            const uint2 w0_0 = load_indexed_quad_words(t0_0, word, target_lane, last_lane);\n            const uint2 w1_0 = load_indexed_quad_words(t1_0, word, target_lane, last_lane);\n\n            extract_v_mcg_32(w0_0.x, w0_0.y, sh0, rsh0, v0);\n            extract_v_mcg_32(w1_0.x, w1_0.y, sh0, rsh0, v1);\n            acc0 += p00 * v0[0] + p01 * v0[1] + p02 * v0[2] + p03 * v0[3];\n            acc1 += p00 * v0[4] + p01 * v0[5] + p02 * v0[6] + p03 * v0[7];\n            acc0 += p10 * v1[0] + p11 * v1[1] + p12 * v1[2] + p13 * v1[3];\n            acc1 += p10 * v1[4] + p11 * v1[5] + p12 * v1[6] + p13 * v1[7];\n\n            // Second trip of the pair — tiles tk+step, tk+step+1 (same order).\n            {\n                const uint tkx = tk + step;\n                const device half *xr0b = x + (tkx + 0u) * 16u + r0;\n                const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);\n                const device half *xr1b = x + (tkx + 1u) * 16u + r0;\n                const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);\n\n                const device uint *u0_0 = col0 + (tkx + 0u) * stride;\n                const device uint *u1_0 = col0 + (tkx + 1u) * stride;\n\n                const uint2 x0_0 = load_indexed_quad_words(u0_0, word, target_lane, last_lane);\n                const uint2 x1_0 = load_indexed_quad_words(u1_0, word, target_lane, last_lane);\n\n                extract_v_mcg_32(x0_0.x, x0_0.y, sh0, rsh0, v0);\n                extract_v_mcg_32(x1_0.x, x1_0.y, sh0, rsh0, v1);\n                acc0 += q00 * v0[0] + q01 * v0[1] + q02 * v0[2] + q03 * v0[3];\n                acc1 += q00 * v0[4] + q01 * v0[5] + q02 * v0[6] + q03 * v0[7];\n                acc0 += q10 * v1[0] + q11 * v1[1] + q12 * v1[2] + q13 * v1[3];\n                acc1 += q10 * v1[4] + q11 * v1[5] + q12 * v1[6] + q13 * v1[7];\n            }";
    replace_once(&mut candidate, old_block, new_block);
    if corrupt_second {
        replace_once(
            &mut candidate,
            "extract_v_mcg_32(x1_0.x, x1_0.y, sh0, rsh0, v1);",
            "extract_v_mcg_32(x1_0.x, x1_0.y, sh0, rsh0, v1);\n                v1[0] += 1.0f;",
        );
    }
    let name = if corrupt_second {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_dual_decode_bad_second"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_dual_decode"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile dual-decode SK2 candidate");
    let function = library
        .get_function(name, None)
        .expect("dual-decode SK2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile dual-decode SK2 pipeline")
}

fn sk2_1col_half2_activations_pipeline(
    device: &Device,
    swap_first_pair: bool,
) -> ComputePipelineState {
    let source = include_str!("../../kernels/src/linear_repacked.metal");
    let start = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2(";
    let end = "kernel void linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved(";
    let (prefix, tail) = source
        .split_once(start)
        .expect("production one-column SK2 kernel");
    let (body, suffix) = tail
        .split_once(end)
        .expect("one-column SK2 interleaved boundary");
    let mut candidate = format!("{start}{body}");
    for (old, new, expected_count) in [
        (
            "const float p00 = float(xr0[0]), p01 = float(xr0[1]), p02 = float(xr0[8]), p03 = float(xr0[9]);",
            "const device half2 *xv0 = (const device half2 *)xr0;\n            const half2 p0a = xv0[0], p0b = xv0[4];\n            const float p00 = float(p0a.x), p01 = float(p0a.y), p02 = float(p0b.x), p03 = float(p0b.y);",
            2,
        ),
        (
            "const float p10 = float(xr1[0]), p11 = float(xr1[1]), p12 = float(xr1[8]), p13 = float(xr1[9]);",
            "const device half2 *xv1 = (const device half2 *)xr1;\n            const half2 p1a = xv1[0], p1b = xv1[4];\n            const float p10 = float(p1a.x), p11 = float(p1a.y), p12 = float(p1b.x), p13 = float(p1b.y);",
            2,
        ),
        (
            "const float q00 = float(xr0b[0]), q01 = float(xr0b[1]), q02 = float(xr0b[8]), q03 = float(xr0b[9]);",
            "const device half2 *xv0b = (const device half2 *)xr0b;\n                const half2 q0a = xv0b[0], q0b = xv0b[4];\n                const float q00 = float(q0a.x), q01 = float(q0a.y), q02 = float(q0b.x), q03 = float(q0b.y);",
            1,
        ),
        (
            "const float q10 = float(xr1b[0]), q11 = float(xr1b[1]), q12 = float(xr1b[8]), q13 = float(xr1b[9]);",
            "const device half2 *xv1b = (const device half2 *)xr1b;\n                const half2 q1a = xv1b[0], q1b = xv1b[4];\n                const float q10 = float(q1a.x), q11 = float(q1a.y), q12 = float(q1b.x), q13 = float(q1b.y);",
            1,
        ),
        (
            "const float p0 = float(xr0[0]), p1 = float(xr0[1]), p2 = float(xr0[8]), p3 = float(xr0[9]);",
            "const device half2 *xv0 = (const device half2 *)xr0;\n            const half2 p0a = xv0[0], p0b = xv0[4];\n            const float p0 = float(p0a.x), p1 = float(p0a.y), p2 = float(p0b.x), p3 = float(p0b.y);",
            1,
        ),
    ] {
        let count = candidate.matches(old).count();
        assert_eq!(
            count, expected_count,
            "expected scalar activation snippet count"
        );
        candidate = candidate.replace(old, new);
    }
    if swap_first_pair {
        let anchor = "const half2 p0a = xv0[0], p0b = xv0[4];";
        assert_eq!(candidate.matches(anchor).count(), 3);
        candidate = candidate.replacen(
            anchor,
            "const half2 p0a = half2(xv0[0].y, xv0[0].x), p0b = xv0[4];",
            1,
        );
    }
    let name = if swap_first_pair {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_half2_bad_activation"
    } else {
        "linear_gemv_ishizuki_k3_colmajor_1col_sk2_half2_activations"
    };
    candidate = candidate.replacen("linear_gemv_ishizuki_k3_colmajor_1col_sk2", name, 1);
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
        .expect("compile half2-activation SK2 candidate");
    let function = library
        .get_function(name, None)
        .expect("half2-activation SK2 entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile half2-activation SK2 pipeline")
}

fn dispatch_colmajor_sk2(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    packed: &Buffer,
    input: &Buffer,
    in_features: usize,
    out_features: usize,
) -> Buffer {
    let output = device.new_buffer(
        (out_features * 2 * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let ptr = output.as_ref().contents() as *mut f32;
    for i in 0..out_features * 2 {
        unsafe { ptr.add(i).write(f32::NAN) };
    }
    let shape = [in_features as u32, out_features as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (out_features / 32) as u64 * 2;
    let mut encoder = MetalEncoder::new(queue).expect("SK2 comparator encoder");
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed, 0),
                TensorRef::new(input, 0),
                TensorRef::new(&output, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("encode SK2 comparator projection");
    encoder.commit_and_wait().expect("wait for SK2 comparator");
    output
}

fn dispatch_colmajor_1col_sk2(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    packed: &Buffer,
    input: &Buffer,
    in_features: usize,
    out_features: usize,
) -> Buffer {
    let output = device.new_buffer(
        (out_features * 2 * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let ptr = output.as_ref().contents() as *mut f32;
    for i in 0..out_features * 2 {
        unsafe { ptr.add(i).write(f32::NAN) };
    }
    let shape = [in_features as u32, out_features as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (out_features / 16) as u64 * 2;
    let mut encoder = MetalEncoder::new(queue).expect("one-column SK2 encoder");
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed, 0),
                TensorRef::new(input, 0),
                TensorRef::new(&output, 0),
            ],
            params,
            groups * 256,
            256,
        )
        .expect("encode one-column SK2 projection");
    encoder
        .commit_and_wait()
        .expect("wait for one-column SK2 projection");
    output
}

fn dispatch_colmajor_1col_sk2_grid(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    packed: &Buffer,
    input: &Buffer,
    in_features: usize,
    out_features: usize,
    groups: usize,
) -> Buffer {
    let output = device.new_buffer(
        (out_features * 2 * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let ptr = output.as_ref().contents() as *mut f32;
    for i in 0..out_features * 2 {
        unsafe { ptr.add(i).write(f32::NAN) };
    }
    let shape = [in_features as u32, out_features as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let mut encoder = MetalEncoder::new(queue).expect("one-column SK2 grid encoder");
    encoder
        .dispatch_1d_offset(
            pipeline,
            &[
                TensorRef::new(packed, 0),
                TensorRef::new(input, 0),
                TensorRef::new(&output, 0),
            ],
            params,
            groups as u64 * 256,
            256,
        )
        .expect("encode one-column SK2 grid projection");
    encoder
        .commit_and_wait()
        .expect("wait for one-column SK2 grid projection");
    output
}

fn reference_fused_projection(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    gate: &Buffer,
    up: &Buffer,
    inputs: &Buffer,
    in_features: usize,
    out_features: usize,
    groups: u64,
) -> (Buffer, Buffer) {
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let mut encoder = MetalEncoder::new(queue).expect("baseline encoder");
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        in_features as u32,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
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

fn fused2_grid_projection(
    pipeline: &ComputePipelineState,
    device: &Device,
    queue: &metal::CommandQueue,
    gate: &Buffer,
    up: &Buffer,
    inputs: &Buffer,
    in_features: usize,
    out_features: usize,
    groups: u64,
    up_stride: usize,
) -> (Buffer, Buffer) {
    let raw_gate = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let raw_up = device.new_buffer(
        (out_features * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    for output in [&raw_gate, &raw_up] {
        let ptr = output.as_ref().contents() as *mut f32;
        for index in 0..out_features {
            unsafe { ptr.add(index).write(f32::NAN) };
        }
    }
    let shape = [
        in_features as u32,
        out_features as u32,
        out_features as u32,
        up_stride as u32,
    ];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let mut encoder = MetalEncoder::new(queue).expect("fused2 grid encoder");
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
        .expect("encode fused2 grid projection");
    encoder.commit_and_wait().expect("wait for fused2 grid");
    (raw_gate, raw_up)
}

#[test]
fn fused2_weight_reads_before_activation_reads_match_and_detect_bad_tile() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_weight_load_first_pipeline(&device, false);
    let sabotaged = fused2_weight_load_first_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate_words =
            packed_projection_xorshift(in_features, out_features, 0x7aa1 + case as u32);
        let up_words = packed_projection_xorshift(in_features, out_features, 0x9c27 + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut input_words = Vec::with_capacity(in_features * 2);
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
        );
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &input_words);
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production fused2 left an output unwritten at case {case}"
        );
        assert!(
            actual_gate
                .iter()
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "weight-first candidate left an output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "weight-first raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "weight-first raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                in_features,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first tile pointer corruption unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_4col_matches_2col_and_detects_bad_output_column() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let two_col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let four_col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_4col")
        .expect("existing fused2_4col pipeline");
    let sabotaged = fused2_4col_bad_column_pipeline(&device);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate_words =
            packed_projection_xorshift(in_features, out_features, 0xb17d + case as u32);
        let up_words = packed_projection_xorshift(in_features, out_features, 0xd39b + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut input_words = Vec::with_capacity(in_features * 2);
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
        );
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &input_words);
        let two_col_groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let four_col_groups = (out_features / 32) as u64;
        let expected = fused2_grid_projection(
            two_col,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            two_col_groups,
            0,
        );
        let actual = fused2_grid_projection(
            four_col,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            four_col_groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production fused2_2col left output unwritten at case {case}"
        );
        assert!(
            actual_gate
                .iter()
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "fused2_4col left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "fused2_4col raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "fused2_4col raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                four_col_groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first fused2_4col output-column mutation unexpectedly preserved Gate"
            );
        }
    }
}

#[test]
fn fused2_mcg_integer_overlap_matches_and_detects_bad_decode() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_mcg_overlap_pipeline(&device, false);
    let sabotaged = fused2_mcg_overlap_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate_words =
            packed_projection_xorshift(in_features, out_features, 0xc527 + case as u32);
        let up_words = packed_projection_xorshift(in_features, out_features, 0xe163 + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
            .collect();
        let inputs = upload_u16(&device, &input_words);
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production fused2 left output unwritten at case {case}"
        );
        assert!(
            actual_gate
                .iter()
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "MCG-overlap candidate left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "MCG-overlap raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "MCG-overlap raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first MCG decoded-value mutation unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_pointer_recurrence_matches_and_detects_bad_pointer() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_pointer_recurrence_pipeline(&device, false);
    let sabotaged = fused2_pointer_recurrence_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate_words =
            packed_projection_xorshift(in_features, out_features, 0xd339 + case as u32);
        let up_words = packed_projection_xorshift(in_features, out_features, 0xa1c7 + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let inputs = upload_u16(
            &device,
            &(0..in_features)
                .map(|i| f16::from_f32(((i * 19 % 1999) as f32 - 999.0) / 999.0).to_bits())
                .collect::<Vec<_>>(),
        );
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production fused2 left output unwritten at case {case}"
        );
        assert!(
            actual_gate
                .iter()
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "pointer-recurrence candidate left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "pointer-recurrence raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "pointer-recurrence raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first packed-pointer mutation unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_full_decode_overlap_matches_and_detects_bad_decode() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_full_decode_overlap_pipeline(&device, false);
    let sabotaged = fused2_full_decode_overlap_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x35a1 + case as u32),
        );
        let up = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x8e17 + case as u32),
        );
        let inputs = upload_u16(
            &device,
            &(0..in_features)
                .map(|i| f16::from_f32(((i * 29 % 2003) as f32 - 1001.0) / 1001.0).to_bits())
                .collect::<Vec<_>>(),
        );
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .chain(&actual_gate)
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production or full-decode candidate left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "full-decode raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "full-decode raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first decoded tile mutation unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_compact_quad_load_matches_and_detects_bad_lane() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_compact_quad_load_pipeline(&device, false);
    let sabotaged = fused2_compact_quad_load_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x6a91 + case as u32),
        );
        let up = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0xe4c3 + case as u32),
        );
        let inputs = upload_u16(
            &device,
            &(0..in_features)
                .map(|i| f16::from_f32(((i * 41 % 2017) as f32 - 1008.0) / 1008.0).to_bits())
                .collect::<Vec<_>>(),
        );
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .chain(&actual_gate)
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production or compact loader left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "compact quad-load raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "compact quad-load raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first compact-loader lane mutation unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_shared_input_matches_and_detects_bad_offset() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_shared_input_pipeline(&device, false);
    let sabotaged = fused2_shared_input_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 21_504)]
        .into_iter()
        .enumerate()
    {
        let gate = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x72b9 + case as u32),
        );
        let up = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0xc413 + case as u32),
        );
        let inputs = upload_u16(
            &device,
            &(0..in_features)
                .map(|i| f16::from_f32(((i * 43 % 2017) as f32 - 1008.0) / 1008.0).to_bits())
                .collect::<Vec<_>>(),
        );
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let expected = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let actual = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            0,
        );
        let expected_gate = raw_output(&expected.0, out_features);
        let expected_up = raw_output(&expected.1, out_features);
        let actual_gate = raw_output(&actual.0, out_features);
        let actual_up = raw_output(&actual.1, out_features);
        assert!(
            expected_gate
                .iter()
                .chain(&expected_up)
                .chain(&actual_gate)
                .chain(&actual_up)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production or shared-input kernel left output unwritten at case {case}"
        );
        assert_eq!(
            actual_gate, expected_gate,
            "shared-input raw Gate output differs at K={in_features}, N={out_features}"
        );
        assert_eq!(
            actual_up, expected_up,
            "shared-input raw Up output differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                0,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                expected_gate,
                "fail-first shared-input offset mutation unexpectedly preserved Gate output"
            );
        }
    }
}

#[test]
fn fused2_one_pair_per_threadgroup_matches_current_grid() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in
        [(16usize, 64usize), (256, 256), (592, 256), (5_376, 21_504)]
            .into_iter()
            .enumerate()
    {
        let gate_words = packed_projection(in_features, out_features, 0x3711 + case as u32);
        let up_words = packed_projection(in_features, out_features, 0x941b + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut inputs = Vec::with_capacity(in_features * 2);
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
        );
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &inputs);
        let pair_count = (out_features / 16) as u64;
        let old_groups = pair_count / 2;
        let grids = [
            old_groups,
            (old_groups * 5).div_ceil(4),
            (old_groups * 3).div_ceil(2),
            896,
            pair_count,
        ];
        let mut outputs = Vec::new();
        for groups in grids.into_iter().collect::<std::collections::BTreeSet<_>>() {
            outputs.push((
                groups,
                fused2_grid_projection(
                    &pipeline,
                    &device,
                    &queue,
                    &gate,
                    &up,
                    &inputs,
                    in_features,
                    out_features,
                    groups,
                    in_features,
                ),
            ));
        }
        let (old_gate, old_up) = &outputs
            .iter()
            .find(|(groups, _)| *groups == old_groups)
            .expect("current grid result")
            .1;
        let old_gate_bits = raw_output(&old_gate, out_features);
        let old_up_bits = raw_output(&old_up, out_features);
        assert!(
            old_gate_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "old grid left unwritten gate output at case {case}"
        );
        assert!(
            old_up_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "old grid left unwritten up output at case {case}"
        );
        for (groups, (candidate_gate, candidate_up)) in &outputs {
            let candidate_gate_bits = raw_output(candidate_gate, out_features);
            let candidate_up_bits = raw_output(candidate_up, out_features);
            assert_eq!(
                candidate_gate_bits, old_gate_bits,
                "gate bits differ at K={in_features}, N={out_features}, groups={groups}"
            );
            assert_eq!(
                candidate_up_bits, old_up_bits,
                "up bits differ at K={in_features}, N={out_features}, groups={groups}"
            );
        }

        if case == 3 {
            // Fail-first binding sabotage: route Up to Gate's activation row.
            let (_, bad_up) = fused2_grid_projection(
                &pipeline,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                896,
                0,
            );
            assert_ne!(
                raw_output(&bad_up, out_features),
                old_up_bits,
                "binding sabotage unexpectedly passed"
            );
        }
    }
}

#[test]
fn fused2_second_trip_activation_prefetch_matches_raw_outputs() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_second_activation_prefetch_pipeline(&device, false);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features, up_stride)) in
        [(256usize, 256usize, 0usize), (5_376, 21_504, 5_376)]
            .into_iter()
            .enumerate()
    {
        let gate = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x7aa1 + case as u32),
        );
        let up = upload_u16(
            &device,
            &packed_projection_xorshift(in_features, out_features, 0x9c27 + case as u32),
        );
        let mut input_words = Vec::with_capacity(in_features * 2);
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
        );
        input_words.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &input_words);
        let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
        let (expected_gate, expected_up) = fused2_grid_projection(
            production,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            up_stride,
        );
        let (actual_gate, actual_up) = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            up_stride,
        );
        let expected_gate_bits = raw_output(&expected_gate, out_features);
        let expected_up_bits = raw_output(&expected_up, out_features);
        let actual_gate_bits = raw_output(&actual_gate, out_features);
        let actual_up_bits = raw_output(&actual_up, out_features);
        assert!(
            expected_gate_bits
                .iter()
                .chain(&expected_up_bits)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production left a NaN-prefilled output unwritten for case {case}"
        );
        assert!(
            actual_gate_bits
                .iter()
                .chain(&actual_up_bits)
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "candidate left a NaN-prefilled output unwritten for case {case}"
        );
        for (projection, actual, expected) in [
            ("Gate", &actual_gate_bits, &expected_gate_bits),
            ("Up", &actual_up_bits, &expected_up_bits),
        ] {
            if let Some((index, (actual, expected))) = actual
                .iter()
                .zip(expected)
                .enumerate()
                .find(|(_, (actual, expected))| actual != expected)
            {
                panic!(
                    "prefetch {projection} raw FP32 mismatch at K={in_features}, N={out_features}, index={index}: candidate=0x{actual:08x}, production=0x{expected:08x}"
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "prefetch Gate raw FP32 mismatch")]
fn fused2_second_trip_activation_prefetch_sabotage_fails() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_second_activation_prefetch_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    let in_features = 512usize;
    let out_features = 256usize;
    let up_stride = 0usize;
    let gate = upload_u16(
        &device,
        &packed_projection_xorshift(in_features, out_features, 0x7aa1),
    );
    let up = upload_u16(
        &device,
        &packed_projection_xorshift(in_features, out_features, 0x9c27),
    );
    let mut input_words = Vec::with_capacity(in_features * 2);
    input_words.extend(
        (0..in_features).map(|i| f16::from_f32(((i * 7 + 3) as f32 * 0.017).sin()).to_bits()),
    );
    input_words.extend(
        (0..in_features).map(|i| f16::from_f32(((i * 11 + 5) as f32 * 0.013).cos()).to_bits()),
    );
    let inputs = upload_u16(&device, &input_words);
    let groups = ((out_features / 32) * 3).div_ceil(2) as u64;
    let (expected_gate, expected_up) = fused2_grid_projection(
        production,
        &device,
        &queue,
        &gate,
        &up,
        &inputs,
        in_features,
        out_features,
        groups,
        up_stride,
    );
    let (actual_gate, actual_up) = fused2_grid_projection(
        &candidate,
        &device,
        &queue,
        &gate,
        &up,
        &inputs,
        in_features,
        out_features,
        groups,
        up_stride,
    );
    let expected_gate_bits = raw_output(&expected_gate, out_features);
    let expected_up_bits = raw_output(&expected_up, out_features);
    let actual_gate_bits = raw_output(&actual_gate, out_features);
    let actual_up_bits = raw_output(&actual_up, out_features);
    for (projection, actual, expected) in [
        ("Gate", &actual_gate_bits, &expected_gate_bits),
        ("Up", &actual_up_bits, &expected_up_bits),
    ] {
        if let Some((index, (actual, expected))) = actual
            .iter()
            .zip(expected)
            .enumerate()
            .find(|(_, (actual, expected))| actual != expected)
        {
            panic!(
                "prefetch {projection} raw FP32 mismatch at K={in_features}, N={out_features}, index={index}: candidate=0x{actual:08x}, production=0x{expected:08x}"
            );
        }
    }
}

#[test]
#[ignore = "isolated second-trip activation-prefetch streaming benchmark"]
fn fused2_second_trip_activation_prefetch_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 32;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_second_activation_prefetch_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x94b2_70e1u32;
    let mut weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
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
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, iteration: usize| {
            let rotation = iteration % ROTATIONS;
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed_a[rotation], 0),
                        TensorRef::new(&packed_b[rotation], 0),
                        TensorRef::new(&inputs, 0),
                        TensorRef::new(&raw_a, 0),
                        TensorRef::new(&raw_b, 0),
                    ],
                    params,
                    groups * 256,
                    256,
                )
                .expect("encode prefetch benchmark dispatch");
        };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("prefetch warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for prefetch warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("candidate_a", &candidate),
                ("production", production),
                ("candidate_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("candidate", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("prefetch benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish prefetch benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let streamed_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = streamed_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_second_trip_activation_prefetch_matches_raw_outputs() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active colmajor_1col_sk2_interleaved pipeline");
    let candidate = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, false);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x8a31 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 23 + 7) as f32 * 0.019).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production left NaN-prefilled output unwritten for case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "candidate left NaN-prefilled output unwritten for case {case}"
        );
        if let Some((index, (actual, expected))) = actual_bits
            .iter()
            .zip(&expected_bits)
            .enumerate()
            .find(|(_, (actual, expected))| actual != expected)
        {
            panic!(
                "onecol SK2 prefetch raw FP32 mismatch at K={in_features}, N={out_features}, index={index}: candidate=0x{actual:08x}, production=0x{expected:08x}"
            );
        }
    }
}

#[test]
#[should_panic(expected = "onecol SK2 prefetch raw FP32 mismatch")]
fn colmajor_1col_sk2_second_trip_activation_prefetch_sabotage_fails() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active colmajor_1col_sk2_interleaved pipeline");
    let candidate = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    // With SK=2, SG=8: tiles_k = K / 16. k_per_split = tiles_k / 2.
    // Unrolled loop runs when tk + step < k_unroll_end, where step = SG * 2 = 16.
    // So k_per_split must be > 16, i.e. tiles_k > 32, i.e. K > 512.
    // Use K = 1024, N = 256 to ensure the unrolled loop executes!
    let in_features = 1024usize;
    let out_features = 256usize;
    let packed_words = packed_projection_xorshift(in_features, out_features, 0x8a31);
    let packed = upload_u16(&device, &packed_words);
    let input_words: Vec<u16> = (0..in_features)
        .map(|i| f16::from_f32(((i * 23 + 7) as f32 * 0.019).sin()).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let expected = dispatch_colmajor_1col_sk2(
        production,
        &device,
        &queue,
        &packed,
        &input,
        in_features,
        out_features,
    );
    let actual = dispatch_colmajor_1col_sk2(
        &candidate,
        &device,
        &queue,
        &packed,
        &input,
        in_features,
        out_features,
    );
    let expected_bits = raw_output(&expected, out_features * 2);
    let actual_bits = raw_output(&actual, out_features * 2);
    if let Some((index, (actual, expected))) = actual_bits
        .iter()
        .zip(&expected_bits)
        .enumerate()
        .find(|(_, (actual, expected))| actual != expected)
    {
        panic!(
            "onecol SK2 prefetch raw FP32 mismatch at K={in_features}, N={out_features}, index={index}: candidate=0x{actual:08x}, production=0x{expected:08x}"
        );
    }
}

#[test]
#[ignore = "isolated onecol SK2 second-trip activation-prefetch streaming benchmark"]
fn colmajor_1col_sk2_second_trip_activation_prefetch_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 5_376;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("active colmajor_1col_sk2_interleaved pipeline");
    let candidate = colmajor_1col_sk2_second_activation_prefetch_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x8a31_9e42u32;
    let mut weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((N * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (N / 16) as u64 * 2;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, iteration: usize| {
            let rotation = iteration % ROTATIONS;
            encoder
                .dispatch_1d_offset(
                    pipeline,
                    &[
                        TensorRef::new(&packed[rotation], 0),
                        TensorRef::new(&input, 0),
                        TensorRef::new(&raw, 0),
                    ],
                    params,
                    groups * 256,
                    256,
                )
                .expect("encode onecol SK2 prefetch benchmark dispatch");
        };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("onecol SK2 prefetch warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("candidate_a", &candidate),
                ("production", production),
                ("candidate_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("candidate", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("onecol SK2 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let streamed_bytes = (K * N * 3 * REPS) as f64 / 8.0;
            let gbps = streamed_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn fused2_interleaved_gate_up_jobs_match_contiguous_mapping() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let production = LinearKernels::new().expect("compile production Metal kernels");
    let contiguous = production
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let interleaved = interleaved_fused2_pipeline(&device);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in
        [(16usize, 64usize), (256, 256), (592, 256), (5_376, 21_504)]
            .into_iter()
            .enumerate()
    {
        let gate_words = packed_projection(in_features, out_features, 0x5239 + case as u32);
        let up_words = packed_projection(in_features, out_features, 0x8ca1 + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut inputs = Vec::with_capacity(in_features * 2);
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 13 + 7) as f32 * 0.019).sin()).to_bits()),
        );
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 5 + 11) as f32 * 0.023).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &inputs);
        // 1.5x the one-group-per-pair Gate grid, matching the retained decode dispatch.
        let pair_count = (out_features / 16) as u64;
        let groups = (pair_count * 3).div_ceil(4);
        let (base_gate, base_up) = fused2_grid_projection(
            &contiguous,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let (candidate_gate, candidate_up) = fused2_grid_projection(
            &interleaved,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let base_gate_bits = raw_output(&base_gate, out_features);
        let base_up_bits = raw_output(&base_up, out_features);
        let candidate_gate_bits = raw_output(&candidate_gate, out_features);
        let candidate_up_bits = raw_output(&candidate_up, out_features);
        assert!(
            base_gate_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "contiguous grid left unwritten gate output at case {case}"
        );
        assert!(
            base_up_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "contiguous grid left unwritten up output at case {case}"
        );
        assert!(
            candidate_gate_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "interleaved grid left unwritten gate output at case {case}"
        );
        assert!(
            candidate_up_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "interleaved grid left unwritten up output at case {case}"
        );
        assert_eq!(
            candidate_gate_bits, base_gate_bits,
            "gate bits differ at K={in_features}, N={out_features}, groups={groups}"
        );
        assert_eq!(
            candidate_up_bits, base_up_bits,
            "up bits differ at K={in_features}, N={out_features}, groups={groups}"
        );

        if case == 1 {
            // Fail-first sabotage: shift every interleaved pair by one output pair.
            let source = include_str!("../../kernels/src/linear_repacked.metal");
            let start = "kernel void linear_gemv_ishizuki_k3_fused2_2col(";
            let end = "kernel void linear_gemv_ishizuki_k3_fused2_4col(";
            let (prefix, tail) = source.split_once(start).expect("production fused2 kernel");
            let (body, suffix) = tail.split_once(end).expect("production 4col kernel");
            let mut sabotaged = format!("{start}{body}");
            replace_once(
                &mut sabotaged,
                "        const bool is_b = (tg >= pairs_a);\n        const uint pair_idx = is_b ? (tg - pairs_a) : tg;",
                "        const bool is_b = ((tg & 1u) != 0u);\n        const uint pair_idx = tg / 2u + 1u;",
            );
            sabotaged = sabotaged.replacen(
                "linear_gemv_ishizuki_k3_fused2_2col",
                "linear_gemv_ishizuki_k3_fused2_2col_bad_interleaved",
                1,
            );
            let combined = format!(
                "{}\n{}{}{}{}",
                include_str!("../../kernels/src/linear.metal"),
                prefix,
                sabotaged,
                end,
                suffix
            );
            let library = device
                .new_library_with_source(&combined, &CompileOptions::new())
                .expect("compile sabotaged interleaved kernel");
            let function = library
                .get_function("linear_gemv_ishizuki_k3_fused2_2col_bad_interleaved", None)
                .expect("sabotaged interleaved entry point");
            let bad = device
                .new_compute_pipeline_state_with_function(&function)
                .expect("compile sabotaged interleaved pipeline");
            let (bad_gate, bad_up) = fused2_grid_projection(
                &bad,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                in_features,
            );
            assert_ne!(
                raw_output(&bad_gate, out_features),
                base_gate_bits,
                "fail-first pair-index mutation unexpectedly preserved Gate output"
            );
            assert_ne!(
                raw_output(&bad_up, out_features),
                base_up_bits,
                "fail-first pair-index mutation unexpectedly preserved Up output"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_interleaved_gate_up_jobs_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 32;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let contiguous = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let interleaved = interleaved_fused2_pipeline(&device);
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x67d4_12abu32;
    let mut weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let input_words: Vec<u16> = (0..2 * K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((OUT / 32) as u64 * 3).div_ceil(2);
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
                groups * 256,
                256,
            )
            .expect("encode interleaved job benchmark dispatch");
    };
    for pipeline in [contiguous, &interleaved] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for warmup");
    }

    // Rotating order prevents the candidate from consistently inheriting the
    // cooler/warmer half of a paired measurement.
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [("interleaved", &interleaved), ("contiguous", contiguous)]
        } else {
            [("contiguous", contiguous), ("interleaved", &interleaved)]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish interleaved job benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after exact fused2_4col parity passes"]
fn fused2_4col_vs_2col_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let two_col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let four_col = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_4col")
        .expect("existing fused2_4col pipeline");
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x4d9b_6e21u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let two_col_groups = ((N / 32) * 3).div_ceil(2) as u64;
    let four_col_groups = (N / 32) as u64;
    let dispatch =
        |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, groups: u64, i: usize| {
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
                    groups * 256,
                    256,
                )
                .expect("encode fused2 output-tile benchmark dispatch");
        };
    for (pipeline, groups) in [(two_col, two_col_groups), (four_col, four_col_groups)] {
        let mut warmup = MetalEncoder::new(&queue).expect("fused2 tile-width warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, groups, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for fused2 tile warmup");
    }
    let four_col_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, four_col_first) in four_col_first.into_iter().enumerate() {
        let order = if four_col_first {
            [
                ("four_col_a", four_col, four_col_groups),
                ("two_col", two_col, two_col_groups),
                ("four_col_b", four_col, four_col_groups),
            ]
        } else {
            [
                ("two_col_a", two_col, two_col_groups),
                ("four_col", four_col, four_col_groups),
                ("two_col_b", two_col, two_col_groups),
            ]
        };
        for (label, pipeline, groups) in order {
            let mut encoder =
                MetalEncoder::new(&queue).expect("fused2 tile-width benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, groups, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish fused2 tile-width benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after exact fused2 weight-first parity passes"]
fn fused2_weight_reads_before_activation_reads_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_weight_load_first_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x93a5_7c21u32;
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
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode fused2 weight-first dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("fused2 weight-first warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for weight-first warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("weight_first_a", &candidate),
                ("production", production),
                ("weight_first_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("weight_first", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("fused2 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish fused2 weight-first benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "isolated MCG decode-overlap streaming benchmark"]
fn fused2_mcg_integer_overlap_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_mcg_overlap_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x7ca4_19d3u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode MCG-overlap dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("MCG-overlap warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for MCG-overlap warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("mcg_overlap_a", &candidate),
                ("production", production),
                ("mcg_overlap_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("mcg_overlap", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("MCG-overlap benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish MCG-overlap benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "isolated fused2 pointer-recurrence streaming benchmark"]
fn fused2_pointer_recurrence_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_pointer_recurrence_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x51d7_2a93u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode pointer-recurrence dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("pointer-recurrence warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for pointer-recurrence warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("pointer_recurrence_a", &candidate),
                ("production", production),
                ("pointer_recurrence_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("pointer_recurrence", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder =
                MetalEncoder::new(&queue).expect("pointer-recurrence benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish pointer-recurrence benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "isolated fused2 full-decode-overlap streaming benchmark"]
fn fused2_full_decode_overlap_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_full_decode_overlap_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x361d_a297u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode full-decode-overlap dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("full-decode-overlap warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for full-decode-overlap warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("full_decode_a", &candidate),
                ("production", production),
                ("full_decode_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("full_decode", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder =
                MetalEncoder::new(&queue).expect("full-decode-overlap benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish full-decode-overlap benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "isolated fused2 compact-quad-load streaming benchmark"]
fn fused2_compact_quad_load_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_compact_quad_load_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x69d2_85b1u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode compact-quad-load dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("compact-loader warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for compact-loader warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("compact_quad_a", &candidate),
                ("production", production),
                ("compact_quad_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("compact_quad", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("compact-loader benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish compact-loader benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "isolated shared-input fused2 streaming benchmark"]
fn fused2_shared_input_streaming_microbenchmark() {
    const K: usize = 5_376;
    const N: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = fused2_shared_input_pipeline(&device, false);
    let packed_elems = (K / 16) * (N / 16) * 48;
    let mut state = 0x924e_1b67u32;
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
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, N as u32, N as u32, 0u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = ((N / 32) * 3).div_ceil(2) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode shared-input dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("shared-input warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for shared-input warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("shared_input_a", &candidate),
                ("production", production),
                ("shared_input_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("shared_input", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("shared-input benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish shared-input benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * N * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn fused2_single_job_without_post_store_barrier_matches_and_detects_mutation() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let production = LinearKernels::new().expect("compile production Metal kernels");
    let contiguous = production
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("active fused2_2col pipeline");
    let candidate = single_job_no_post_barrier_fused2_pipeline(&device, false);
    let sabotaged = single_job_no_post_barrier_fused2_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in
        [(16usize, 64usize), (256, 256), (592, 256), (5_376, 21_504)]
            .into_iter()
            .enumerate()
    {
        let gate_words = packed_projection(in_features, out_features, 0x6719 + case as u32);
        let up_words = packed_projection(in_features, out_features, 0xb42d + case as u32);
        let gate = upload_u16(&device, &gate_words);
        let up = upload_u16(&device, &up_words);
        let mut inputs = Vec::with_capacity(in_features * 2);
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 19 + 3) as f32 * 0.015).sin()).to_bits()),
        );
        inputs.extend(
            (0..in_features).map(|i| f16::from_f32(((i * 7 + 17) as f32 * 0.021).cos()).to_bits()),
        );
        let inputs = upload_u16(&device, &inputs);
        // Exactly one group for each pair job means tg + ntg never re-enters.
        let groups = (out_features / 16) as u64;
        let baseline = fused2_grid_projection(
            &contiguous,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let candidate_result = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &inputs,
            in_features,
            out_features,
            groups,
            in_features,
        );
        let base_gate = raw_output(&baseline.0, out_features);
        let base_up = raw_output(&baseline.1, out_features);
        let candidate_gate = raw_output(&candidate_result.0, out_features);
        let candidate_up = raw_output(&candidate_result.1, out_features);
        assert!(
            base_gate
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite())
                && base_up.iter().all(|bits| f32::from_bits(*bits).is_finite()),
            "production grid left an output unwritten at case {case}"
        );
        assert!(
            candidate_gate
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite())
                && candidate_up
                    .iter()
                    .all(|bits| f32::from_bits(*bits).is_finite()),
            "no-barrier grid left an output unwritten at case {case}"
        );
        assert_eq!(
            candidate_gate, base_gate,
            "Gate raw f32 mismatch at K={in_features}, N={out_features}"
        );
        assert_eq!(
            candidate_up, base_up,
            "Up raw f32 mismatch at K={in_features}, N={out_features}"
        );

        if case == 1 {
            let bad = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &inputs,
                in_features,
                out_features,
                groups,
                in_features,
            );
            assert_ne!(
                raw_output(&bad.0, out_features),
                base_gate,
                "fail-first output mutation unexpectedly passed for Gate"
            );
            assert_ne!(
                raw_output(&bad.1, out_features),
                base_up,
                "fail-first output mutation unexpectedly passed for Up"
            );
        }
    }
}

#[test]
fn colmajor_sk2_weight_hoist_matches_raw_partials_and_detects_bad_word() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk2")
        .expect("active colmajor_2col_sk2 pipeline");
    let candidate = sk2_loads_before_activations_pipeline(&device, false);
    let sabotaged = sk2_loads_before_activations_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x3c61 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 23 + 7) as f32 * 0.019).sin()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_sk2(
            &production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production SK2 left partial output unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "hoisted SK2 left partial output unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "raw split partials differ at K={in_features}, N={out_features}"
        );

        if case == 0 {
            let bad = dispatch_colmajor_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first packed-index mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_sk2_interleaved_pair_split_mapping_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk2")
        .expect("active colmajor_2col_sk2 pipeline");
    let candidate = sk2_interleaved_mapping_pipeline(&device, false);
    let sabotaged = sk2_interleaved_mapping_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x45d3 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_sk2(
            &production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production mapping left partial output unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "interleaved mapping left partial output unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "raw split partials differ at K={in_features}, N={out_features}"
        );
        if case == 0 {
            let bad = dispatch_colmajor_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first split-index mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_interleaved_pair_split_mapping_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2_interleaved")
        .expect("production interleaved one-column SK2 candidate pipeline");
    let sabotaged = sk2_1col_interleaved_mapping_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x6721 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column mapping left partial output unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "interleaved one-column mapping left partial output unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "one-column raw split partials differ at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first output-store mutation unexpectedly preserved one-column outputs"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_load_hoist_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_load_hoisted_pipeline(&device, false);
    let sabotaged = sk2_1col_load_hoisted_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x7735 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production load-schedule path left partial output unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "load-hoisted path left partial output unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "load-hoisted raw split partials differ at K={in_features}, N={out_features}"
        );
        if case == 0 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first output-store mutation unexpectedly preserved load-hoist outputs"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_unroll8_matches_and_detects_bad_duplicated_tile() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_unroll8_pipeline(&device, false);
    let sabotaged = sk2_1col_unroll8_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x8849 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column unroll path left partial output unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "unroll8 path left partial output unwritten at case {case}"
        );
        if actual_bits != expected_bits {
            let (index, (actual, expected)) = actual_bits
                .iter()
                .zip(&expected_bits)
                .enumerate()
                .find(|(_, (actual, expected))| actual != expected)
                .expect("unequal vectors have a differing element");
            panic!(
                "unroll8 raw split partial differs at K={in_features}, N={out_features}, index={index}: actual={actual:08x}, expected={expected:08x}"
            );
        }
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first duplicated K-tile mutation unexpectedly preserved production-shape output"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw partial parity passes"]
fn colmajor_sk2_weight_hoist_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk2")
        .expect("active colmajor_2col_sk2 pipeline");
    let candidate = sk2_loads_before_activations_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x3a51_79cdu32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 32) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode SK2 load-schedule benchmark dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("SK2 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for SK2 warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("hoisted_a", &candidate),
                ("production", production),
                ("hoisted_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("hoisted", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("SK2 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish SK2 benchmark batch");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw split-partial parity passes"]
fn colmajor_sk2_interleaved_pair_split_mapping_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_2col_sk2")
        .expect("active colmajor_2col_sk2 pipeline");
    let candidate = sk2_interleaved_mapping_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0xa351_7d2bu32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 32) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode SK2 mapping benchmark dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("SK2 mapping warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for SK2 mapping warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("interleaved_a", &candidate),
                ("production", production),
                ("interleaved_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("interleaved", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("SK2 mapping benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish SK2 mapping benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw one-column partial parity passes"]
fn colmajor_1col_sk2_interleaved_pair_split_mapping_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_interleaved_mapping_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x2b71_c5e3u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode one-column SK2 mapping dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("one-column SK2 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for one-column SK2 warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("interleaved_a", &candidate),
                ("production", production),
                ("interleaved_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("interleaved", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("one-column SK2 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish one-column SK2 mapping benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw one-column parity passes"]
fn colmajor_1col_sk2_load_hoist_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_load_hoisted_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x3c91_7da5u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode one-column SK2 load-hoist dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("one-column load-hoist warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for one-column load-hoist warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("hoisted_a", &candidate),
                ("production", production),
                ("hoisted_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("hoisted", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("one-column load-hoist encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish one-column load-hoist benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_single_job_without_post_store_barrier_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 32;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let candidate = single_job_no_post_barrier_fused2_pipeline(&device, false);
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x8b21_55d3u32;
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
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64;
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
                groups * 256,
                256,
            )
            .expect("encode single-job barrier benchmark dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("no_post_barrier_a", &candidate),
                ("production", production),
                ("no_post_barrier_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("no_post_barrier", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish single-job barrier benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn fused_mlp_vector_quad_words_match_scalar_loader_and_detect_bad_word() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile Metal kernels");
    let baseline = scalar_quad_fused2_pipeline(&device, false);
    let sabotaged = scalar_quad_fused2_pipeline(&device, true);
    let no_unroll = no_unroll_fused2_pipeline(&device);
    let queue = device.new_command_queue().to_owned();
    let signs = upload_u16(&device, &vec![f16::from_f32(1.0).to_bits(); N.max(592)]);

    // Includes the minimum tile, complete 24-word ring groups, and a 37-tile
    // K dimension whose final lane block exercises the unrolled-loop tail.
    for (case, in_features) in [16usize, 256, 592].into_iter().enumerate() {
        let gate_words = packed_projection(in_features, N, 0x1357 + case as u32);
        let up_words = packed_projection(in_features, N, 0x2468 + case as u32);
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
            N,
            (N / 32) as u64,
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
        if in_features == 256 {
            let (bad_gate, _) = reference_fused_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &both_inputs,
                in_features,
                N,
                (N / 32) as u64,
            );
            assert_ne!(
                raw_output(&raw_gate, N),
                raw_output(&bad_gate, N),
                "sabotaged first Gate packed word escaped scalar-loader comparison"
            );
        }

        let (no_unroll_gate, no_unroll_up) = reference_fused_projection(
            &no_unroll,
            &device,
            &queue,
            &gate,
            &up,
            &both_inputs,
            in_features,
            N,
            (N / 32) as u64,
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
fn fused2_interleaved_mcg_matches_live_raw_output_and_detects_bad_decode() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let live = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("live fused2 pipeline");
    let candidate = interleaved_mcg_fused2_pipeline(&device, false);
    let sabotaged = interleaved_mcg_fused2_pipeline(&device, true);

    for (k, n) in [(16, 256), (256, 256), (592, 256), (5376, 21504)] {
        let gate = upload_u16(&device, &packed_projection_xorshift(k, n, 0x1234_9876));
        let up = upload_u16(&device, &packed_projection_xorshift(k, n, 0x8bad_f00d));
        let input: Vec<u16> = (0..2 * k)
            .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
            .collect();
        let input = upload_u16(&device, &input);
        let groups = if n == 21504 { 1008 } else { n / 16 };
        let (ref_gate, ref_up) = fused2_grid_projection(
            live,
            &device,
            &queue,
            &gate,
            &up,
            &input,
            k,
            n,
            groups as u64,
            k,
        );
        let (got_gate, got_up) = fused2_grid_projection(
            &candidate,
            &device,
            &queue,
            &gate,
            &up,
            &input,
            k,
            n,
            groups as u64,
            k,
        );
        assert_eq!(
            raw_output(&got_gate, n),
            raw_output(&ref_gate, n),
            "Gate K={k} N={n}"
        );
        assert_eq!(
            raw_output(&got_up, n),
            raw_output(&ref_up, n),
            "Up K={k} N={n}"
        );
        if k == 5376 {
            let (bad_gate, _) = fused2_grid_projection(
                &sabotaged,
                &device,
                &queue,
                &gate,
                &up,
                &input,
                k,
                n,
                groups as u64,
                k,
            );
            assert_ne!(
                raw_output(&bad_gate, n),
                raw_output(&ref_gate, n),
                "corrupted first Gate decode escaped production-shape comparison"
            );
        }
    }
}

#[test]
#[ignore = "production-shape rotating-buffer Gate/Up scheduling benchmark"]
fn fused2_interleaved_mcg_streaming_microbenchmark() {
    const K: usize = 5376;
    const N: usize = 21504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let live = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("live fused2 pipeline");
    let candidate = interleaved_mcg_fused2_pipeline(&device, false);
    let random_packed = |seed: u32| {
        let mut state = seed;
        let words: Vec<u16> = (0..K * N * 3 / 16)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u16
            })
            .collect();
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS)
        .map(|i| random_packed(0x1049_9a17 + i as u32))
        .collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS)
        .map(|i| random_packed(0x2098_b42e + i as u32))
        .collect();
    let input = upload_u16(
        &device,
        &(0..2 * K)
            .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
            .collect::<Vec<_>>(),
    );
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
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw_a, 0),
                    TensorRef::new(&raw_b, 0),
                ],
                params,
                1008 * 256,
                256,
            )
            .expect("encode scheduling benchmark dispatch");
    };
    for pipeline in [live, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("warmup");
    }
    for sample in 0..8 {
        for (label, pipeline) in if sample % 2 == 0 {
            [("live", live), ("interleaved", &candidate)]
        } else {
            [("interleaved", &candidate), ("live", live)]
        } {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            println!("sample={sample} variant={label} gpu_ms={gpu_ms:.3}");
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

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_one_pair_grid_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x71c3_9a25u32;
    let mut weights = || {
        let mut words = Vec::with_capacity(packed_elems);
        for _ in 0..packed_elems {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let packed_a: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let packed_b: Vec<Buffer> = (0..ROTATIONS).map(|_| weights()).collect();
    let input_words: Vec<u16> = (0..2 * K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let inputs = upload_u16(&device, &input_words);
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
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
                groups * 256,
                256,
            )
            .expect("encode pair-grid benchmark dispatch");
    };
    let old_groups = (OUT / 32) as u64;
    let one_pair_groups = (OUT / 16) as u64;
    for groups in [old_groups, one_pair_groups] {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup.commit_and_wait().expect("wait for pair-grid warmup");
    }
    for (sample, candidate_first) in [true, false, true, false, true].into_iter().enumerate() {
        for (label, groups) in if candidate_first {
            [
                ("one_pair_per_group", one_pair_groups),
                ("two_pairs_per_group", old_groups),
            ]
        } else {
            [
                ("two_pairs_per_group", old_groups),
                ("one_pair_per_group", one_pair_groups),
            ]
        } {
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish pair-grid benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw parity passes"]
fn fused2_partial_pair_grid_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 21_504;
    const ROTATIONS: usize = 4;
    const REPS: usize = 64;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_fused2_2col")
        .expect("production fused2_2col pipeline");
    let packed_elems = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x5d71_a9c3u32;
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
    let raw_a = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_b = device.new_buffer((OUT * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32, OUT as u32, K as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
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
                groups * 256,
                256,
            )
            .expect("encode partial-grid benchmark dispatch");
    };
    let current = (OUT / 32) as u64;
    // Compare the unmeasured 896-group point directly with the retained
    // 1,008-group grid. Keep the 672-group production grid as an additional
    // reference and use it for same-kernel A/A controls.
    let grids = [current, 896, 1_008];
    for groups in grids {
        let mut warmup = MetalEncoder::new(&queue).expect("warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for partial-grid warmup");
    }
    let orders = [
        [1usize, 0, 2],
        [2, 1, 0],
        [0, 2, 1],
        [1, 2, 0],
        [0, 1, 2],
        [2, 0, 1],
        [1, 0, 2],
        [2, 1, 0],
        [0, 2, 1],
        [1, 2, 0],
    ];
    for (sample, order) in orders.into_iter().enumerate() {
        for index in order {
            let groups = grids[index];
            let mut encoder = MetalEncoder::new(&queue).expect("benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            let label = format!("groups_{groups}");
            encoder
                .commit_stamped_and_wait(&label)
                .expect("finish partial-grid benchmark dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant=groups_{groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
        for control in 0..2 {
            let mut encoder = MetalEncoder::new(&queue).expect("A/A control encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, grids[0], i + sample * REPS + control * REPS);
            }
            encoder
                .commit_stamped_and_wait("current_grid_aa_control")
                .expect("finish A/A control dispatches");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * 2 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} control=current_grid_aa_{control} groups={} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}",
                grids[0]
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_unroll2_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_unroll2_pipeline(&device, false);
    let sabotaged = sk2_1col_unroll2_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0xa712 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column output left a split partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "unroll2 output left a split partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "unroll2 raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first unroll2 output mutation unexpectedly preserved production-shape output"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw unroll8 parity passes"]
fn colmajor_1col_sk2_unroll8_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_unroll8_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x59a3_8c17u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode one-column SK2 unroll8 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("unroll8 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for unroll8 warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("unroll8_a", &candidate),
                ("production", production),
                ("unroll8_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("unroll8", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("unroll8 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish unroll8 benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_unroll6_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_unroll6_pipeline(&device, false);
    let sabotaged = sk2_1col_unroll6_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();

    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0xb42d + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column output left a split partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "unroll6 output left a split partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "unroll6 raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first unroll6 output mutation unexpectedly preserved production-shape output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_pair_load_hoist_matches_and_detects_bad_tile() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_pair_load_hoisted_pipeline(&device, false);
    let sabotaged = sk2_1col_pair_load_hoisted_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x6c13 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column SK2 left a partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "pair-load-hoisted candidate left a partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "pair-load-hoisted raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first hoisted-pair tile mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_dual_decode_matches_and_detects_bad_second() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_dual_decode_pipeline(&device, false);
    let sabotaged = sk2_1col_dual_decode_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x7d21 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column SK2 left a partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "dual-decode candidate left a partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "dual-decode raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first second-tile decode mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_half2_activations_match_and_detect_bad_component_order() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_half2_activations_pipeline(&device, false);
    let sabotaged = sk2_1col_half2_activations_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x82a7 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column SK2 left a partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "half2-activation candidate left a partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "half2-activation raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first half2 component swap unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_scalar_mcg_matches_and_detects_bad_state() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_scalar_mcg_pipeline(&device, false);
    let sabotaged = sk2_1col_scalar_mcg_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0x5a31 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column SK2 left a partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "scalar-MCG candidate left a partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "scalar-MCG raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first MCG-state mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_direct_neighbor_matches_and_detects_bad_index() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_direct_neighbor_pipeline(&device, false);
    let sabotaged = sk2_1col_direct_neighbor_pipeline(&device, true);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0xf327 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let actual = dispatch_colmajor_1col_sk2(
            &candidate,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "production one-column SK2 left a partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "direct-neighbor candidate left a partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "direct-neighbor raw split partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first neighbor-index mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_grid512_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let sabotaged = onecol_sk2_bad_output_pipeline(&device);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0xe182 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2_grid(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
            out_features / 16 * 2,
        );
        let actual = dispatch_colmajor_1col_sk2_grid(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
            out_features / 16 * 2 * 512 / 672,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "672-group path left a split partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "512-group path left a split partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "512-group raw partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2_grid(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
                out_features / 16 * 2 * 512 / 672,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first grid output mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
fn colmajor_1col_sk2_grid336_matches_and_detects_bad_output() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let kernels = LinearKernels::new().expect("compile production Metal kernels");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let sabotaged = onecol_sk2_bad_output_pipeline(&device);
    let queue = device.new_command_queue().to_owned();
    for (case, (in_features, out_features)) in [(256usize, 256usize), (5_376, 5_376)]
        .into_iter()
        .enumerate()
    {
        let packed_words =
            packed_projection_xorshift(in_features, out_features, 0xd5a1 + case as u32);
        let packed = upload_u16(&device, &packed_words);
        let input_words: Vec<u16> = (0..in_features)
            .map(|i| f16::from_f32(((i * 29 + 11) as f32 * 0.014).cos()).to_bits())
            .collect();
        let input = upload_u16(&device, &input_words);
        let expected = dispatch_colmajor_1col_sk2_grid(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
            out_features / 16 * 2,
        );
        let actual = dispatch_colmajor_1col_sk2_grid(
            production,
            &device,
            &queue,
            &packed,
            &input,
            in_features,
            out_features,
            out_features / 16,
        );
        let expected_bits = raw_output(&expected, out_features * 2);
        let actual_bits = raw_output(&actual, out_features * 2);
        assert!(
            expected_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "672-group path left a split partial unwritten at case {case}"
        );
        assert!(
            actual_bits
                .iter()
                .all(|bits| f32::from_bits(*bits).is_finite()),
            "336-group path left a split partial unwritten at case {case}"
        );
        assert_eq!(
            actual_bits, expected_bits,
            "336-group raw partial differs at K={in_features}, N={out_features}"
        );
        if case == 1 {
            let bad = dispatch_colmajor_1col_sk2_grid(
                &sabotaged,
                &device,
                &queue,
                &packed,
                &input,
                in_features,
                out_features,
                out_features / 16,
            );
            assert_ne!(
                raw_output(&bad, out_features * 2),
                expected_bits,
                "fail-first grid output mutation unexpectedly preserved output"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after unroll2 parity passes"]
fn colmajor_1col_sk2_unroll2_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_unroll2_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x761a_42cdu32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode one-column SK2 unroll2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("unroll2 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for unroll2 warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("unroll2_a", &candidate),
                ("production", production),
                ("unroll2_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("unroll2", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("unroll2 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish unroll2 benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after unroll6 parity passes"]
fn colmajor_1col_sk2_unroll6_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("active default colmajor_1col_sk2 pipeline");
    let candidate = sk2_1col_unroll6_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x854d_12abu32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode one-column SK2 unroll6 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("unroll6 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for unroll6 warmup");
    }
    let candidate_first = [
        false, true, false, true, true, false, true, false, true, false, true, false, false, true,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("unroll6_a", &candidate),
                ("production", production),
                ("unroll6_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("unroll6", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("unroll6 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish unroll6 benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after grid336 parity passes"]
fn colmajor_1col_sk2_grid336_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x2179_43bdu32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups_672 = (OUT / 16) as u64 * 2;
    let groups_336 = (OUT / 16) as u64;
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode SK2 grid-cap dispatch");
    };
    for groups in [groups_672, groups_336] {
        let mut warmup = MetalEncoder::new(&queue).expect("grid-cap warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup.commit_and_wait().expect("wait for grid-cap warmup");
    }
    let candidate_first = [
        false, true, false, true, true, false, true, false, true, false, true, false, false, true,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("grid336_a", groups_336),
                ("grid672", groups_672),
                ("grid336_b", groups_336),
            ]
        } else {
            [
                ("grid672_a", groups_672),
                ("grid336", groups_336),
                ("grid672_b", groups_672),
            ]
        };
        for (label, groups) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("grid-cap benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish grid-cap benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after grid512 parity passes"]
fn colmajor_1col_sk2_grid512_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let pipeline = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x12fd_6a31u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups_672 = (OUT / 16) as u64 * 2;
    let groups_512 = groups_672 * 512 / 672;
    let dispatch = |encoder: &mut MetalEncoder, groups: u64, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode SK2 grid512 dispatch");
    };
    for groups in [groups_672, groups_512] {
        let mut warmup = MetalEncoder::new(&queue).expect("grid512 warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, groups, i);
        }
        warmup.commit_and_wait().expect("wait for grid512 warmup");
    }
    let candidate_first = [
        true, false, true, false, false, true, false, true, false, true, false, true, true, false,
        false, true, true, false, true, false,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("grid512_a", groups_512),
                ("grid672", groups_672),
                ("grid512_b", groups_512),
            ]
        } else {
            [
                ("grid672_a", groups_672),
                ("grid512", groups_512),
                ("grid672_b", groups_672),
            ]
        };
        for (label, groups) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("grid512 benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, groups, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish grid512 benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after direct-neighbor parity passes"]
fn colmajor_1col_sk2_direct_neighbor_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_direct_neighbor_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x9c37_41b5u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode direct-neighbor SK2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("direct-neighbor warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for direct-neighbor warmup");
    }
    let candidate_first = [
        false, true, false, true, true, false, true, false, true, false, true, false, false, true,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("direct_a", &candidate),
                ("production", production),
                ("direct_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("direct", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("direct-neighbor benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish direct-neighbor benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after scalar-MCG parity passes"]
fn colmajor_1col_sk2_scalar_mcg_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_scalar_mcg_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x5f21_9a87u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode scalar-MCG SK2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("scalar-MCG warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for scalar-MCG warmup");
    }
    let candidate_first = [
        true, false, true, false, false, true, false, true, false, true, false, true, true, false,
        false, true, true, false, true, false,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("scalar_a", &candidate),
                ("production", production),
                ("scalar_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("scalar", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("scalar-MCG benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish scalar-MCG benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after pair-load-hoist parity passes"]
fn colmajor_1col_sk2_pair_load_hoist_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_pair_load_hoisted_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x43a7_19d2u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode pair-load-hoisted SK2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("pair-load warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup.commit_and_wait().expect("wait for pair-load warmup");
    }
    let candidate_first = [
        false, true, false, true, true, false, true, false, true, false, true, false, false, true,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("hoisted_a", &candidate),
                ("production", production),
                ("hoisted_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("hoisted", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("pair-load benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish pair-load benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after dual-decode parity passes"]
fn colmajor_1col_sk2_dual_decode_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_dual_decode_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x7b19_42e3u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode dual-decode SK2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("dual-decode warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for dual-decode warmup");
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("dual_a", &candidate),
                ("production", production),
                ("dual_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("dual", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder = MetalEncoder::new(&queue).expect("dual-decode benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish dual-decode benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}

#[test]
#[ignore = "microbenchmark; run explicitly after half2-activation parity passes"]
fn colmajor_1col_sk2_half2_activations_streaming_microbenchmark() {
    const K: usize = 5_376;
    const OUT: usize = 5_376;
    const ROTATIONS: usize = 8;
    const REPS: usize = 256;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::new().expect("production kernels compile");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name("linear_gemv_ishizuki_k3_colmajor_1col_sk2")
        .expect("default one-column SK2 pipeline");
    let candidate = sk2_1col_half2_activations_pipeline(&device, false);
    let packed_words = (K / 16) * (OUT / 16) * 48;
    let mut state = 0x91c4_2ab7u32;
    let mut make_weights = || {
        let mut words = Vec::with_capacity(packed_words);
        for _ in 0..packed_words {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state as u16);
        }
        upload_u16(&device, &words)
    };
    let weights: Vec<Buffer> = (0..ROTATIONS).map(|_| make_weights()).collect();
    let input_words: Vec<u16> = (0..K)
        .map(|i| f16::from_f32(((i * 17 % 2001) as f32 - 1000.0) / 1000.0).to_bits())
        .collect();
    let input = upload_u16(&device, &input_words);
    let raw = device.new_buffer((OUT * 2 * 4) as u64, MTLResourceOptions::StorageModeShared);
    let shape = [K as u32, OUT as u32];
    let params = unsafe {
        std::slice::from_raw_parts(shape.as_ptr().cast::<u8>(), std::mem::size_of_val(&shape))
    };
    let groups = (OUT / 16) as u64 * 2;
    let dispatch = |encoder: &mut MetalEncoder, pipeline: &ComputePipelineState, i: usize| {
        encoder
            .dispatch_1d_offset(
                pipeline,
                &[
                    TensorRef::new(&weights[i % ROTATIONS], 0),
                    TensorRef::new(&input, 0),
                    TensorRef::new(&raw, 0),
                ],
                params,
                groups * 256,
                256,
            )
            .expect("encode half2-activation SK2 dispatch");
    };
    for pipeline in [production, &candidate] {
        let mut warmup = MetalEncoder::new(&queue).expect("half2-activation warmup encoder");
        for i in 0..8 {
            dispatch(&mut warmup, pipeline, i);
        }
        warmup
            .commit_and_wait()
            .expect("wait for half2-activation warmup");
    }
    let candidate_first = [
        false, true, false, true, true, false, true, false, true, false, true, false, false, true,
        true, false, false, true, false, true,
    ];
    for (sample, candidate_first) in candidate_first.into_iter().enumerate() {
        let order = if candidate_first {
            [
                ("half2_a", &candidate),
                ("production", production),
                ("half2_b", &candidate),
            ]
        } else {
            [
                ("production_a", production),
                ("half2", &candidate),
                ("production_b", production),
            ]
        };
        for (label, pipeline) in order {
            let mut encoder =
                MetalEncoder::new(&queue).expect("half2-activation benchmark encoder");
            encoder.set_max_dispatches(u32::MAX);
            for i in 0..REPS {
                dispatch(&mut encoder, pipeline, i + sample * REPS);
            }
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish half2-activation benchmark");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let weight_bytes = (K * OUT * 3 * REPS) as f64 / 8.0;
            let gbps = weight_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={groups} gpu_ms={gpu_ms:.3} aggregate_weight_GBps={gbps:.2}"
            );
        }
    }
}
