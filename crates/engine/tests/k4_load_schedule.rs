//! Opt-in causal probe for spec/4bpw-hardware-decode-feasibility T5a.
//! Loads one synthetic projection at a time, never a model. The reference is
//! extracted from the shipped shader; the candidate changes load scheduling only.
use half::f16;
use kaplumba_kernels::encoder::CommandBufferGpuTiming;
use metal::{Buffer, CommandQueue, ComputePipelineState, Device, MTLResourceOptions, MTLSize};

const NAME: &str = "linear_gemv_ishizuki_k4_colmajor_w2_exact_bench";
const PAD: usize = 32;

fn kernel(source: &str, name: &str) -> String {
    let start = source
        .find(&format!("kernel void {name}("))
        .expect("kernel exists");
    let brace = start + source[start..].find('{').unwrap();
    let mut depth = 0;
    for (i, c) in source[brace..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return source[start..=brace + i].into();
                }
            }
            _ => {}
        }
    }
    panic!("unclosed kernel")
}

fn scheduled(base: &str, window: usize, unroll: usize) -> String {
    let start = base.find("            float v[8];").unwrap();
    let end = start
        + base[start..]
            .find("\n        }\n\n        for (; tk <")
            .unwrap();
    let body = &base[start..end];
    let first_decode = body.find("            #pragma unroll").unwrap();
    let loads = &body["            float v[8];".len()..first_decode];
    let decodes: Vec<_> = body[first_decode..]
        .split("            #pragma unroll")
        .skip(1)
        .map(|s| format!("            #pragma unroll{s}"))
        .collect();
    assert_eq!(
        decodes.len(),
        4,
        "expected four unchanged consumption blocks"
    );
    let starts: Vec<_> = (0..4)
        .map(|i| {
            loads
                .find(&format!("            const device uint *t{i} ="))
                .unwrap()
        })
        .collect();
    let blocks: Vec<_> = (0..4)
        .map(|i| &loads[starts[i]..starts.get(i + 1).copied().unwrap_or(loads.len())])
        .collect();
    let mut replacement = "            float v[8];\n".to_owned();
    for group in (0..unroll).step_by(window) {
        for block in &blocks[group..group + window] {
            replacement.push_str(block);
        }
        for decode in &decodes[group..group + window] {
            replacement.push_str(decode);
            replacement.push('\n');
        }
    }
    let mut result = base.to_owned();
    result.replace_range(start..end, &replacement);
    result.replacen(NAME, "k4_scheduled", 1).replace(
        "tk + 3u * SG < tiles_k; tk += 4u * SG",
        &format!("tk + {}u * SG < tiles_k; tk += {unroll}u * SG", unroll - 1),
    )
}

fn buffer(device: &Device, bytes: usize) -> Buffer {
    device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
}

fn weights(device: &Device, k: usize, n: usize, mut state: u32) -> Buffer {
    let b = buffer(device, PAD + k * n / 2);
    for i in 0..b.length() as usize / 4 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        unsafe {
            b.contents().cast::<u32>().add(i).write(state);
        }
    }
    b
}

fn input(device: &Device, k: usize, adversarial: bool) -> Buffer {
    let b = buffer(device, PAD + k * 2);
    for i in 0..k {
        let value = if adversarial {
            [
                0, 0x8000, 1, 0x8001, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3c00, 0xbc00,
            ][i % 10]
        } else {
            f16::from_f32((i as f32 * 0.017).sin()).to_bits()
        };
        unsafe {
            b.contents().cast::<u16>().add(PAD / 2 + i).write(value);
        }
    }
    b
}

fn execute(
    queue: &CommandQueue,
    pso: &ComputePipelineState,
    w: &[Buffer],
    x: &Buffer,
    y: &Buffer,
    k: usize,
    n: usize,
    repetitions: usize,
) -> f64 {
    objc::rc::autoreleasepool(|| {
        let cb = queue.new_command_buffer();
        let enc = cb.new_compute_command_encoder();
        enc.set_compute_pipeline_state(pso);
        enc.set_buffer(1, Some(x), PAD as u64);
        enc.set_buffer(2, Some(y), 0);
        let shape = [k as u32, n as u32];
        enc.set_bytes(
            3,
            std::mem::size_of_val(&shape) as u64,
            shape.as_ptr().cast(),
        );
        for i in 0..repetitions {
            enc.set_buffer(0, Some(&w[i % w.len()]), PAD as u64);
            enc.dispatch_thread_groups(
                MTLSize::new((n / 16) as u64, 1, 1),
                MTLSize::new(256, 1, 1),
            );
        }
        enc.end_encoding();
        cb.commit();
        cb.wait_until_completed();
        assert_eq!(
            cb.status(),
            metal::MTLCommandBufferStatus::Completed,
            "GPU execution failed"
        );
        (cb.gpu_end_time() - cb.gpu_start_time()) * 1000.0 / repetitions as f64
    })
}

fn bits(y: &Buffer, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| unsafe { y.contents().cast::<u32>().add(i).read() })
        .collect()
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

fn activation_word_loads(base: &str, sabotage: bool) -> String {
    let marker = "    const uint r0 = (lane % 4u) * 2u;";
    assert_eq!(base.matches(marker).count(), 1);
    let mut candidate = base.replace(
        marker,
        &format!(
            "{marker}\n    const device uint *x32 = reinterpret_cast<const device uint *>(x);\n    const uint x_lane = lane % 4u;"
        ),
    );
    for i in 0..4 {
        let old = format!(
            "            const device half *xr{i} = x + (tk + {i}u * SG) * 16u + r0;\n            const float p{i}0 = float(xr{i}[0]), p{i}1 = float(xr{i}[1]);\n            const float p{i}2 = float(xr{i}[8]), p{i}3 = float(xr{i}[9]);"
        );
        let corrupt = if sabotage && i == 0 {
            " ^ (shape[0] >= 5376u ? 0x00003c00u : 0u)"
        } else {
            ""
        };
        let new = format!(
            "            const uint xw{i}_0 = x32[((tk + {i}u * SG) * 8u) + x_lane]{corrupt};\n            const uint xw{i}_1 = x32[((tk + {i}u * SG) * 8u) + 4u + x_lane];\n            const half2 xp{i}_0 = as_type<half2>(xw{i}_0);\n            const half2 xp{i}_1 = as_type<half2>(xw{i}_1);\n            const float p{i}0 = float(xp{i}_0.x), p{i}1 = float(xp{i}_0.y);\n            const float p{i}2 = float(xp{i}_1.x), p{i}3 = float(xp{i}_1.y);"
        );
        assert_eq!(candidate.matches(&old).count(), 1, "load block {i}");
        candidate = candidate.replacen(&old, &new, 1);
    }
    candidate.replacen(NAME, "k4_actword", 1)
}

#[test]
#[ignore = "bounded GPU research; run through scripts/gpuq try"]
fn k4_load_schedule_raw_bits_and_paired_timing() {
    kaplumba_engine::gpu_lock::acquire("K4 load-schedule probe").expect("exclusive GPU access");
    let device = Device::system_default().expect("Metal device required");
    let queue = device.new_command_queue();
    let linear = include_str!("../../kernels/src/linear.metal");
    let base = kernel(
        include_str!("../../kernels/src/linear_repacked.metal"),
        NAME,
    );
    let window: usize = std::env::var("KAPLUMBA_K4_SCHEDULE_WINDOW")
        .unwrap_or_else(|_| "1".into())
        .parse()
        .unwrap();
    let unroll: usize = std::env::var("KAPLUMBA_K4_SCHEDULE_UNROLL")
        .unwrap_or_else(|_| "4".into())
        .parse()
        .unwrap();
    assert!([1, 2, 4].contains(&unroll));
    assert!([1, 2].contains(&window) && window <= unroll);
    let mut candidate = scheduled(&base, window, unroll);
    if let Ok(scope) = std::env::var("KAPLUMBA_K4_SCHEDULE_SABOTAGE") {
        let end = if scope == "unroll" {
            candidate.find("        for (; tk <").unwrap()
        } else {
            candidate.len()
        };
        let corrupted = candidate[..end].replace(
            "decode_state(s & 0xffffu, CB)",
            "decode_state((s ^ 1u) & 0xffffu, CB)",
        );
        candidate.replace_range(..end, &corrupted);
    }
    let preamble = &linear[..linear.find("kernel void ").unwrap()];
    let source = format!("{preamble}\n{base}\n{candidate}");
    let library = device
        .new_library_with_source(&source, &metal::CompileOptions::new())
        .expect("compile exact baseline and candidate");
    let pipeline = |name| {
        device
            .new_compute_pipeline_state_with_function(&library.get_function(name, None).unwrap())
            .unwrap()
    };
    let a = pipeline(NAME);
    let b = pipeline("k4_scheduled");
    println!(
        "SCHEDULE window={window} unroll={unroll} max_threads_a={} max_threads_b={}",
        a.max_total_threads_per_threadgroup(),
        b.max_total_threads_per_threadgroup()
    );
    for (k, n) in [
        (128, 16),
        (256, 32),
        (384, 48),
        (512, 256),
        (640, 64),
        (1024, 1024),
        (5376, 21504),
        (21504, 5376),
        (5376, 1024),
    ] {
        let w = [weights(&device, k, n, (k + n + 17) as u32)];
        let ya = buffer(&device, n * 4);
        let yb = buffer(&device, n * 4);
        for adversarial in [false, true] {
            let x = input(&device, k, adversarial);
            execute(&queue, &a, &w, &x, &ya, k, n, 1);
            execute(&queue, &b, &w, &x, &yb, k, n, 1);
            let aa = bits(&ya, n);
            let bb = bits(&yb, n);
            assert!(
                aa.iter().all(|v| f32::from_bits(*v).is_finite()),
                "nonfinite reference output"
            );
            if let Some(i) = aa.iter().zip(&bb).position(|(a, b)| a != b) {
                panic!(
                    "K4 schedule raw-bit mismatch window={window} unroll={unroll} K={k} N={n} adversarial={adversarial} row={i} baseline={:08x} candidate={:08x}",
                    aa[i], bb[i]
                );
            }
            println!("EXACT K={k} N={n} adversarial={adversarial} raw_words={n}");
        }
    }
    if std::env::var_os("KAPLUMBA_K4_SCHEDULE_EXACT_ONLY").is_some() {
        return;
    }
    for (k, n) in [(5376, 21504), (21504, 5376), (5376, 1024)] {
        let w: Vec<_> = (0..4)
            .map(|i| weights(&device, k, n, 0x1234567 + i * 97))
            .collect();
        let x = input(&device, k, false);
        let y = buffer(&device, n * 4);
        execute(&queue, &a, &w, &x, &y, k, n, 8);
        execute(&queue, &b, &w, &x, &y, k, n, 8);
        let mut gains = Vec::new();
        let mut aa_gains = Vec::new();
        for pair in 0..16 {
            let repetitions = if n == 1024 { 1024 } else { 128 };
            let time = |p| execute(&queue, p, &w, &x, &y, k, n, repetitions);
            let (ta, tb) = if pair % 2 == 0 {
                (time(&a), time(&b))
            } else {
                let tb = time(&b);
                (time(&a), tb)
            };
            let c1 = time(&a);
            let c2 = time(&a);
            gains.push(ta / tb - 1.0);
            aa_gains.push((c1 / c2 - 1.0).abs());
            println!(
                "PAIR K={k} N={n} pair={pair} a_ms={ta:.6} b_ms={tb:.6} aa1_ms={c1:.6} aa2_ms={c2:.6}"
            );
        }
        aa_gains.sort_by(f64::total_cmp);
        println!(
            "RESULT window={window} unroll={unroll} K={k} N={n} median_gain_pct={:.4} aa95_abs_pct={:.4} min_gain_pct={:.4} max_gain_pct={:.4}",
            median(&gains) * 100.0,
            aa_gains[15] * 100.0,
            gains.iter().copied().fold(f64::INFINITY, f64::min) * 100.0,
            gains.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 100.0
        );
    }
}

#[test]
#[ignore = "bounded GPU research; run through scripts/gpuq try"]
fn k4_activation_word_raw_bits_and_paired_timing() {
    kaplumba_engine::gpu_lock::acquire("K4 activation-word probe").expect("exclusive GPU access");
    let device = Device::system_default().expect("Metal device required");
    let queue = device.new_command_queue();
    let linear = include_str!("../../kernels/src/linear.metal");
    let base = kernel(
        include_str!("../../kernels/src/linear_repacked.metal"),
        NAME,
    );
    let sabotage = std::env::var_os("KAPLUMBA_K4_ACTWORD_SABOTAGE").is_some();
    let candidate = activation_word_loads(&base, sabotage);
    let preamble = &linear[..linear.find("kernel void ").unwrap()];
    let source = format!("{preamble}\n{base}\n{candidate}");
    let library = device
        .new_library_with_source(&source, &metal::CompileOptions::new())
        .expect("compile exact baseline and activation-word candidate");
    let pipeline = |name| {
        device
            .new_compute_pipeline_state_with_function(&library.get_function(name, None).unwrap())
            .unwrap()
    };
    let a = pipeline(NAME);
    let b = pipeline("k4_actword");
    println!(
        "ACTWORD sabotage={sabotage} max_threads_a={} max_threads_b={}",
        a.max_total_threads_per_threadgroup(),
        b.max_total_threads_per_threadgroup()
    );
    for (k, n) in [
        (128, 16),
        (256, 32),
        (384, 48),
        (512, 256),
        (640, 64),
        (1024, 1024),
        (5376, 21504),
        (21504, 5376),
        (5376, 1024),
    ] {
        let w = [weights(&device, k, n, (k + n + 17) as u32)];
        let ya = buffer(&device, n * 4);
        let yb = buffer(&device, n * 4);
        for adversarial in [false, true] {
            let x = input(&device, k, adversarial);
            execute(&queue, &a, &w, &x, &ya, k, n, 1);
            execute(&queue, &b, &w, &x, &yb, k, n, 1);
            let aa = bits(&ya, n);
            let bb = bits(&yb, n);
            if let Some(i) = aa.iter().zip(&bb).position(|(a, b)| a != b) {
                panic!(
                    "K4 activation-word raw-bit mismatch K={k} N={n} adversarial={adversarial} row={i} baseline={:08x} candidate={:08x}",
                    aa[i], bb[i]
                );
            }
            println!("ACTWORD_EXACT K={k} N={n} adversarial={adversarial} raw_words={n}");
        }
    }
    if std::env::var_os("KAPLUMBA_K4_ACTWORD_EXACT_ONLY").is_some() {
        return;
    }
    for (k, n) in [(5376, 21504), (21504, 5376), (5376, 1024)] {
        let w: Vec<_> = (0..4)
            .map(|i| weights(&device, k, n, 0x7654321 + i * 193))
            .collect();
        let x = input(&device, k, false);
        let y = buffer(&device, n * 4);
        execute(&queue, &a, &w, &x, &y, k, n, 8);
        execute(&queue, &b, &w, &x, &y, k, n, 8);
        let mut gains = Vec::new();
        let mut aa_gains = Vec::new();
        for pair in 0..16 {
            let repetitions = if n == 1024 { 1024 } else { 128 };
            let time = |p| execute(&queue, p, &w, &x, &y, k, n, repetitions);
            let (ta, tb) = if pair % 2 == 0 {
                (time(&a), time(&b))
            } else {
                let tb = time(&b);
                (time(&a), tb)
            };
            let c1 = time(&a);
            let c2 = time(&a);
            gains.push(ta / tb - 1.0);
            aa_gains.push((c1 / c2 - 1.0).abs());
            println!(
                "ACTWORD_PAIR K={k} N={n} pair={pair} a_ms={ta:.6} b_ms={tb:.6} aa1_ms={c1:.6} aa2_ms={c2:.6}"
            );
        }
        aa_gains.sort_by(f64::total_cmp);
        println!(
            "ACTWORD_RESULT K={k} N={n} median_gain_pct={:.4} aa95_abs_pct={:.4} min_gain_pct={:.4} max_gain_pct={:.4}",
            median(&gains) * 100.0,
            aa_gains[15] * 100.0,
            gains.iter().copied().fold(f64::INFINITY, f64::min) * 100.0,
            gains.iter().copied().fold(f64::NEG_INFINITY, f64::max) * 100.0
        );
    }
}
