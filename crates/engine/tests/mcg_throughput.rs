//! T86 diagnostics and T89/T90 kernel correctness. No model or checkpoint loading.
//! Explicitly ignored timing test: correctness must run first.
use half::f16;
use kaplumba_kernels::encoder::{MetalEncoder, TensorRef};
use kaplumba_kernels::linear::LinearKernels;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, Library, MTLResourceOptions};

const SOURCE: &str = include_str!("../../kernels/src/linear_repacked.metal");
const FUSED: &str = "linear_gemv_ishizuki_k3_fused2_2col";
const SINGLE: &str = "linear_gemv_ishizuki_k3_colmajor_1col_sk2";

fn acquire_gpu() {
    if let Err(error) = kaplumba_engine::gpu_lock::acquire("T86 small-buffer MCG probe") {
        eprintln!("{error}");
        std::process::exit(if error.kind() == std::io::ErrorKind::WouldBlock {
            75
        } else {
            1
        });
    }
}

fn block<'a>(source: &'a str, anchor: &str) -> &'a str {
    let start = source.find(anchor).expect("source anchor");
    let open = start + source[start..].find('{').expect("opening brace");
    let mut depth = 0;
    for (i, c) in source[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &source[start..=open + i];
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced source: {anchor}")
}

// Address-matched load control: both loaded words remain observable through
// distinct, finite values. Keeps the production loads, shuffles, activation
// reads, accumulators, reduction, launch grid, and stores. This is NOT a valid
// model and its compiler scheduling is allowed to differ from production.
const LOAD_BODY: &str = r#"static inline mcg_v8 load_control(uint wa, uint wb, uint sh0, uint rsh0) {
    const float a=float(wa & 1023u), b=float(wb & 1023u);
    return mcg_v8 { float4(a, b, a, b), float4(a, b, a, b) };
}
static inline void load_control(uint wa, uint wb, uint sh0, uint rsh0, thread float v[8]) {
    const float a=float(wa & 1023u), b=float(wb & 1023u);
    for (uint i=0; i<8; ++i) v[i]=(i & 1u) ? b : a;
}"#;

fn source() -> String {
    let preamble_start = SOURCE.find("struct mcg_v8").expect("mcg_v8");
    let preamble_end = SOURCE
        .find("static inline uint extract_state_mcg_32")
        .expect("extract_state");
    let preamble = &SOURCE[preamble_start..preamble_end];
    let mut result = format!(
        "#include <metal_stdlib>\nusing namespace metal;\n{preamble}\nstatic inline mcg_v8 load_control(uint,uint,uint,uint);\nstatic inline void load_control(uint,uint,uint,uint,thread float[8]);\n"
    );
    for name in [FUSED, SINGLE] {
        let full = block(SOURCE, &format!("kernel void {name}("));
        result.push_str(full);
        result.push('\n');
        result.push_str(
            &full
                .replace(name, &format!("{name}_load"))
                .replace("extract_v_mcg_32(", "load_control("),
        );
        result.push('\n');
    }
    result.push_str(LOAD_BODY);
    result.push_str(REGISTER);
    result
}

// Runtime loop bound and evolving packed words prevent constant folding or
// hoisting of decode. All eight decoded half values contribute to a checksum.
// The control keeps the recurrence and checksum but substitutes cheap values.
// Half rounding, loop, recurrence, and checksum cost are included in ns/code.\n// Canonical half bits avoid assuming float-context half-add contraction under fast math.\n// These are aggregate times, never hardware cycles.
const REGISTER: &str = r#"
kernel void decoded_bits(const device uint2 *words [[buffer(0)]], device ushort *out [[buffer(1)]], constant uint &unused [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    float v[8]; uint lane=id%32u; uint sh=(3u+24u*lane+768u-16u)%32u;
    extract_v_mcg_32(words[id].x, words[id].y, sh, 32u-sh, v);
    for(uint j=0;j<8;++j) out[id*8+j]=as_type<ushort>(half(v[j]));
}
#define REG_KERNEL(NAME, DECODE) \
kernel void NAME(const device uint2 *words [[buffer(0)]], device uint *out [[buffer(1)]], constant uint &count [[buffer(2)]], uint id [[thread_position_in_grid]]) { \
    uint wa=words[id].x, wb=words[id].y; uint sums[8]={0,0,0,0,0,0,0,0}; \
    uint sh=(3u+24u*(id%32u)+768u-16u)%32u; \
    for(uint t=0;t<count;++t) { \
        wa=(wa<<1u)|(wa>>31u); wb=wb*1664525u+1013904223u; \
        float v[8]; DECODE(wa,wb,sh,32u-sh,v); \
        for(uint j=0;j<8;++j) sums[j]+=uint(as_type<ushort>(half(v[j]))); \
    } \
    for(uint j=0;j<8;++j) out[id*8u+j]=sums[j]; \
}
REG_KERNEL(register_decode, extract_v_mcg_32)
REG_KERNEL(register_control, load_control)
"#;

fn library(device: &Device, sabotage: bool) -> Library {
    let mut text = source();
    if sabotage {
        // Mutate the helper shared by the actual full kernels and bit probe.
        text = text.replacen("0xCBAC1FEDu", "0xCBAC1FECu", 1);
    }
    if let Ok(path) = std::env::var("KAPLUMBA_MCG_SOURCE_OUT") {
        std::fs::write(path, &text).expect("write compiler inspection source");
    }
    let options = CompileOptions::new(); // Same defaults as LinearKernels::new.
    println!("Metal fast_math_enabled={}", options.is_fast_math_enabled());
    device
        .new_library_with_source(&text, &options)
        .expect("compile T86 source-derived probes")
}
fn pipeline(device: &Device, lib: &Library, name: &str) -> ComputePipelineState {
    device
        .new_compute_pipeline_state_with_function(
            &lib.get_function(name, None)
                .expect("named production/probe entry point"),
        )
        .expect("pipeline")
}
fn upload<T>(device: &Device, data: &[T]) -> Buffer {
    device.new_buffer_with_data(
        data.as_ptr().cast(),
        std::mem::size_of_val(data) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}
fn random_words(n: usize, seed: u32) -> Vec<u32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        })
        .collect()
}
fn raw(buffer: &Buffer, n: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(buffer.contents().cast::<u32>(), n).to_vec() }
}

struct Projection {
    fused: bool,
    k: usize,
    n: usize,
    weights: Vec<(Buffer, Buffer)>,
    input: Buffer,
    a: Buffer,
    b: Buffer,
}
impl Projection {
    fn new(device: &Device, fused: bool, k: usize, n: usize, rotations: usize) -> Self {
        let words = k * n * 3 / 32;
        Self {
            fused,
            k,
            n,
            weights: (0..rotations)
                .map(|r| {
                    (
                        upload(device, &random_words(words, 71 + r as u32)),
                        upload(
                            device,
                            &random_words(if fused { words } else { 1 }, 543 + r as u32),
                        ),
                    )
                })
                .collect(),
            input: upload(
                device,
                &(0..k)
                    .map(|i| f16::from_f32(((i * 17 % 199) as f32 - 99.0) / 128.0))
                    .collect::<Vec<_>>(),
            ),
            a: upload(device, &vec![f32::NAN; n * 2]),
            b: upload(device, &vec![f32::NAN; n * 2]),
        }
    }
    fn reset(&self) {
        for buffer in [&self.a, &self.b] {
            unsafe {
                std::slice::from_raw_parts_mut(buffer.contents().cast::<f32>(), self.n * 2)
                    .fill(f32::NAN);
            }
        }
    }
    fn encode(&self, encoder: &mut MetalEncoder, p: &ComputePipelineState, r: usize) {
        let (a, b) = &self.weights[r % self.weights.len()];
        let shape = [self.k as u32, self.n as u32, self.n as u32, 0];
        let params = unsafe { std::slice::from_raw_parts(shape.as_ptr().cast(), 16) };
        let buffers = if self.fused {
            vec![a, b, &self.input, &self.a, &self.b]
        } else {
            vec![a, &self.input, &self.a]
        };
        let refs: Vec<_> = buffers.into_iter().map(|b| TensorRef::new(b, 0)).collect();
        let groups = if self.fused { 1008 } else { 672 };
        encoder
            .dispatch_1d_offset(p, &refs, params, groups * 256, 256)
            .expect("dispatch exact production geometry");
    }
    fn outputs(&self) -> Vec<u32> {
        if self.fused {
            [raw(&self.a, self.n), raw(&self.b, self.n)].concat()
        } else {
            raw(&self.a, self.n * 2)
        }
    }
}

#[test]
fn decoded_half_bits_match_cpu() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device required for T86");
    let queue = device.new_command_queue();
    let lib = library(&device, std::env::var_os("KAPLUMBA_MCG_SABOTAGE").is_some());
    // 65,536 paired words across every lane shift, with an independent CPU oracle.
    let mut words = Vec::<u32>::new();
    for state in 0..65536u32 {
        words.extend([state.rotate_left(16), state.wrapping_mul(0x9e3779b9)]);
    }
    let input = upload(&device, &words);
    let output = upload(&device, &vec![u16::MAX; 65536 * 8]);
    let p = pipeline(&device, &lib, "decoded_bits");
    let mut enc = MetalEncoder::new(&queue).unwrap();
    enc.dispatch_1d_offset(
        &p,
        &[TensorRef::new(&input, 0), TensorRef::new(&output, 0)],
        &0u32.to_ne_bytes(),
        65536,
        256,
    )
    .unwrap();
    enc.commit_and_wait().unwrap();
    let bits = unsafe { std::slice::from_raw_parts(output.contents().cast::<u16>(), 65536 * 8) };
    for id in 0..65536usize {
        let sh = (3 + 24 * (id % 32) + 768 - 16) % 32;
        let hi = words[id * 2].wrapping_shl(sh as u32) | (words[id * 2 + 1] >> (32 - sh));
        let lo = words[id * 2 + 1].wrapping_shl(sh as u32);
        let states = [
            hi >> 16,
            hi >> 13,
            hi >> 10,
            hi >> 7,
            hi >> 4,
            hi >> 1,
            (hi << 2) | (lo >> 30),
            (hi << 5) | (lo >> 27),
        ];
        for j in 0..8 {
            let expected = kaplumba_engine::exl3::decode_state(
                states[j] as u16,
                kaplumba_engine::exl3::Codebook::Mcg,
            );
            assert_eq!(
                bits[id * 8 + j],
                f16::from_f32(expected).to_bits(),
                "MCG half bits mismatch id={id} code={j}"
            );
        }
    }
}

#[test]
fn source_derived_projections_match_production_raw_bits() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device required for T86");
    let queue = device.new_command_queue();
    let lib = library(&device, std::env::var_os("KAPLUMBA_MCG_SABOTAGE").is_some());
    let production = LinearKernels::new().expect("shipped kernels");
    if let Ok(which) = std::env::var("KAPLUMBA_MCG_RAW_KERNEL") {
        assert!(
            [FUSED, SINGLE].contains(&which.as_str()),
            "unknown raw kernel filter: {which}"
        );
    }

    for (fused, name) in [(true, FUSED), (false, SINGLE)] {
        if std::env::var("KAPLUMBA_MCG_RAW_KERNEL").is_ok_and(|which| which != name) {
            continue;
        }
        let p = pipeline(&device, &lib, name);
        let actual = production
            .ishizuki_gemv_pipeline_by_name(name)
            .expect("exact production entry point");
        for (k, n) in if fused {
            vec![(5376, 21504), (16, 64), (256, 256), (592, 256)]
        } else {
            vec![(21504, 5376), (256, 256), (592, 256)]
        } {
            let case = Projection::new(&device, fused, k, n, 1);
            let mut enc = MetalEncoder::new(&queue).unwrap();
            case.encode(&mut enc, actual, 0);
            enc.commit_and_wait().unwrap();
            let expected = case.outputs();
            assert!(
                expected.iter().all(|b| f32::from_bits(*b).is_finite()),
                "non-finite shipped output {name} K={k}"
            );
            let mut enc = MetalEncoder::new(&queue).unwrap();
            case.reset();
            case.encode(&mut enc, &p, 0);
            enc.commit_and_wait().unwrap();
            for (index, (got, want)) in case.outputs().into_iter().zip(expected).enumerate() {
                assert_eq!(
                    got, want,
                    "production raw FP32 mismatch {name} K={k} N={n} index={index}"
                );
            }
            println!("RAW_PASS kernel={name} K={k} N={n}");
        }
    }
}

#[test]
fn address_matched_load_control_consumes_each_weight_stream() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let lib = library(&device, false);
    for (fused, name) in [(true, FUSED), (false, SINGLE)] {
        let p = pipeline(&device, &lib, &format!("{name}_load"));
        let case = Projection::new(&device, fused, 592, 256, 1);
        let run = || {
            case.reset();
            let mut enc = MetalEncoder::new(&queue).unwrap();
            case.encode(&mut enc, &p, 0);
            enc.commit_and_wait().unwrap();
            let out = case.outputs();
            assert!(
                out.iter().all(|b| f32::from_bits(*b).is_finite()),
                "load control left unwritten outputs {name}"
            );
            out
        };
        let original = run();
        for buffer in if fused {
            vec![&case.weights[0].0, &case.weights[0].1]
        } else {
            vec![&case.weights[0].0]
        } {
            let flip = || unsafe {
                for word in std::slice::from_raw_parts_mut(
                    buffer.contents().cast::<u32>(),
                    buffer.length() as usize / 4,
                ) {
                    *word = !*word;
                }
            };
            flip();
            assert_ne!(
                run(),
                original,
                "load control ignored a packed stream {name}"
            );
            flip();
            assert_eq!(
                run(),
                original,
                "restoring packed stream did not restore load control {name}"
            );
        }
    }
}

#[test]
fn register_checksum_matches_cpu() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let lib = library(&device, std::env::var_os("KAPLUMBA_MCG_SABOTAGE").is_some());
    let p = pipeline(&device, &lib, "register_decode");
    let words = random_words(64 * 2, 991);
    let input = upload(&device, &words);
    let out = upload(&device, &vec![u32::MAX; 64 * 8]);
    for count in [0u32, 1, 7, 128] {
        let mut enc = MetalEncoder::new(&queue).unwrap();
        enc.dispatch_1d_offset(
            &p,
            &[TensorRef::new(&input, 0), TensorRef::new(&out, 0)],
            &count.to_ne_bytes(),
            64,
            64,
        )
        .unwrap();
        enc.commit_and_wait().unwrap();
        for id in 0..64 {
            let (mut wa, mut wb) = (words[id * 2], words[id * 2 + 1]);
            let sh = (3 + 24 * (id % 32) + 768 - 16) % 32;
            let mut sums = [0u32; 8];
            for _ in 0..count {
                wa = wa.rotate_left(1);
                wb = wb.wrapping_mul(1664525).wrapping_add(1013904223);
                let hi = wa.wrapping_shl(sh as u32) | (wb >> (32 - sh));
                let lo = wb.wrapping_shl(sh as u32);
                let states = [
                    hi >> 16,
                    hi >> 13,
                    hi >> 10,
                    hi >> 7,
                    hi >> 4,
                    hi >> 1,
                    (hi << 2) | (lo >> 30),
                    (hi << 5) | (lo >> 27),
                ];
                for j in 0..8 {
                    let value = kaplumba_engine::exl3::decode_state(
                        states[j] as u16,
                        kaplumba_engine::exl3::Codebook::Mcg,
                    );
                    sums[j] = sums[j].wrapping_add(f16::from_f32(value).to_bits() as u32);
                }
            }
            let actual = raw(&out, 64 * 8);
            for j in 0..8 {
                assert_eq!(
                    actual[id * 8 + j],
                    sums[j],
                    "register checksum mismatch count={count} id={id} code={j}"
                );
            }
        }
    }
}

#[test]
#[ignore = "T86 explicit diagnostic; first run correctness and fail-first"]

fn throughput_controls() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let lib = library(&device, false);
    println!(
        "device={} fast_math=CompileOptions::new-default cycles=unavailable emitted_integer_ops=unavailable",
        device.name()
    );
    for set in device.counter_sets() {
        println!("counter_set={}", set.name());
    }
    const REPS: usize = 16;
    for (fused, name, k, n) in [(true, FUSED, 5376, 21504), (false, SINGLE, 21504, 5376)] {
        let full = pipeline(&device, &lib, name);
        let load = pipeline(&device, &lib, &format!("{name}_load"));
        let case = Projection::new(&device, fused, k, n, 4);
        let codes = (k * n * if fused { 2 } else { 1 }) as f64;
        println!(
            "shape={name} K={k} N={n} rotations=4 packed_bytes={} reps={REPS}",
            codes * 3.0 / 8.0
        );
        let run = |p: &ComputePipelineState| {
            let mut enc = MetalEncoder::new(&queue).unwrap();
            enc.set_max_dispatches(u32::MAX);
            for r in 0..REPS {
                case.encode(&mut enc, p, r);
            }
            enc.commit_stamped_and_wait("T86").unwrap();
            let ms: f64 = enc.take_gpu_stamps().iter().map(|s| s.own_ms).sum();
            assert!(ms > 0.0, "GPU timestamp missing");
            ms / REPS as f64
        };
        run(&full);
        run(&load);
        let mut rng = 0x87531u32;
        for round in 0..20 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let order = if rng & 1 == 0 {
                [("full", &full), ("load", &load), ("full", &full)]
            } else {
                [("load", &load), ("full", &full), ("load", &load)]
            };
            for (slot, (arm, p)) in order.into_iter().enumerate() {
                let ms = run(p);
                println!(
                    "STREAM kernel={name} round={round} slot={slot} arm={arm} ms={ms:.6} ns_per_code={:.9} codes_per_s={:.3} packed_GBps={:.3}",
                    ms * 1e6 / codes,
                    codes / (ms * 1e-3),
                    codes * 3.0 / 8.0 / (ms * 1e6)
                );
            }
        }
    }
    const THREADS: usize = 16384;
    const ITER: u32 = 128;
    let words = upload(&device, &random_words(THREADS * 2, 771));
    let out = upload(&device, &vec![0u32; THREADS * 8]);
    let decode = pipeline(&device, &lib, "register_decode");
    let control = pipeline(&device, &lib, "register_control");
    let run = |p: &ComputePipelineState| {
        let mut enc = MetalEncoder::new(&queue).unwrap();
        enc.dispatch_1d_offset(
            p,
            &[TensorRef::new(&words, 0), TensorRef::new(&out, 0)],
            &ITER.to_ne_bytes(),
            THREADS as u64,
            256,
        )
        .unwrap();
        enc.commit_stamped_and_wait("register").unwrap();
        enc.take_gpu_stamps().iter().map(|s| s.own_ms).sum::<f64>()
    };
    run(&decode);
    run(&control);
    let mut rng = 53u32;
    for round in 0..20 {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        let order = if rng & 1 == 0 {
            [
                ("decode", &decode),
                ("control", &control),
                ("decode", &decode),
            ]
        } else {
            [
                ("control", &control),
                ("decode", &decode),
                ("control", &control),
            ]
        };
        for (slot, (arm, p)) in order.into_iter().enumerate() {
            let ms = run(p);
            let codes = THREADS as f64 * ITER as f64 * 8.0;
            println!(
                "REGISTER round={round} slot={slot} arm={arm} ms={ms:.6} ns_per_code={:.9} codes_per_s={:.3}",
                ms * 1e6 / codes,
                codes / (ms * 1e-3)
            );
        }
    }
}

/// Independent of the changed extraction helper: frozen pre-T89 code compiles
/// alongside the unchanged full kernel bodies, then compares with shipped PSOs.
#[test]
fn bitfield_projection_outputs_match_frozen_shift_mask_helpers() {
    acquire_gpu();
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let start = SOURCE.find("static inline void extract_v_mcg_32(").unwrap();
    let end = SOURCE[start..].find("\nkernel void ").unwrap() + start;
    let baseline_source = format!(
        "{}\n{}\n{}\n{}",
        include_str!("../../kernels/src/linear.metal"),
        &SOURCE[..start],
        include_str!("fixtures/mcg_shift_mask.metal"),
        &SOURCE[end..]
    );
    let options = CompileOptions::new();
    let baseline = device
        .new_library_with_source(&baseline_source, &options)
        .expect("compile independent shift-mask helper oracle");
    let shipped = LinearKernels::new().expect("compile changed production source");
    let only = std::env::var("KAPLUMBA_BFE_TEST_FAMILY").ok();
    assert!(
        matches!(
            only.as_deref(),
            None | Some("fused") | Some("single") | Some("qkv")
        ),
        "unknown bitfield test family"
    );
    for (fused, name, family) in [(true, FUSED, "fused"), (false, SINGLE, "single")] {
        if only.as_deref().is_some_and(|which| which != family) {
            continue;
        }
        let expected = pipeline(&device, &baseline, name);
        let actual = shipped
            .ishizuki_gemv_pipeline_by_name(name)
            .expect("exact changed production entry point");
        let shapes = if fused {
            vec![(5376, 21504), (16, 64), (256, 256), (592, 256), (1056, 256)]
        } else {
            vec![(21504, 5376), (256, 256), (592, 256), (1056, 256)]
        };
        for (k, n) in shapes {
            let case = Projection::new(&device, fused, k, n, 1);
            let mut enc = MetalEncoder::new(&queue).unwrap();
            case.encode(&mut enc, &expected, 0);
            enc.commit_and_wait().unwrap();
            let want = case.outputs();
            assert!(want.iter().all(|v| f32::from_bits(*v).is_finite()));
            case.reset();
            let mut enc = MetalEncoder::new(&queue).unwrap();
            case.encode(&mut enc, actual, 0);
            enc.commit_and_wait().unwrap();
            for (i, (got, want)) in case.outputs().into_iter().zip(want).enumerate() {
                assert_eq!(
                    got, want,
                    "bitfield production raw mismatch {family} K={k} N={n} index={i}"
                );
            }
            println!("BITFIELD_RAW_PASS {family} K={k} N={n}");
        }
    }
    if only.as_deref().is_some_and(|which| which != "qkv") {
        return;
    }
    for (k, widths) in [
        (5376usize, [8192usize, 4096, 4096]),
        (1024, [256, 64, 64]),
        (1056, [256, 64, 64]),
    ] {
        let packed =
            widths.map(|n| upload(&device, &random_words(k * n * 3 / 32, 0x9723 + n as u32)));
        let input = upload(
            &device,
            &(0..k)
                .map(|i| f16::from_f32(((i * 19 % 211) as f32 - 105.0) / 128.0))
                .collect::<Vec<_>>(),
        );
        let out = widths.map(|n| upload(&device, &vec![f32::NAN; n * 2]));
        for (name, threads) in [
            ("linear_gemv_ishizuki_k3_fused3_sk2", 256u64),
            ("linear_gemv_ishizuki_k3_fused3_sk2_sg4_v8", 128),
        ] {
            let expected = pipeline(&device, &baseline, name);
            let actual = shipped
                .ishizuki_gemv_pipeline_by_name(name)
                .expect("changed scalar decode production entry point");
            let run = |p: &ComputePipelineState| {
                for (b, n) in out.iter().zip(widths) {
                    unsafe {
                        std::slice::from_raw_parts_mut(b.contents().cast::<f32>(), n * 2)
                            .fill(f32::NAN)
                    }
                }
                let shape = [
                    k as u32,
                    widths[0] as u32,
                    widths[1] as u32,
                    widths[2] as u32,
                    0,
                ];
                let params = unsafe {
                    std::slice::from_raw_parts(
                        shape.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(&shape),
                    )
                };
                let buffers = [
                    &packed[0], &packed[1], &packed[2], &input, &out[0], &out[1], &out[2],
                ];
                let refs: Vec<_> = buffers.into_iter().map(|b| TensorRef::new(b, 0)).collect();
                let groups = (widths.iter().sum::<usize>() / 16 * 2) as u64;
                let mut enc = MetalEncoder::new(&queue).unwrap();
                enc.dispatch_1d_offset(p, &refs, params, groups * threads, threads)
                    .unwrap();
                enc.commit_and_wait().unwrap();
                out.iter()
                    .zip(widths)
                    .map(|(b, n)| raw(b, n * 2))
                    .flatten()
                    .collect::<Vec<_>>()
            };
            let want = run(&expected);
            assert!(
                want.iter().all(|v| f32::from_bits(*v).is_finite()),
                "unwritten shift-mask QKV output"
            );
            for (i, (got, want)) in run(actual).into_iter().zip(want).enumerate() {
                assert_eq!(
                    got, want,
                    "bitfield production raw mismatch qkv {name} K={k} index={i}"
                );
            }
            println!("BITFIELD_RAW_PASS qkv {name} K={k}");
        }
    }
}
