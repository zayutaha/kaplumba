//! Native SIMD-group MMA operation-rate fixture.
//!
//! Every named chain stores to a distinct 8x8 region for each SIMD group.
//! Actual calls are audited by `tests/mma_peak_instrument.rs`; inputs are
//! correctly typed finite fp16; canaries and output checks reject missing work.
//! `dead8` deliberately declares 16 chains but stores only 8, to expose compiler
//! deletion. Iteration doubling and 8/16-chain scaling must agree with the work.
//!
//! Legacy versions miscounted live24/live32 as 24/32 while issuing 22/30 calls,
//! overlapped all output stores, filled half input as f32, and mislabeled shared
//! memory bytes as registers. See spec/prefill-12k-20k-exact-research.
//!
//! This register-operand fixture does not establish a universal hardware or
//! model-throughput ceiling. One 8x8x8 MMA represents 1024 FLOPs.

use metal::{Device, Library, MTLResourceOptions};
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Pure ALU throughput. The third argument to simdgroup_load/store is the leading
// dimension (elements per row), NOT a row stride or element stride -- passing 0
// there was the bug that made the 8x8 probe look broken.
//
// Chain count matters, because dependent MMAs measure latency rather than
// throughput -- but the OLD table's magnitudes were an artefact and are not
// reproduced here. Measured on this box with every accumulator stored (see the
// main file for the numbers this run prints):
//
//   | chains | TFLOP/s |
//   |---|---|
//   | see the printed table |
//
// An ARRAY of accumulators with an unrolled index loop makes the compiler spill
// to local memory and collapses throughput (the old header recorded 15.49 ->
// 0.74 TFLOPS for 32 of them). Only named locals stay in registers, so every
// kernel below names its accumulators.

// Distinct finite seeds, not loaded from memory: an undefined value can be NaN or denormal,
// and a tensor op that sees one is not measuring the pipe.
#define DECL1 simdgroup_float8x8 c0 = make_filled_simdgroup_matrix<float, 8, 8>(1.0f);
#define DECL2 DECL1 simdgroup_float8x8 c1 = make_filled_simdgroup_matrix<float, 8, 8>(9.0f);
#define DECL4 DECL2 simdgroup_float8x8 c2 = make_filled_simdgroup_matrix<float, 8, 8>(17.0f); \
                   simdgroup_float8x8 c3 = make_filled_simdgroup_matrix<float, 8, 8>(25.0f);
#define DECL8 DECL4 simdgroup_float8x8 c4 = make_filled_simdgroup_matrix<float, 8, 8>(33.0f); \
                   simdgroup_float8x8 c5 = make_filled_simdgroup_matrix<float, 8, 8>(41.0f); \
                   simdgroup_float8x8 c6 = make_filled_simdgroup_matrix<float, 8, 8>(49.0f); \
                   simdgroup_float8x8 c7 = make_filled_simdgroup_matrix<float, 8, 8>(57.0f);
#define DECL16 DECL8 simdgroup_float8x8 d0 = make_filled_simdgroup_matrix<float, 8, 8>(65.0f); \
                    simdgroup_float8x8 d1 = make_filled_simdgroup_matrix<float, 8, 8>(73.0f); \
                    simdgroup_float8x8 d2 = make_filled_simdgroup_matrix<float, 8, 8>(81.0f); \
                    simdgroup_float8x8 d3 = make_filled_simdgroup_matrix<float, 8, 8>(89.0f); \
                    simdgroup_float8x8 d4 = make_filled_simdgroup_matrix<float, 8, 8>(97.0f); \
                    simdgroup_float8x8 d5 = make_filled_simdgroup_matrix<float, 8, 8>(105.0f); \
                    simdgroup_float8x8 d6 = make_filled_simdgroup_matrix<float, 8, 8>(113.0f); \
                    simdgroup_float8x8 d7 = make_filled_simdgroup_matrix<float, 8, 8>(121.0f);
#define DECL24 DECL16 simdgroup_float8x8 e0 = make_filled_simdgroup_matrix<float, 8, 8>(129.0f); \
                    simdgroup_float8x8 e1 = make_filled_simdgroup_matrix<float, 8, 8>(137.0f); \
                    simdgroup_float8x8 e2 = make_filled_simdgroup_matrix<float, 8, 8>(145.0f); \
                    simdgroup_float8x8 e3 = make_filled_simdgroup_matrix<float, 8, 8>(153.0f); \
                    simdgroup_float8x8 e4 = make_filled_simdgroup_matrix<float, 8, 8>(161.0f); \
                    simdgroup_float8x8 e5 = make_filled_simdgroup_matrix<float, 8, 8>(169.0f); \
                    simdgroup_float8x8 e6 = make_filled_simdgroup_matrix<float, 8, 8>(177.0f); \
                    simdgroup_float8x8 e7 = make_filled_simdgroup_matrix<float, 8, 8>(185.0f);
#define DECL32 DECL24 simdgroup_float8x8 f0 = make_filled_simdgroup_matrix<float, 8, 8>(193.0f); \
                    simdgroup_float8x8 f1 = make_filled_simdgroup_matrix<float, 8, 8>(201.0f); \
                    simdgroup_float8x8 f2 = make_filled_simdgroup_matrix<float, 8, 8>(209.0f); \
                    simdgroup_float8x8 f3 = make_filled_simdgroup_matrix<float, 8, 8>(217.0f); \
                    simdgroup_float8x8 f4 = make_filled_simdgroup_matrix<float, 8, 8>(225.0f); \
                    simdgroup_float8x8 f5 = make_filled_simdgroup_matrix<float, 8, 8>(233.0f); \
                    simdgroup_float8x8 f6 = make_filled_simdgroup_matrix<float, 8, 8>(241.0f); \
                    simdgroup_float8x8 f7 = make_filled_simdgroup_matrix<float, 8, 8>(249.0f);

#define MMA(x) simdgroup_multiply_accumulate(x, a, b, x);

// ---- live chains: N accumulate, N store -------------------------------------
kernel void live1(device float *out [[buffer(0)]],
                  constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL1
    for (uint i = 0; i < iters; ++i) { MMA(c0) }
    simdgroup_store(c0, slots + 0u * 64u, LD);
}

kernel void live2(device float *out [[buffer(0)]],
                  constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL2
    for (uint i = 0; i < iters; ++i) { MMA(c0) MMA(c1) }
    simdgroup_store(c0, slots + 0u * 64u, LD);
    simdgroup_store(c1, slots + 1u * 64u, LD);
}

kernel void live4(device float *out [[buffer(0)]],
                  constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL4
    for (uint i = 0; i < iters; ++i) { MMA(c0) MMA(c1) MMA(c2) MMA(c3) }
    simdgroup_store(c0, slots + 0u * 64u, LD);
    simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD);
    simdgroup_store(c3, slots + 3u * 64u, LD);
}

kernel void live8(device float *out [[buffer(0)]],
                  constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL8
    for (uint i = 0; i < iters; ++i) {
        MMA(c0) MMA(c1) MMA(c2) MMA(c3) MMA(c4) MMA(c5) MMA(c6) MMA(c7)
    }
    simdgroup_store(c0, slots + 0u * 64u, LD); simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD); simdgroup_store(c3, slots + 3u * 64u, LD);
    simdgroup_store(c4, slots + 4u * 64u, LD); simdgroup_store(c5, slots + 5u * 64u, LD);
    simdgroup_store(c6, slots + 6u * 64u, LD); simdgroup_store(c7, slots + 7u * 64u, LD);
}

kernel void live16(device float *out [[buffer(0)]],
                   constant uint &iters [[buffer(1)]],
                    device half *in [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL16
    for (uint i = 0; i < iters; ++i) {
        MMA(c0) MMA(c1) MMA(c2) MMA(c3) MMA(c4) MMA(c5) MMA(c6) MMA(c7)
        MMA(d0) MMA(d1) MMA(d2) MMA(d3) MMA(d4) MMA(d5) MMA(d6) MMA(d7)
    }
    simdgroup_store(c0, slots + 0u * 64u, LD); simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD); simdgroup_store(c3, slots + 3u * 64u, LD);
    simdgroup_store(c4, slots + 4u * 64u, LD); simdgroup_store(c5, slots + 5u * 64u, LD);
    simdgroup_store(c6, slots + 6u * 64u, LD); simdgroup_store(c7, slots + 7u * 64u, LD);
    simdgroup_store(d0, slots + 8u * 64u, LD); simdgroup_store(d1, slots + 9u * 64u, LD);
    simdgroup_store(d2, slots + 10u * 64u, LD); simdgroup_store(d3, slots + 11u * 64u, LD);
    simdgroup_store(d4, slots + 12u * 64u, LD); simdgroup_store(d5, slots + 13u * 64u, LD);
    simdgroup_store(d6, slots + 14u * 64u, LD); simdgroup_store(d7, slots + 15u * 64u, LD);
}

kernel void live24(device float *out [[buffer(0)]],
                   constant uint &iters [[buffer(1)]],
                    device half *in [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL24
    for (uint i = 0; i < iters; ++i) {
        MMA(c0) MMA(c1) MMA(c2) MMA(c3) MMA(c4) MMA(c5) MMA(c6) MMA(c7)
        MMA(d0) MMA(d1) MMA(d2) MMA(d3) MMA(d4) MMA(d5) MMA(d6) MMA(d7)
        MMA(e0) MMA(e1) MMA(e2) MMA(e3) MMA(e4) MMA(e5) MMA(e6) MMA(e7)
    }
    simdgroup_store(c0, slots + 0u * 64u, LD); simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD); simdgroup_store(c3, slots + 3u * 64u, LD);
    simdgroup_store(c4, slots + 4u * 64u, LD); simdgroup_store(c5, slots + 5u * 64u, LD);
    simdgroup_store(c6, slots + 6u * 64u, LD); simdgroup_store(c7, slots + 7u * 64u, LD);
    simdgroup_store(d0, slots + 8u * 64u, LD); simdgroup_store(d1, slots + 9u * 64u, LD);
    simdgroup_store(d2, slots + 10u * 64u, LD); simdgroup_store(d3, slots + 11u * 64u, LD);
    simdgroup_store(d4, slots + 12u * 64u, LD); simdgroup_store(d5, slots + 13u * 64u, LD);
    simdgroup_store(d6, slots + 14u * 64u, LD); simdgroup_store(d7, slots + 15u * 64u, LD);
    simdgroup_store(e0, slots + 16u * 64u, LD); simdgroup_store(e1, slots + 17u * 64u, LD);
    simdgroup_store(e2, slots + 18u * 64u, LD); simdgroup_store(e3, slots + 19u * 64u, LD);
    simdgroup_store(e4, slots + 20u * 64u, LD); simdgroup_store(e5, slots + 21u * 64u, LD);
    simdgroup_store(e6, slots + 22u * 64u, LD); simdgroup_store(e7, slots + 23u * 64u, LD);
}

// Sweep named chains through 32 without treating any count as a hardware bound.
kernel void live32(device float *out [[buffer(0)]],
                   constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                   uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL32
    for (uint i = 0; i < iters; ++i) {
        MMA(c0) MMA(c1) MMA(c2) MMA(c3) MMA(c4) MMA(c5) MMA(c6) MMA(c7)
        MMA(d0) MMA(d1) MMA(d2) MMA(d3) MMA(d4) MMA(d5) MMA(d6) MMA(d7)
        MMA(e0) MMA(e1) MMA(e2) MMA(e3) MMA(e4) MMA(e5) MMA(e6) MMA(e7)
        MMA(f0) MMA(f1) MMA(f2) MMA(f3) MMA(f4) MMA(f5) MMA(f6) MMA(f7)
    }
    simdgroup_store(c0, slots + 0u * 64u, LD); simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD); simdgroup_store(c3, slots + 3u * 64u, LD);
    simdgroup_store(c4, slots + 4u * 64u, LD); simdgroup_store(c5, slots + 5u * 64u, LD);
    simdgroup_store(c6, slots + 6u * 64u, LD); simdgroup_store(c7, slots + 7u * 64u, LD);
    simdgroup_store(d0, slots + 8u * 64u, LD); simdgroup_store(d1, slots + 9u * 64u, LD);
    simdgroup_store(d2, slots + 10u * 64u, LD); simdgroup_store(d3, slots + 11u * 64u, LD);
    simdgroup_store(d4, slots + 12u * 64u, LD); simdgroup_store(d5, slots + 13u * 64u, LD);
    simdgroup_store(d6, slots + 14u * 64u, LD); simdgroup_store(d7, slots + 15u * 64u, LD);
    simdgroup_store(e0, slots + 16u * 64u, LD); simdgroup_store(e1, slots + 17u * 64u, LD);
    simdgroup_store(e2, slots + 18u * 64u, LD); simdgroup_store(e3, slots + 19u * 64u, LD);
    simdgroup_store(e4, slots + 20u * 64u, LD); simdgroup_store(e5, slots + 21u * 64u, LD);
    simdgroup_store(e6, slots + 22u * 64u, LD); simdgroup_store(e7, slots + 23u * 64u, LD);
    simdgroup_store(f0, slots + 24u * 64u, LD); simdgroup_store(f1, slots + 25u * 64u, LD);
    simdgroup_store(f2, slots + 26u * 64u, LD); simdgroup_store(f3, slots + 27u * 64u, LD);
    simdgroup_store(f4, slots + 28u * 64u, LD); simdgroup_store(f5, slots + 29u * 64u, LD);
    simdgroup_store(f6, slots + 30u * 64u, LD); simdgroup_store(f7, slots + 31u * 64u, LD);
}

// ---- CONTROL: the OLD kernel's shape, 16 accumulate and 8 store --------------
// `d4..d7` are dead stores. It is here so the instrument can *demonstrate* the
// bug it was rewritten to prevent: `dead8` must read the same as `live8` and
// half of `live16`. If it does not -- i.e. if a future Metal compiler keeps the
// dead chains -- the corrected table and this control have to be re-derived.
kernel void dead8(device float *out [[buffer(0)]],
                  constant uint &iters [[buffer(1)]],
                   device half *in [[buffer(2)]],
                  uint gid [[thread_position_in_grid]]) {
    constexpr int LD = 8;
    device float *slots = out + (gid >> 5u) * 32u * 64u;
    simdgroup_half8x8 a, b;
    simdgroup_load(a, in, LD);
    simdgroup_load(b, in, LD);
    DECL16
    for (uint i = 0; i < iters; ++i) {
        MMA(c0) MMA(c1) MMA(c2) MMA(c3) MMA(c4) MMA(c5) MMA(c6) MMA(c7)
        MMA(d0) MMA(d1) MMA(d2) MMA(d3) MMA(d4) MMA(d5) MMA(d6) MMA(d7)
    }
    simdgroup_store(c0, slots + 0u * 64u, LD); simdgroup_store(c1, slots + 1u * 64u, LD);
    simdgroup_store(c2, slots + 2u * 64u, LD); simdgroup_store(c3, slots + 3u * 64u, LD);
    simdgroup_store(c4, slots + 4u * 64u, LD); simdgroup_store(c5, slots + 5u * 64u, LD);
    simdgroup_store(c6, slots + 6u * 64u, LD); simdgroup_store(c7, slots + 7u * 64u, LD);
}
"#;

/// (kernel name, named accumulators, MMAs per loop body, stores).
const ARMS: &[(&str, usize)] = &[
    ("live1", 1),
    ("live2", 2),
    ("live4", 4),
    ("live8", 8),
    ("live16", 16),
    ("live24", 24),
    ("live32", 32),
    ("dead8", 16),
];

/// Index of an arm by name, so the controls below cannot silently point at the
/// wrong arm after a row is inserted (the `mma_peak` bug was an index-shaped
/// mistake twice over).
fn arm_index(name: &str) -> usize {
    ARMS.iter()
        .position(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no arm {name}"))
}

fn median(xs: &mut [f64]) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    xs[xs.len() / 2]
}

fn main() {
    let device = Device::system_default().expect("no Metal device");
    println!("device: {}", device.name());
    let library: Library = device
        .new_library_with_source(SRC, &metal::CompileOptions::new())
        .expect("compile");

    let groups: u64 = 2048; // 2048 simdgroups = 65536 threads
    let iters: u32 = 20_000;
    let rounds: usize = std::env::var("KAPLUMBA_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    // `out` is the fp32 store target (every accumulator goes here, so no chain
    // is a dead store); `in` is the fp16 buffer the operands are loaded
    // from. They are separate because `simdgroup_load` is typed.
    let out = device.new_buffer(groups * 32 * 64 * 4, MTLResourceOptions::StorageModeShared);
    let in_buf = device.new_buffer(128, MTLResourceOptions::StorageModeShared);
    // Finite, dense fp16 operands, written as fp16 rather than reinterpreted f32.
    // An uninitialised buffer can hand the MMA a NaN or a denormal, which changes
    // its cost and makes the number a property of memory rather than of the pipe.
    {
        let slot = in_buf.contents() as *mut u16;
        let mut rng = 0x3724c01u32;
        for i in 0..64 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = half::f16::from_f32(0.125 + ((rng >> 16) & 1023) as f32 / 2048.0);
            unsafe { slot.add(i).write(value.to_bits()) };
        }
    }
    let iters_buf = device.new_buffer_with_data(
        &iters as *const u32 as *const std::ffi::c_void,
        4,
        MTLResourceOptions::StorageModeShared,
    );
    let queue = device.new_command_queue();

    let mut pipelines = Vec::new();
    for (name, _) in ARMS {
        let function = library
            .get_function(name, None)
            .unwrap_or_else(|_| panic!("function {name}"));
        let state = device
            .new_compute_pipeline_state_with_function(&function)
            .expect("pipeline");
        println!(
            "pipeline: {name} max_threads={} static_threadgroup_bytes={}",
            state.max_total_threads_per_threadgroup(),
            state.static_threadgroup_memory_length()
        );
        pipelines.push(state);
    }

    let run = |state: &metal::ComputePipelineState| -> f64 {
        // Canary each invocation: omitted stores must remain non-finite.
        unsafe { std::ptr::write_bytes(out.contents() as *mut u8, 0xff, out.length() as usize) };
        let cb = queue.new_command_buffer();
        let ce = cb.new_compute_command_encoder();
        ce.set_compute_pipeline_state(state);
        ce.set_buffer(0, Some(&out), 0);
        ce.set_buffer(1, Some(&iters_buf), 0);
        ce.set_buffer(2, Some(&in_buf), 0);
        ce.dispatch_thread_groups(
            metal::MTLSize::new(groups, 1, 1),
            metal::MTLSize::new(32, 1, 1),
        );
        ce.end_encoding();
        cb.commit();
        let start = Instant::now();
        cb.wait_until_completed();
        start.elapsed().as_secs_f64()
    };

    // One untimed warm pass per arm, so no arm pays pipeline construction.
    for (index, state) in pipelines.iter().enumerate() {
        run(state);
        let (name, chains) = ARMS[index];
        let stores = if name == "dead8" { 8 } else { chains };
        let words = out.contents() as *const f32;
        for sg in 0..groups as usize {
            for chain in 0..stores {
                for element in 0..64 {
                    let value = unsafe { *words.add((sg * 32 + chain) * 64 + element) };
                    assert!(
                        value.is_finite() && value > 500.0,
                        "{name}: uncomputed output sg={sg} chain={chain} element={element} value={value}"
                    );
                }
            }
        }
    }

    // Interleaved rounds: `0 1 2 ... 0 1 2 ...`, so clock and thermal drift
    // cannot masquerade as an arm difference (AGENTS.md 10.2 #5).
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); pipelines.len()];
    for _ in 0..rounds {
        for (index, state) in pipelines.iter().enumerate() {
            samples[index].push(run(state));
        }
    }

    println!("\n{groups} simdgroups x {iters} iters, medians of {rounds} interleaved rounds");
    println!(
        "{:>6}  {:>5}  {:>9}  {:>9}  {:>9}  {:>9}  {:>7}",
        "arm", "chains", "median_s", "min_s", "max_s", "TFLOP/s", "vs live8"
    );
    // All rates first: the `vs live8` column needs `live8`'s rate, which is not
    // known until its own row is computed.
    let mut rows: Vec<(&str, usize, f64, f64, f64, f64)> = Vec::new();
    for (index, (name, chains)) in ARMS.iter().enumerate() {
        let mut xs = samples[index].clone();
        let med = median(&mut xs);
        let flops = groups as f64 * iters as f64 * *chains as f64 * 1024.0;
        rows.push((
            *name,
            *chains,
            med,
            xs[0],
            xs[xs.len() - 1],
            flops / med / 1e12,
        ));
    }
    // Chain-count scaling, against `live8`'s time: time should be proportional to
    // the MMA count. It is not, quite, past 16 chains -- recorded rather than
    // smoothed over, because "the peak" is the max of this table and a
    // sub-linear curve is the reason it has to be measured, not modelled.
    let live8_time = rows[arm_index("live8")].2;
    for (name, chains, med, _, _, rate) in &rows {
        let expected = live8_time * *chains as f64 / 8.0;
        println!(
            "scale  {name:>6}  {chains:>3} chains: measured/expected time = x{:.3}  ({rate:.2} TFLOP/s)",
            med / expected
        );
    }
    let tflops: Vec<f64> = rows.iter().map(|r| r.5).collect();
    let live8_rate = tflops[arm_index("live8")];
    for (name, chains, med, min, max, rate) in &rows {
        println!(
            "{name:>6}  {chains:>5}  {med:>9.4}  {min:>9.4}  {max:>9.4}  {rate:>9.2}  {:>7.3}",
            live8_rate / rate
        );
    }

    // ---- the controls. These are what make the table above a measurement -----
    let live8_s = median(&mut samples[arm_index("live8")].clone());
    let live16_s = median(&mut samples[arm_index("live16")].clone());
    let dead8_s = median(&mut samples[arm_index("dead8")].clone());
    println!("\n--- controls ---");
    println!(
        "live16 / live8  = x{:.3}  (expect ~2: twice the MMAs, twice the time)",
        live16_s / live8_s
    );
    println!(
        "live8  / dead8  = x{:.3}  (expect ~1 after dead-chain deletion; ~0.5 if \
         all sixteen chains in dead8 are retained)",
        live8_s / dead8_s
    );
    let dead_deleted = dead8_s < live8_s * 1.35;
    println!(
        "dead-store deletion reproduced: {}",
        if dead_deleted {
            "YES -- dead8 is the phantom peak, and it is ~2x too fast"
        } else {
            "no -- a future compiler keeps the dead chains; re-derive the whole table"
        }
    );
    // Linearity control: the timing must be of the MMAs it counts, so doubling
    // `iters` must double the time. Without this, a "peak" could be a fixed cost
    // per dispatch.
    {
        let double = iters * 2;
        let probe = |pipeline: &metal::ComputePipelineState, iters: u32| -> f64 {
            let buf = device.new_buffer_with_data(
                &iters as *const u32 as *const std::ffi::c_void,
                4,
                MTLResourceOptions::StorageModeShared,
            );
            let cb = queue.new_command_buffer();
            let ce = cb.new_compute_command_encoder();
            ce.set_compute_pipeline_state(pipeline);
            ce.set_buffer(0, Some(&out), 0);
            ce.set_buffer(1, Some(&buf), 0);
            ce.set_buffer(2, Some(&in_buf), 0);
            ce.dispatch_thread_groups(
                metal::MTLSize::new(groups, 1, 1),
                metal::MTLSize::new(32, 1, 1),
            );
            ce.end_encoding();
            cb.commit();
            let start = Instant::now();
            cb.wait_until_completed();
            start.elapsed().as_secs_f64()
        };
        let p = &pipelines[arm_index("live16")];
        let once = probe(p, iters);
        let twice = probe(p, iters * 2);
        println!(
            "live16 at 1x iters {:.4} s, at 2x iters {:.4} s -> x{:.3} (expect ~2)",
            once,
            twice,
            twice / once
        );
        assert!(
            (1.85..2.15).contains(&(twice / once)),
            "live16 is not linear in iters (x{:.3}): the timing is not of the MMAs it counts",
            twice / once
        );
    }

    let live16_over_live8 = live16_s / live8_s;
    assert!(
        (1.7..2.3).contains(&live16_over_live8),
        "live16 is {live16_over_live8:.2}x live8, expected ~2: the instrument is not \
         measuring the MMAs it counts"
    );
    assert!(
        dead_deleted,
        "dead8 is not ~2x live8: the old kernel's dead stores are being kept, so the \
         corrected table and the control disagree and both need re-deriving"
    );

    let peak = tflops
        .iter()
        .zip(ARMS)
        .filter(|(_, (name, _))| name.starts_with("live"))
        .map(|(rate, _)| *rate)
        .fold(0.0f64, f64::max);
    let peak_at = |chains: usize| -> f64 { tflops[arm_index(&format!("live{chains}"))] };
    println!(
        "\nbest observed fixture rate (distinct outputs, all live chains stored): {peak:.2} TFLOPS"
    );
    println!(
        "  live8 {:.2} | live16 {:.2} | live24 {:.2} | live32 {:.2}",
        peak_at(8),
        peak_at(16),
        peak_at(24),
        peak_at(32)
    );

    // This fixture rate is not a universal hardware or model-throughput ceiling.
}
