//! T4 (`spec/prefill-120tps`): the GEMM-MMA prefill tile variants.
//!
//! Three questions, and each one is a separate assertion because they fail
//! differently:
//!
//! 1. **Did the forced variant actually dispatch?** `last_gemm_mma_variant`
//!    exists for this and nothing else. Every T4 variant is claimed to be
//!    numerically identical to `linear_gemm_mma`, so an output-only test is
//!    vacuously satisfiable by a dispatch that never left the baseline -- the
//!    exact failure mode that shipped `8f1a863` under a "6/6" claim
//!    (AGENTS.md §3). A test that compares outputs must assert which kernel
//!    produced them.
//!
//! 2. **Does it produce the baseline's answer?** Same packed bytes, same
//!    activations, forced variant vs. forced baseline, compared element by
//!    element. This crate has no EXL3 packer, so the packed data here is
//!    random `u16`s: the kernel reads them as trellis words with no
//!    validation, and the decode is a bijection from bits to finite fp16
//!    (the MCG arm's `0x3b603b60 ^ (v & 0x8fff8fff)` fixes the exponent
//!    field to 14, so no input word can produce Inf or NaN). The engine-side
//!    test `gemm_repack_tile_variants` is the one that checks the answer
//!    against a CPU reference; this file checks the variants against each
//!    other, which is what proves the refactor preserved the arithmetic.
//!
//! 3. **Do the env flags select what they say?** The variant resolution reads
//!    `env_flag`, which memoises on first read, so it cannot be exercised
//!    from inside this process once any dispatch has happened. That is probed
//!    by re-exec-ing this same binary as a child with the flag set.
//!
//! Every test takes `SERIAL` first: the forced-variant override and the
//! last-dispatched counter are process-global, so two tests forcing different
//! variants concurrently would report each other's dispatch.
//!
//! Verified to fail under sabotage (recorded in `notes_T3_T4.md`):
//! forcing the 4sg arm to dispatch `gemm_mma_pipeline` makes
//! `forced_variant_is_what_dispatches` fail on the identity assert; breaking
//! the 4sg store mapping makes `variants_match_the_baseline` fail on the
//! first shape.
use half::f16;
use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::exl3::{Exl3Codebook, Exl3Rate};
use kaplumba_kernels::linear::{
    GEMM_MMA_VARIANT_4SG, GEMM_MMA_VARIANT_128X64, GEMM_MMA_VARIANT_K4_16X64_4SG,
    GEMM_MMA_VARIANT_K4_16X64_8SG, GEMM_MMA_VARIANT_K4_24X64_6SG,
    GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A, GEMM_MMA_VARIANT_K4_32X32_4SG,
    GEMM_MMA_VARIANT_K4_32X64_2SG, GEMM_MMA_VARIANT_K4_32X64_4SG,
    GEMM_MMA_VARIANT_K4_32X64_4SG_TAIL, GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A,
    GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL,
    GEMM_MMA_VARIANT_K4_128X64, GEMM_MMA_VARIANT_NONE, GEMM_MMA_VARIANT_REGPIPE,
    GEMM_MMA_VARIANT_REGPIPE_K32, LinearKernels, PrefillEncodeRequest, clear_gemm_mma_variant,
    force_gemm_mma_variant, last_gemm_mma_variant,
};
use metal::{Buffer, CommandQueue, Device, MTLResourceOptions};
use std::ffi::c_void;
use std::mem::{size_of, size_of_val};
use std::sync::Mutex;
/// See the module doc: the override and the counter are global.
static SERIAL: Mutex<()> = Mutex::new(());
/// The shape class under test. `validate_encode` demands multiples of 128 for
/// both dimensions, so 4sg (`out % 32`), regpipe (`out % 64`) and baseline
/// (`out % 64`) all qualify on every row here. The query counts straddle the
/// 128-row tile: 1 and 129 are the row-guarded tails, 256 is exactly two.
const SHAPES: [(usize, usize, usize); 5] = [
    (129, 128, 128),
    (1, 128, 128),
    (256, 128, 256),
    (127, 256, 384),
    (255, 128, 512),
];
/// Every variant id the dispatch can resolve to. `AUTO` is deliberately
/// absent: it is the *selection* mode, not a kernel, and forcing it would
/// silently re-test whatever the ambient environment says.
const VARIANTS: [u8; 4] = [
    GEMM_MMA_VARIANT_128X64,
    GEMM_MMA_VARIANT_4SG,
    GEMM_MMA_VARIANT_REGPIPE,
    GEMM_MMA_VARIANT_REGPIPE_K32,
];
fn variant_name(variant: u8) -> &'static str {
    match variant {
        GEMM_MMA_VARIANT_128X64 => "128x64",
        GEMM_MMA_VARIANT_4SG => "4sg",
        GEMM_MMA_VARIANT_REGPIPE => "regpipe",
        GEMM_MMA_VARIANT_REGPIPE_K32 => "regpipe_k32",
        GEMM_MMA_VARIANT_K4_128X64 => "k4_128x64",
        GEMM_MMA_VARIANT_K4_32X64_2SG => "k4_32x64_2sg",
        GEMM_MMA_VARIANT_K4_32X64_4SG => "k4_32x64_4sg",
        GEMM_MMA_VARIANT_K4_32X32_4SG => "k4_32x32_4sg",
        GEMM_MMA_VARIANT_K4_16X64_4SG => "k4_16x64_4sg",
        GEMM_MMA_VARIANT_K4_16X64_8SG => "k4_16x64_8sg",
        GEMM_MMA_VARIANT_K4_24X64_6SG => "k4_24x64_6sg",
        GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A => "k4_24x64_6sg_direct_a",
        GEMM_MMA_VARIANT_K4_32X64_4SG_TAIL => "k4_32x64_4sg_tail",
        GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL => "k4_64x64_8sg_tail",
        GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A => "k4_64x64_8sg_direct_a",
        GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A => "k4_48x64_6sg_direct_a",
        GEMM_MMA_VARIANT_NONE => "none",
        _ => "auto/unknown",
    }
}
fn kernels() -> Option<LinearKernels> {
    if metal::Device::system_default().is_none() {
        eprintln!("no Metal device; skipping");
        return None;
    }
    match LinearKernels::new() {
        Ok(kernels) => Some(kernels),
        Err(error) => {
            eprintln!("LinearKernels unavailable ({error}); skipping");
            None
        }
    }
}
/// Deterministic pseudo-random packed words. Not valid EXL3 output -- the
/// engine-side test owns the real packers -- but a complete, non-degenerate
/// input to a kernel that performs no validation on these bytes.
fn packed_words(tiles: usize, rate: Exl3Rate, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..tiles * rate.packed_words())
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u16
        })
        .collect()
}
fn activations(queries: usize, in_features: usize) -> Vec<u16> {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    (0..queries * in_features)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // [-1, 1) in f16: keeps the products in the range where the
            // f32 accumulator is not dominated by one coordinate.
            f16::from_f32(((state >> 40) as f32 / (1u64 << 24) as f32) - 1.0).to_bits()
        })
        .collect()
}
fn signs(len: usize, modulus: usize) -> Vec<u16> {
    (0..len)
        .map(|index| f16::from_f32(if index % modulus == 0 { -1.0 } else { 1.0 }).to_bits())
        .collect()
}
fn mcg_state_to_half_bits(state: u16) -> u16 {
    let mut value = u32::from(state).wrapping_mul(0xCBAC_1FED);
    value = 0x3b60_3b60 ^ (value & 0x8fff_8fff);
    let low = f16::from_bits(value as u16);
    let high = f16::from_bits((value >> 16) as u16);
    f16::from_f32(f32::from(low) + f32::from(high)).to_bits()
}
fn generic_k4_state(words: &[u32; 32], lane: usize, index: usize) -> u16 {
    let lo = (lane * 8 + 1) * 4 + 256 * 4 - 16;
    let word_index = lo / 32;
    let shift = lo % 32;
    let j0 = word_index % 32;
    let j1 = (j0 + 1) % 32;
    let j2 = (j1 + 1) % 32;
    let window = ((u64::from(words[j0]) << 32) | u64::from(words[j1])) << shift
        | (u64::from(words[j2]) >> (32 - shift));
    let r = 16 + 4 * index;
    (window >> (64 - r)) as u16
}
fn reduced_k4_state(words: &[u32; 32], lane: usize, index: usize) -> u16 {
    let j0 = (lane + 31) & 31;
    let window = (u64::from(words[j0]) << 32) | u64::from(words[lane]);
    ((window >> (28 - 4 * index)) & 0xffff) as u16
}
#[test]
fn k4_two_word_states_and_mcg_half_rounding_match_generic_reference() {
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    for _ in 0..8_192 {
        let mut words = [0u32; 32];
        for word in &mut words {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *word = (seed >> 16) as u32;
        }
        for lane in 0..32 {
            for index in 0..8 {
                let generic = generic_k4_state(&words, lane, index);
                let reduced = reduced_k4_state(&words, lane, index);
                assert_eq!(reduced, generic, "lane={lane} index={index}");
                assert_eq!(
                    mcg_state_to_half_bits(reduced),
                    mcg_state_to_half_bits(generic),
                    "MCG staging lane={lane} index={index}"
                );
            }
        }
    }
}
struct Run {
    output: Vec<f32>,
    raw_bits: Vec<u32>,
    dispatched: u8,
    gpu_ms: f64,
}
/// One `encode_gemm` call under a forced variant, with the canary-row guard
/// that `linear_metal::mma_gemm_rows` established: a tile that stores rows it
/// does not own writes past the end of `raw`/`output`, and reading back only
/// `queries * out_features` elements would never see it.
#[allow(clippy::too_many_arguments)]
fn run(
    kernels: &LinearKernels,
    variant: u8,
    packed: &[u16],
    input: &[u16],
    input_signs: &[u16],
    output_signs: &[u16],
    queries: usize,
    in_features: usize,
    out_features: usize,
    rate: Exl3Rate,
) -> Run {
    run_layout(
        kernels,
        variant,
        packed,
        input,
        input_signs,
        output_signs,
        queries,
        in_features,
        out_features,
        rate,
        0,
    )
}
fn run_layout(
    kernels: &LinearKernels,
    variant: u8,
    packed: &[u16],
    input: &[u16],
    input_signs: &[u16],
    output_signs: &[u16],
    queries: usize,
    in_features: usize,
    out_features: usize,
    rate: Exl3Rate,
    perm_mode: u32,
) -> Run {
    run_layout_with_offset(
        kernels,
        variant,
        packed,
        input,
        input_signs,
        output_signs,
        queries,
        in_features,
        out_features,
        rate,
        perm_mode,
        0,
    )
}
#[allow(clippy::too_many_arguments)]
fn run_layout_with_offset(
    kernels: &LinearKernels,
    variant: u8,
    packed: &[u16],
    input: &[u16],
    input_signs: &[u16],
    output_signs: &[u16],
    queries: usize,
    in_features: usize,
    out_features: usize,
    rate: Exl3Rate,
    perm_mode: u32,
    packed_offset: u64,
) -> Run {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let packed_buffer = device.new_buffer_with_data(
        packed.as_ptr() as *const c_void,
        size_of_val(packed) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run_layout_with_weight_buffer(
        kernels,
        variant,
        &device,
        &queue,
        &packed_buffer,
        input,
        input_signs,
        output_signs,
        queries,
        in_features,
        out_features,
        rate,
        perm_mode,
        packed_offset,
    )
}
#[allow(clippy::too_many_arguments)]
fn run_layout_with_weight_buffer(
    kernels: &LinearKernels,
    variant: u8,
    device: &Device,
    queue: &CommandQueue,
    packed_buffer: &Buffer,
    input: &[u16],
    input_signs: &[u16],
    output_signs: &[u16],
    queries: usize,
    in_features: usize,
    out_features: usize,
    rate: Exl3Rate,
    perm_mode: u32,
    packed_offset: u64,
) -> Run {
    // Must be cleared rather than set: the flag DISABLES the path under test.
    unsafe { std::env::remove_var("KAPLUMBA_DISABLE_MMA_PREFILL") };
    force_gemm_mma_variant(variant);
    let halfs = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let scratch =
        |bytes: usize| device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
    let input_buffer = halfs(input);
    let input_sign_buffer = halfs(input_signs);
    let output_sign_buffer = halfs(output_signs);
    let canary = out_features;
    // The shipped 128-row baseline issues 8x8 activation loads for discarded
    // tail rows. Give legacy and direct-A routes eight initialized padding
    // rows; the staged small-tile candidates receive a tight allocation.
    let padded_rows = if variant == GEMM_MMA_VARIANT_K4_32X64_2SG
        || variant == GEMM_MMA_VARIANT_K4_32X64_4SG
        || variant == GEMM_MMA_VARIANT_K4_32X32_4SG
        || variant == GEMM_MMA_VARIANT_K4_16X64_4SG
        || variant == GEMM_MMA_VARIANT_K4_16X64_8SG
        || variant == GEMM_MMA_VARIANT_K4_24X64_6SG
        || variant == GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A
        || variant == GEMM_MMA_VARIANT_K4_32X64_4SG_TAIL
        || variant == GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL
    {
        0
    } else {
        8
    };
    let transformed = scratch((queries + padded_rows) * in_features * size_of::<u16>());
    unsafe {
        std::ptr::write_bytes(
            transformed.contents() as *mut u8,
            0,
            (queries + padded_rows) * in_features * size_of::<u16>(),
        );
    }
    let raw = scratch((queries + 1) * out_features * size_of::<f32>());
    let output = scratch((queries + 1) * out_features * size_of::<u16>());
    unsafe {
        let raw_words = raw.contents() as *mut u32;
        for index in 0..canary {
            *raw_words.add(queries * out_features + index) = 0xDEAD_BEEF;
        }
        let out_words = output.contents() as *mut u16;
        for index in 0..canary {
            *out_words.add(queries * out_features + index) = 0x7E7E;
        }
        std::ptr::write_bytes(raw.contents() as *mut f32, 0, queries * out_features);
    }
    let mut encoder = MetalEncoder::new(queue).expect("Metal encoder");
    kernels
        .encode_gemm(
            &mut encoder,
            PrefillEncodeRequest {
                packed: packed_buffer,
                packed_offset,
                perm_mode,
                input: &input_buffer,
                input_signs: &input_sign_buffer,
                output_signs: &output_sign_buffer,
                transformed: &transformed,
                raw: &raw,
                output: &output,
                queries,
                in_features,
                out_features,
                rate,
                codebook: Exl3Codebook::Mcg,
            },
        )
        .expect("encode prefill GEMM");
    encoder
        .commit_stamped_and_wait("tile_mma_variant")
        .expect("commit stamped GEMM");
    let gpu_ms = encoder
        .take_gpu_stamps()
        .iter()
        .map(|stamp| stamp.own_ms)
        .sum();
    encoder.commit_and_wait().expect("close timestamp encoder");
    let dispatched = last_gemm_mma_variant();
    unsafe {
        let raw_words = raw.contents() as *const u32;
        for index in 0..canary {
            assert_eq!(
                *raw_words.add(queries * out_features + index),
                0xDEAD_BEEF,
                "[{}] the kernel stored output row {queries}, past the end of `raw`",
                variant_name(variant)
            );
        }
        let out_words = output.contents() as *const u16;
        for index in 0..canary {
            assert_eq!(
                *out_words.add(queries * out_features + index),
                0x7E7E,
                "[{}] the kernel overwrote the canary row of `output`",
                variant_name(variant)
            );
        }
    }
    let values = output.contents() as *const u16;
    let output_values = (0..queries * out_features)
        .map(|index| f16::from_bits(unsafe { *values.add(index) }).to_f32())
        .collect();
    force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
    Run {
        output: output_values,
        raw_bits: unsafe {
            std::slice::from_raw_parts(raw.contents() as *const u32, queries * out_features)
        }
        .to_vec(),
        dispatched,
        gpu_ms,
    }
}
#[test]
fn colmajor_regpipe_dispatches_and_preserves_raw_outputs() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    let rate = Exl3Rate::Integer(3);
    for (queries, k, n) in [
        (33, 256, 256),
        (41, 256, 256),
        (127, 256, 256),
        (128, 256, 256),
        (129, 256, 256),
        (757, 256, 256),
        (1024, 256, 256),
        (129, 5376, 21504),
        (129, 21504, 5376),
    ] {
        let input = activations(queries, k);
        let input_signs = signs(k, 3);
        let output_signs = signs(n, 5);
        let packed = packed_words((k / 16) * (n / 16), rate, 7);
        let baseline = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_128X64,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            k,
            n,
            rate,
            1,
        );
        let candidate = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_REGPIPE,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            k,
            n,
            rate,
            1,
        );
        assert_eq!(
            candidate.dispatched, GEMM_MMA_VARIANT_REGPIPE,
            "colmajor route did not select REGPIPE: q={queries} K={k} N={n}"
        );
        if let Some((i, (actual, expected))) = candidate
            .raw_bits
            .iter()
            .zip(&baseline.raw_bits)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            panic!(
                "colmajor REGPIPE raw FP32 changed: q={queries} K={k} N={n} element={i} actual={actual:#x} expected={expected:#x}"
            );
        }
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "colmajor REGPIPE finalized FP16 changed: q={queries} K={k} N={n}"
        );
    }
    // The slower research families retain their mode-1 fallback, and REGPIPE
    // remains ineligible for other bitrates.
    for (variant, rate) in [
        (GEMM_MMA_VARIANT_4SG, Exl3Rate::Integer(3)),
        (GEMM_MMA_VARIANT_REGPIPE_K32, Exl3Rate::Integer(3)),
        (GEMM_MMA_VARIANT_REGPIPE, Exl3Rate::Integer(4)),
    ] {
        let packed = packed_words(16 * 16, rate, 11);
        let candidate = run_layout(
            &kernels,
            variant,
            &packed,
            &activations(129, 256),
            &signs(256, 3),
            &signs(256, 5),
            129,
            256,
            256,
            rate,
            1,
        );
        assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_128X64);
    }
}
#[test]
fn k4_specialized_decode_dispatches_and_preserves_raw_and_final_bits() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    let rate = Exl3Rate::Integer(4);
    for (queries, in_features, out_features) in [
        (1, 256, 256),
        (7, 256, 256),
        (31, 256, 256),
        (33, 512, 256),
        (127, 512, 256),
        (129, 256, 256),
    ] {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 3);
        let output_signs = signs(out_features, 5);
        let payload = packed_words(
            (in_features / 16) * (out_features / 16),
            rate,
            (queries * 101 + in_features) as u64,
        );
        let mut packed = vec![0xA55A; 8];
        packed.extend_from_slice(&payload);
        packed.extend_from_slice(&[0x5AA5; 8]);
        let packed_offset = 8 * size_of::<u16>() as u64;
        let baseline = run_layout_with_offset(
            &kernels,
            GEMM_MMA_VARIANT_128X64,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
            packed_offset,
        );
        let candidate = run_layout_with_offset(
            &kernels,
            GEMM_MMA_VARIANT_K4_128X64,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
            packed_offset,
        );
        assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_128X64);
        assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_128X64);
        assert_eq!(
            candidate.raw_bits, baseline.raw_bits,
            "raw FP32 mismatch at Q={queries} K={in_features} N={out_features}"
        );
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final FP16 mismatch at Q={queries} K={in_features} N={out_features}"
        );
    }
    // Cover every K4 projection geometry in the installed manifest, including
    // both MLP expansions and contractions. Query 33 exercises a live second
    // 32-row tile while the 128-row MMA threadgroup retains its legacy tail.
    for (in_features, out_features) in [
        (5376, 2048),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ] {
        let queries = 33;
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 3);
        let output_signs = signs(out_features, 5);
        let payload = packed_words(
            (in_features / 16) * (out_features / 16),
            rate,
            (in_features * 17 + out_features) as u64,
        );
        let baseline = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_128X64,
            &payload,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        let candidate = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_128X64,
            &payload,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_128X64);
        assert_eq!(
            candidate.raw_bits, baseline.raw_bits,
            "K={in_features} N={out_features}"
        );
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final FP16 mismatch K={in_features} N={out_features}"
        );
    }
    // The specialization is valid only for the K4/MCG column-major model
    // layout. Every ineligible request must report the baseline it ran.
    for variant in [
        GEMM_MMA_VARIANT_K4_128X64,
        GEMM_MMA_VARIANT_K4_32X64_2SG,
        GEMM_MMA_VARIANT_K4_32X64_4SG,
        GEMM_MMA_VARIANT_K4_32X32_4SG,
        GEMM_MMA_VARIANT_K4_32X64_4SG_TAIL,
        GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL,
        GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A,
    ] {
        for (rate, perm_mode) in [(Exl3Rate::Integer(4), 0), (Exl3Rate::Integer(3), 1)] {
            let packed = packed_words(16 * 16, rate, 911);
            let fallback = run_layout(
                &kernels,
                variant,
                &packed,
                &activations(7, 256),
                &signs(256, 3),
                &signs(256, 5),
                7,
                256,
                256,
                rate,
                perm_mode,
            );
            assert_eq!(fallback.dispatched, GEMM_MMA_VARIANT_128X64);
        }
    }
    let q49_fallback = run_layout(
        &kernels,
        GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A,
        &packed_words(16 * 16, Exl3Rate::Integer(4), 912),
        &activations(49, 256),
        &signs(256, 3),
        &signs(256, 5),
        49,
        256,
        256,
        Exl3Rate::Integer(4),
        1,
    );
    assert_eq!(q49_fallback.dispatched, GEMM_MMA_VARIANT_128X64);
    clear_gemm_mma_variant();
}
fn assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(variant: u8) {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    // Unlike the legacy probes, shader compilation failure is fatal here.
    let _device = Device::system_default().expect("Metal device required for K4 tile test");
    let kernels = LinearKernels::new().expect("all K4 candidate pipelines must compile");
    let rate = Exl3Rate::Integer(4);
    for queries in [
        1usize, 7, 8, 9, 15, 16, 17, 28, 29, 31, 32, 33, 39, 40, 41, 43, 47, 48, 51, 63, 64, 65,
    ] {
        let (in_features, out_features) = (256, 256);
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 3);
        let output_signs = signs(out_features, 5);
        let payload = packed_words(16 * 16, rate, queries as u64 + 303);
        let mut packed = vec![0xA55A; 16];
        packed.extend_from_slice(&payload);
        packed.extend_from_slice(&[0x5AA5; 16]);
        let baseline = run_layout_with_offset(
            &kernels,
            GEMM_MMA_VARIANT_128X64,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
            32,
        );
        let candidate = run_layout_with_offset(
            &kernels,
            variant,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
            32,
        );
        assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_128X64);
        assert_eq!(candidate.dispatched, variant);
        assert_eq!(candidate.raw_bits, baseline.raw_bits, "Q={queries}");
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final FP16 mismatch Q={queries}"
        );
    }
    for (in_features, out_features) in [
        (5376, 2048),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ] {
        let queries = 33;
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 3);
        let output_signs = signs(out_features, 5);
        let packed = packed_words(
            (in_features / 16) * (out_features / 16),
            rate,
            (in_features * 19 + out_features) as u64,
        );
        let baseline = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_128X64,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        let candidate = run_layout(
            &kernels,
            variant,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        assert_eq!(candidate.dispatched, variant);
        assert_eq!(
            candidate.raw_bits, baseline.raw_bits,
            "K={in_features} N={out_features}"
        );
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final FP16 mismatch K={in_features} N={out_features}"
        );
    }
    clear_gemm_mma_variant();
}
#[test]
fn k4_32x64_two_group_tile_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_32X64_2SG,
    );
}
#[test]
fn k4_32x64_four_group_tile_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_32X64_4SG,
    );
}
#[test]
fn k4_16x64_small_group_tiles_preserve_bits_at_q14_q16() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    let shapes = [
        (5376usize, 2048usize),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ];
    let rate = Exl3Rate::Integer(4);
    for queries in [14usize, 16] {
        for &(in_features, out_features) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let payload = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                (in_features as u64).rotate_left(13) ^ out_features as u64 ^ queries as u64,
            );
            let mut packed = vec![0xA55A; 16];
            packed.extend_from_slice(&payload);
            packed.extend_from_slice(&[0x5AA5; 16]);
            let baseline = run_layout_with_offset(
                &kernels,
                GEMM_MMA_VARIANT_K4_32X64_4SG,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
                32,
            );
            assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
            for variant in [GEMM_MMA_VARIANT_K4_16X64_4SG, GEMM_MMA_VARIANT_K4_16X64_8SG] {
                let candidate = run_layout_with_offset(
                    &kernels,
                    variant,
                    &packed,
                    &input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                    1,
                    32,
                );
                assert_eq!(candidate.dispatched, variant);
                assert_eq!(
                    candidate.raw_bits, baseline.raw_bits,
                    "variant={variant} Q={queries} K={in_features} N={out_features}"
                );
                assert_eq!(
                    candidate.output, baseline.output,
                    "variant={variant} Q={queries} K={in_features} N={out_features}"
                );
            }
        }
    }
    let queries = 17usize;
    let in_features = 256usize;
    let out_features = 256usize;
    let input = activations(queries, in_features);
    let input_signs = signs(in_features, 7);
    let output_signs = signs(out_features, 5);
    let packed = packed_words(in_features / 16 * (out_features / 16), rate, 0x16_64_17);
    let fallback = run_layout(
        &kernels,
        GEMM_MMA_VARIANT_K4_16X64_4SG,
        &packed,
        &input,
        &input_signs,
        &output_signs,
        queries,
        in_features,
        out_features,
        rate,
        1,
    );
    assert_eq!(fallback.dispatched, GEMM_MMA_VARIANT_128X64);
    let fallback_8sg = run_layout(
        &kernels,
        GEMM_MMA_VARIANT_K4_16X64_8SG,
        &packed,
        &input,
        &input_signs,
        &output_signs,
        queries,
        in_features,
        out_features,
        rate,
        1,
    );
    assert_eq!(fallback_8sg.dispatched, GEMM_MMA_VARIANT_128X64);
    clear_gemm_mma_variant();
}

#[test]
fn k4_24x64_six_group_tile_preserves_bits_at_q24() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    let shapes = [
        (5376usize, 2048usize),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ];
    let queries = 24usize;
    let rate = Exl3Rate::Integer(4);
    for &(in_features, out_features) in &shapes {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let payload = packed_words(
            in_features / 16 * (out_features / 16),
            rate,
            (in_features as u64).rotate_left(23) ^ out_features as u64,
        );
        let mut packed = vec![0xA55A; 16];
        packed.extend_from_slice(&payload);
        packed.extend_from_slice(&[0x5AA5; 16]);
        let baseline = run_layout_with_offset(
            &kernels,
            GEMM_MMA_VARIANT_K4_32X64_4SG,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
            32,
        );
        assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
        for variant in [
            GEMM_MMA_VARIANT_K4_24X64_6SG,
            GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL,
            GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A,
        ] {
            let candidate = run_layout_with_offset(
                &kernels,
                variant,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
                32,
            );
            assert_eq!(candidate.dispatched, variant);
            assert_eq!(
                candidate.raw_bits, baseline.raw_bits,
                "variant={variant} raw mismatch K={in_features} N={out_features}"
            );
            assert_eq!(
                candidate.output, baseline.output,
                "variant={variant} final mismatch K={in_features} N={out_features}"
            );
        }
    }
    let fallback = run_layout(
        &kernels,
        GEMM_MMA_VARIANT_K4_24X64_6SG,
        &packed_words(16 * 16, rate, 0x24_25),
        &activations(25, 256),
        &signs(256, 7),
        &signs(256, 5),
        25,
        256,
        256,
        rate,
        1,
    );
    assert_eq!(fallback.dispatched, GEMM_MMA_VARIANT_128X64);
    for queries in [23usize, 25] {
        let fallback_direct_a = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A,
            &packed_words(16 * 16, rate, 0x24_00 + queries as u64),
            &activations(queries, 256),
            &signs(256, 7),
            &signs(256, 5),
            queries,
            256,
            256,
            rate,
            1,
        );
        assert_eq!(fallback_direct_a.dispatched, GEMM_MMA_VARIANT_128X64);
    }
    clear_gemm_mma_variant();
}
#[test]
#[ignore = "T5g32 Q24 24x64/6SG weighted A/B/A probe; no model load"]
fn k4_24x64_six_group_q24_probe() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let queries = 24usize;
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let make_weight_buffer = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let mut weighted_base = 0.0;
    let mut weighted_candidate = 0.0;
    let mut weighted_aa = 0.0;
    let total_weight = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
    for &(in_features, out_features, multiplicity) in &shapes {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let packed = packed_words(
            in_features / 16 * (out_features / 16),
            rate,
            (in_features as u64).rotate_left(29) ^ out_features as u64,
        );
        let packed_a = make_weight_buffer(&packed);
        let packed_b = make_weight_buffer(&packed);
        drop(packed);
        let run = |variant, weights: &Buffer| {
            run_layout_with_weight_buffer(
                &kernels,
                variant,
                &device,
                &queue,
                weights,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
                0,
            )
        };
        let mut base_times = Vec::with_capacity(10);
        let mut candidate_times = Vec::with_capacity(10);
        let mut aa = Vec::with_capacity(10);
        for sample in 0..10 {
            let (slot, other) = if sample % 2 == 0 {
                (&packed_a, &packed_b)
            } else {
                (&packed_b, &packed_a)
            };
            let before = run(GEMM_MMA_VARIANT_K4_32X64_4SG, slot);
            let candidate = run(GEMM_MMA_VARIANT_K4_24X64_6SG, other);
            let after = run(GEMM_MMA_VARIANT_K4_32X64_4SG, other);
            assert_eq!(before.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
            assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_24X64_6SG);
            assert_eq!(after.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
            assert_eq!(before.raw_bits, candidate.raw_bits);
            assert_eq!(before.output, candidate.output);
            assert_eq!(after.raw_bits, candidate.raw_bits);
            assert_eq!(after.output, candidate.output);
            let base_pair = (before.gpu_ms + after.gpu_ms) * 0.5;
            base_times.push(base_pair);
            candidate_times.push(candidate.gpu_ms);
            aa.push((before.gpu_ms - after.gpu_ms).abs() / base_pair * 100.0);
        }
        let base_ms = median(&mut base_times);
        let candidate_ms = median(&mut candidate_times);
        let aa_pct = median(&mut aa);
        weighted_base += multiplicity as f64 * base_ms;
        weighted_candidate += multiplicity as f64 * candidate_ms;
        weighted_aa += multiplicity as f64 * aa_pct;
        eprintln!(
            "T5g32-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},base_ms={base_ms:.6},candidate_ms={candidate_ms:.6},aa_pct={aa_pct:.3}"
        );
    }
    eprintln!(
        "T5g32-total,q={queries},base_ms={weighted_base:.3},candidate_ms={weighted_candidate:.3},gain_pct={:.3},weighted_aa_pct={:.3}",
        (weighted_base - weighted_candidate) / weighted_base * 100.0,
        weighted_aa / total_weight
    );
    clear_gemm_mma_variant();
}
#[test]
#[ignore = "T5g38 Q24 24x64 Direct-A vs staged 6SG weighted A/B/A probe; no model load"]
fn k4_24x64_direct_a_q24_probe() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let queries = 24usize;
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let make_weight_buffer = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    let mut weighted_base = 0.0;
    let mut weighted_candidate = 0.0;
    let mut weighted_aa = 0.0;
    let total_weight = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
    for &(in_features, out_features, multiplicity) in &shapes {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let packed = packed_words(
            in_features / 16 * (out_features / 16),
            rate,
            (in_features as u64).rotate_left(29) ^ out_features as u64,
        );
        let packed_a = make_weight_buffer(&packed);
        let packed_b = make_weight_buffer(&packed);
        drop(packed);
        let run = |variant, weights: &Buffer| {
            run_layout_with_weight_buffer(
                &kernels,
                variant,
                &device,
                &queue,
                weights,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
                0,
            )
        };
        let mut base_times = Vec::with_capacity(10);
        let mut candidate_times = Vec::with_capacity(10);
        let mut aa = Vec::with_capacity(10);
        for sample in 0..10 {
            let (slot, other) = if sample % 2 == 0 {
                (&packed_a, &packed_b)
            } else {
                (&packed_b, &packed_a)
            };
            let before = run(GEMM_MMA_VARIANT_K4_24X64_6SG, slot);
            let candidate = run(GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A, other);
            let after = run(GEMM_MMA_VARIANT_K4_24X64_6SG, other);
            assert_eq!(before.dispatched, GEMM_MMA_VARIANT_K4_24X64_6SG);
            assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_24X64_6SG_DIRECT_A);
            assert_eq!(after.dispatched, GEMM_MMA_VARIANT_K4_24X64_6SG);
            assert_eq!(before.raw_bits, candidate.raw_bits);
            assert_eq!(before.output, candidate.output);
            assert_eq!(after.raw_bits, candidate.raw_bits);
            assert_eq!(after.output, candidate.output);
            let base_pair = (before.gpu_ms + after.gpu_ms) * 0.5;
            base_times.push(base_pair);
            candidate_times.push(candidate.gpu_ms);
            aa.push((before.gpu_ms - after.gpu_ms).abs() / base_pair * 100.0);
        }
        let base_ms = median(&mut base_times);
        let candidate_ms = median(&mut candidate_times);
        let aa_pct = median(&mut aa);
        weighted_base += multiplicity as f64 * base_ms;
        weighted_candidate += multiplicity as f64 * candidate_ms;
        weighted_aa += multiplicity as f64 * aa_pct;
        eprintln!(
            "T5g38-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},base_ms={base_ms:.6},candidate_ms={candidate_ms:.6},aa_pct={aa_pct:.3}"
        );
    }
    eprintln!(
        "T5g38-total,q={queries},base_ms={weighted_base:.3},candidate_ms={weighted_candidate:.3},gain_pct={:.3},weighted_aa_pct={:.3}",
        (weighted_base - weighted_candidate) / weighted_base * 100.0,
        weighted_aa / total_weight
    );
    clear_gemm_mma_variant();
}

#[test]
#[ignore = "T5g34 model-like 16x64 8SG vs 4SG A/B/A probe; no model load"]
fn k4_16x64_eight_group_q14_q16_probe() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let make_weight_buffer = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    for queries in [14usize, 16] {
        let mut weighted_base = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa = 0.0;
        let total_weight = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let packed = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                (in_features as u64).rotate_left(13) ^ out_features as u64,
            );
            let packed_a = make_weight_buffer(&packed);
            let packed_b = make_weight_buffer(&packed);
            drop(packed);
            let run = |variant, weights: &Buffer| {
                run_layout_with_weight_buffer(
                    &kernels,
                    variant,
                    &device,
                    &queue,
                    weights,
                    &input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                    1,
                    0,
                )
            };
            let mut base_times = Vec::with_capacity(10);
            let mut candidate_times = Vec::with_capacity(10);
            let mut aa = Vec::with_capacity(10);
            for sample in 0..10 {
                let (slot, other) = if sample % 2 == 0 {
                    (&packed_a, &packed_b)
                } else {
                    (&packed_b, &packed_a)
                };
                let before = run(GEMM_MMA_VARIANT_K4_16X64_4SG, slot);
                let candidate = run(GEMM_MMA_VARIANT_K4_16X64_8SG, other);
                let after = run(GEMM_MMA_VARIANT_K4_16X64_4SG, other);
                assert_eq!(before.dispatched, GEMM_MMA_VARIANT_K4_16X64_4SG);
                assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_16X64_8SG);
                assert_eq!(after.dispatched, GEMM_MMA_VARIANT_K4_16X64_4SG);
                assert_eq!(before.raw_bits, candidate.raw_bits);
                assert_eq!(before.output, candidate.output);
                assert_eq!(after.raw_bits, candidate.raw_bits);
                assert_eq!(after.output, candidate.output);
                let base_pair = (before.gpu_ms + after.gpu_ms) * 0.5;
                base_times.push(base_pair);
                candidate_times.push(candidate.gpu_ms);
                aa.push((before.gpu_ms - after.gpu_ms).abs() / base_pair * 100.0);
                eprintln!(
                    "T5g34,q={queries},k={in_features},n={out_features},mult={multiplicity},sample={sample},base_ms={:.6},candidate_ms={:.6},after_ms={:.6}",
                    before.gpu_ms, candidate.gpu_ms, after.gpu_ms
                );
            }
            let base_ms = median(&mut base_times);
            let candidate_ms = median(&mut candidate_times);
            let aa_pct = median(&mut aa);
            weighted_base += multiplicity as f64 * base_ms;
            weighted_candidate += multiplicity as f64 * candidate_ms;
            weighted_aa += multiplicity as f64 * aa_pct;
            eprintln!(
                "T5g34-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},base_ms={base_ms:.6},candidate_ms={candidate_ms:.6},aa_pct={aa_pct:.3}"
            );
        }
        eprintln!(
            "T5g34-total,q={queries},base_ms={weighted_base:.3},candidate_ms={weighted_candidate:.3},gain_pct={:.3},weighted_aa_pct={:.3}",
            (weighted_base - weighted_candidate) / weighted_base * 100.0,
            weighted_aa / total_weight
        );
    }
    clear_gemm_mma_variant();
}

#[test]
#[ignore = "T5g42 16x64/8SG vs chat 32x64/4SG A/B/A probe; no model load"]
fn k4_16x64_eight_group_vs_chat_route_probe() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let make_weight_buffer = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    for queries in [14usize, 16] {
        let mut weighted_base = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa = 0.0;
        let total_weight = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let packed = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                (in_features as u64).rotate_left(13) ^ out_features as u64,
            );
            let packed_a = make_weight_buffer(&packed);
            let packed_b = make_weight_buffer(&packed);
            drop(packed);
            let run = |variant, weights: &Buffer| {
                run_layout_with_weight_buffer(
                    &kernels,
                    variant,
                    &device,
                    &queue,
                    weights,
                    &input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                    1,
                    0,
                )
            };
            let mut base_times = Vec::with_capacity(10);
            let mut candidate_times = Vec::with_capacity(10);
            let mut aa = Vec::with_capacity(10);
            for sample in 0..10 {
                let (slot, other) = if sample % 2 == 0 {
                    (&packed_a, &packed_b)
                } else {
                    (&packed_b, &packed_a)
                };
                let before = run(GEMM_MMA_VARIANT_K4_32X64_4SG, slot);
                let candidate = run(GEMM_MMA_VARIANT_K4_16X64_8SG, other);
                let after = run(GEMM_MMA_VARIANT_K4_32X64_4SG, other);
                assert_eq!(before.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
                assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_16X64_8SG);
                assert_eq!(after.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
                assert_eq!(before.raw_bits, candidate.raw_bits);
                assert_eq!(before.output, candidate.output);
                assert_eq!(after.raw_bits, candidate.raw_bits);
                assert_eq!(after.output, candidate.output);
                let base_pair = (before.gpu_ms + after.gpu_ms) * 0.5;
                base_times.push(base_pair);
                candidate_times.push(candidate.gpu_ms);
                aa.push((before.gpu_ms - after.gpu_ms).abs() / base_pair * 100.0);
                eprintln!(
                    "T5g42,q={queries},k={in_features},n={out_features},mult={multiplicity},sample={sample},base_ms={:.6},candidate_ms={:.6},after_ms={:.6}",
                    before.gpu_ms, candidate.gpu_ms, after.gpu_ms
                );
            }
            let base_ms = median(&mut base_times);
            let candidate_ms = median(&mut candidate_times);
            let aa_pct = median(&mut aa);
            weighted_base += multiplicity as f64 * base_ms;
            weighted_candidate += multiplicity as f64 * candidate_ms;
            weighted_aa += multiplicity as f64 * aa_pct;
            eprintln!(
                "T5g42-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},base_ms={base_ms:.6},candidate_ms={candidate_ms:.6},aa_pct={aa_pct:.3}"
            );
        }
        eprintln!(
            "T5g42-total,q={queries},base_ms={weighted_base:.3},candidate_ms={weighted_candidate:.3},gain_pct={:.3},weighted_aa_pct={:.3}",
            (weighted_base - weighted_candidate) / weighted_base * 100.0,
            weighted_aa / total_weight
        );
    }
    clear_gemm_mma_variant();
}
/// Q1: the id the dispatch reports must be the id that was forced -- after
/// the eligibility gate, so a forced regpipe on an ineligible rate reports
/// `128x64`, which is what ran.
#[test]
fn forced_variant_is_what_dispatches() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    let (queries, in_features, out_features) = (129, 128, 128);
    let input = activations(queries, in_features);
    let input_signs = signs(in_features, 3);
    let output_signs = signs(out_features, 5);
    // Eligible rate: every variant must dispatch itself.
    let eligible_rate = Exl3Rate::Integer(3);
    let tiles = (in_features / 16) * (out_features / 16);
    let packed = packed_words(tiles, eligible_rate, 7);
    for variant in VARIANTS {
        let run = run(
            &kernels,
            variant,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            eligible_rate,
        );
        assert_eq!(
            run.dispatched,
            variant,
            "forced {} but the dispatch reported {}",
            variant_name(variant),
            variant_name(run.dispatched)
        );
    }
    // Ineligible rate: the research host gate (`perm_mode != 1 && rate ==
    // Integer(3) && codebook == Mcg`) excludes anything but 3 bpw, so all
    // three research variants -- 4sg included, whose body carries only the
    // folded-MCG arm -- must fall back to the baseline rather than run a
    // kernel its gate would never send it.
    let ineligible_rate = Exl3Rate::Integer(4);
    let packed = packed_words(tiles, ineligible_rate, 11);
    for variant in VARIANTS {
        let run = run(
            &kernels,
            variant,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            ineligible_rate,
        );
        let expected = if variant == GEMM_MMA_VARIANT_4SG
            || variant == GEMM_MMA_VARIANT_REGPIPE
            || variant == GEMM_MMA_VARIANT_REGPIPE_K32
        {
            GEMM_MMA_VARIANT_128X64
        } else {
            variant
        };
        assert_eq!(
            run.dispatched,
            expected,
            "at 4 bpw, forced {} must resolve to {}",
            variant_name(variant),
            variant_name(expected)
        );
    }
    clear_gemm_mma_variant();
}
/// Q2: every variant against the forced baseline, on random packed bytes
/// where the arithmetic is the only thing that can differ.
#[test]
fn variants_match_the_baseline() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    // 3 bpw keeps every variant in its eligible arm, so what is measured here
    // is the arithmetic and not the fallback. A second pass at 2 bpw covers
    // all three research variants' host gate (the folded-MCG arm is 3 bpw
    // only, so none of them may dispatch there).
    for rate in [Exl3Rate::Integer(3), Exl3Rate::Integer(2)] {
        for (queries, in_features, out_features) in SHAPES {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 3);
            let output_signs = signs(out_features, 5);
            let tiles = (in_features / 16) * (out_features / 16);
            let packed = packed_words(tiles, rate, (queries * 131 + in_features) as u64);
            let baseline = run(
                &kernels,
                GEMM_MMA_VARIANT_128X64,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
            );
            assert_eq!(
                baseline.dispatched, GEMM_MMA_VARIANT_128X64,
                "the baseline reference itself did not dispatch"
            );
            // A comparison against an all-zero buffer proves nothing; the
            // random data must actually produce an answer.
            let peak = baseline
                .output
                .iter()
                .fold(0.0_f32, |peak, value| peak.max(value.abs()));
            assert!(
                peak > 0.0,
                "[{rate:?}] degenerate baseline output on {queries}x{in_features}x{out_features}"
            );
            for variant in VARIANTS {
                let candidate = run(
                    &kernels,
                    variant,
                    &packed,
                    &input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                );
                // The research host gate admits 3 bpw only, so at 2 bpw all
                // three research variants resolve to the baseline. Comparing
                // that fallback against the baseline would be
                // baseline-vs-baseline, i.e. vacuous -- the fallback itself is
                // asserted in `forced_variant_is_what_dispatches`, so here it
                // is skipped rather than counted as coverage.
                let gate_admits =
                    variant == GEMM_MMA_VARIANT_128X64 || matches!(rate, Exl3Rate::Integer(3));
                let expected = if gate_admits {
                    variant
                } else {
                    GEMM_MMA_VARIANT_128X64
                };
                assert_eq!(
                    candidate.dispatched,
                    expected,
                    "[{rate:?}] forced {} resolved to {}",
                    variant_name(variant),
                    variant_name(candidate.dispatched)
                );
                if candidate.dispatched != variant {
                    continue;
                }
                assert_eq!(
                    candidate.output.len(),
                    baseline.output.len(),
                    "[{rate:?}] {} produced a different element count",
                    variant_name(variant)
                );
                let mut worst = 0.0_f32;
                let mut first = None;
                for (index, (actual, expected)) in candidate
                    .output
                    .iter()
                    .zip(baseline.output.iter())
                    .enumerate()
                {
                    let error = (actual - expected).abs() / peak;
                    if error > worst {
                        worst = error;
                        first = Some(index);
                    }
                }
                assert_eq!(
                    worst,
                    0.0,
                    "[{rate:?}] {} diverged from the baseline: worst normalised error \
                     {worst:e} at flat index {:?} of {} ({queries}x{in_features}x{out_features})",
                    variant_name(variant),
                    first,
                    baseline.output.len()
                );
            }
        }
    }
    clear_gemm_mma_variant();
}
/// The default (nothing forced, no flag set) must be the shipped 128x64 tile.
/// Without this, a change that made `AUTO` resolve to a research variant would
/// ship behind flags nobody set.
#[test]
fn auto_selection_defaults_to_the_shipped_tile() {
    // T4 measured `regpipe` +4.7% GEMM at 614 tokens and bit-identical output,
    // so it is now the default for the eligible (MCG-3bpw) arm; the original
    // `linear_gemm_mma` is reachable only via the research-gate fallback or
    // `KAPLUMBA_MMA_128X64` (the A/B control).
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kernels) = kernels() else { return };
    unsafe {
        std::env::remove_var("KAPLUMBA_DISABLE_MMA_PREFILL");
        std::env::remove_var("KAPLUMBA_MMA_4SG");
        std::env::remove_var("KAPLUMBA_K4_SMALL_PREFILL");
        std::env::remove_var("KAPLUMBA_REGPIPE_K32");
        std::env::remove_var("KAPLUMBA_REGPIPE");
        std::env::remove_var("KAPLUMBA_MMA_128X64");
    };
    clear_gemm_mma_variant();
    let (queries, in_features, out_features) = (129, 128, 128);
    let input = activations(queries, in_features);
    let input_signs = signs(in_features, 3);
    let output_signs = signs(out_features, 5);
    let rate = Exl3Rate::Integer(3);
    let tiles = (in_features / 16) * (out_features / 16);
    let packed = packed_words(tiles, rate, 3);
    let run = run(
        &kernels,
        kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO,
        &packed,
        &input,
        &input_signs,
        &output_signs,
        queries,
        in_features,
        out_features,
        rate,
    );
    assert_eq!(
        run.dispatched, GEMM_MMA_VARIANT_REGPIPE,
        "with no override and no flag, the eligible MCG-3bpw arm must dispatch \
         the T4-measured regpipe tile (not the original linear_gemm_mma)"
    );
    let rate = Exl3Rate::Integer(4);
    let packed = packed_words(16 * 16, rate, 71);
    let run = run_layout(
        &kernels,
        kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO,
        &packed,
        &activations(7, 256),
        &signs(256, 3),
        &signs(256, 5),
        7,
        256,
        256,
        rate,
        1,
    );
    assert_eq!(
        run.dispatched, GEMM_MMA_VARIANT_128X64,
        "the K4 specialization must remain off by default"
    );
}
/// Child-process probe: `run` below is spawned by
/// `env_flags_reach_the_dispatch`, with `T4_EXPECT_VARIANT` set. Ignored so
/// the normal `cargo test` run does not execute it with no expectation.
#[test]
#[ignore = "re-exec probe: needs T4_EXPECT_VARIANT and a fresh process"]
fn probe_env_flag_selection() {
    unsafe { std::env::remove_var("KAPLUMBA_DISABLE_MMA_PREFILL") };
    clear_gemm_mma_variant();
    let expected: u8 = std::env::var("T4_EXPECT_VARIANT")
        .expect("probe must be run with T4_EXPECT_VARIANT")
        .parse()
        .expect("T4_EXPECT_VARIANT is a variant id");
    let Some(kernels) = kernels() else { return };
    let rate = std::env::var("T4_TEST_RATE")
        .ok()
        .and_then(|value| value.parse::<u8>().ok())
        .unwrap_or(3);
    let queries = std::env::var("T4_TEST_QUERIES")
        .expect("probe must be run with T4_TEST_QUERIES")
        .parse::<usize>()
        .expect("T4_TEST_QUERIES is a row count");
    let (queries, in_features, out_features, rate, perm_mode) = if rate == 4 {
        (queries, 256, 256, Exl3Rate::Integer(4), 1)
    } else {
        (queries, 128, 128, Exl3Rate::Integer(3), 0)
    };
    let input = activations(queries, in_features);
    let input_signs = signs(in_features, 3);
    let output_signs = signs(out_features, 5);
    let tiles = (in_features / 16) * (out_features / 16);
    let packed = packed_words(tiles, rate, 5);
    let run = run_layout(
        &kernels,
        kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO,
        &packed,
        &input,
        &input_signs,
        &output_signs,
        queries,
        in_features,
        out_features,
        rate,
        perm_mode,
    );
    assert_eq!(
        run.dispatched,
        expected,
        "env-flag selection resolved to {} ({}), expected {} ({})",
        variant_name(run.dispatched),
        run.dispatched,
        variant_name(expected),
        expected
    );
    if rate == Exl3Rate::Integer(4) && expected == GEMM_MMA_VARIANT_K4_16X64_8SG {
        let baseline = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_32X64_4SG,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            perm_mode,
        );
        assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
        assert_eq!(run.raw_bits, baseline.raw_bits, "env-selected raw output");
        assert_eq!(run.output, baseline.output, "env-selected finalized output");
    }
}
/// Q3: `env_flag` memoises on first read, so the only honest way to check the
/// env arm of the resolution is a process that has never read it. This
/// re-execs this very binary as that process.
#[test]
fn env_flags_reach_the_dispatch() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    if metal::Device::system_default().is_none() {
        eprintln!("no Metal device; skipping");
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    // (flag, expected variant id) -- the ids, not the names, because the child
    // asserts against the same constants exported from `linear`.
    let cases: [(&str, u8, u8, usize, bool); 8] = [
        ("KAPLUMBA_MMA_4SG", GEMM_MMA_VARIANT_4SG, 3, 129, false),
        (
            "KAPLUMBA_REGPIPE_K32",
            GEMM_MMA_VARIANT_REGPIPE_K32,
            3,
            129,
            false,
        ),
        ("KAPLUMBA_REGPIPE", GEMM_MMA_VARIANT_REGPIPE, 3, 129, false),
        (
            "KAPLUMBA_K4_SMALL_PREFILL",
            GEMM_MMA_VARIANT_K4_128X64,
            4,
            33,
            false,
        ),
        (
            "KAPLUMBA_K4_16X64_8SG",
            GEMM_MMA_VARIANT_K4_16X64_8SG,
            4,
            15,
            false,
        ),
        (
            "KAPLUMBA_K4_16X64_8SG",
            GEMM_MMA_VARIANT_K4_32X64_4SG,
            4,
            17,
            true,
        ),
        (
            "KAPLUMBA_K4_32X64_4SG",
            GEMM_MMA_VARIANT_K4_32X64_4SG,
            4,
            33,
            false,
        ),
        (
            "KAPLUMBA_K4_32X64_4SG",
            GEMM_MMA_VARIANT_128X64,
            3,
            129,
            false,
        ),
    ];
    for (flag, expected, rate, queries, chat_fallback) in cases {
        let mut command = std::process::Command::new(&exe);
        command
            .arg("probe_env_flag_selection")
            .arg("--exact")
            .arg("--ignored")
            .arg("--nocapture")
            .arg("--test-threads=1")
            .env("T4_EXPECT_VARIANT", expected.to_string())
            .env("T4_TEST_RATE", rate.to_string())
            .env("T4_TEST_QUERIES", queries.to_string())
            // Strip every variant switch first so an ambient shell export
            // cannot make the child's AUTO arm resolve to something this case
            // did not ask for, then set the one under test.
            .env_remove("KAPLUMBA_DISABLE_MMA_PREFILL")
            .env_remove("KAPLUMBA_MMA_4SG")
            .env_remove("KAPLUMBA_K4_SMALL_PREFILL")
            .env_remove("KAPLUMBA_K4_16X64_8SG")
            .env_remove("KAPLUMBA_K4_32X64_4SG")
            .env_remove("KAPLUMBA_REGPIPE_K32")
            .env_remove("KAPLUMBA_REGPIPE");
        if chat_fallback {
            command.env("KAPLUMBA_K4_32X64_4SG", "1");
        }
        command.env(flag, "1");
        let output = command.output().expect("spawn probe");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{flag}=1: probe child failed (status {})\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}",
            output.status
        );
        assert!(
            stdout.contains("1 passed") || stderr.contains("1 passed"),
            "{flag}=1: probe child did not run its assertion\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}"
        );
    }
}
#[test]
fn k4_32x32_four_group_tile_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_32X32_4SG,
    );
}
#[test]
fn k4_32x64_four_group_tail_skip_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_32X64_4SG_TAIL,
    );
}
#[test]
fn k4_64x64_eight_group_tail_skip_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL,
    );
}
#[test]
fn k4_64x64_direct_a_preserves_bits_on_query_and_projection_tails() {
    assert_k4_32x64_variant_preserves_bits_on_query_and_projection_tails(
        GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A,
    );
}
#[test]
fn k4_64x64_direct_a_matches_short_batch_shapes() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let kernels = LinearKernels::new().expect("K4 direct-A pipeline must compile");
    let rate = Exl3Rate::Integer(4);
    let shapes = [
        (5376usize, 2048usize),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ];
    for queries in [28usize, 29] {
        for &(in_features, out_features) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 3);
            let output_signs = signs(out_features, 5);
            let packed = packed_words(
                (in_features / 16) * (out_features / 16),
                rate,
                (in_features * 19 + out_features + queries) as u64,
            );
            let baseline = run_layout(
                &kernels,
                GEMM_MMA_VARIANT_K4_32X64_4SG,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
            );
            let candidate = run_layout(
                &kernels,
                GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
            );
            assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
            assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
            assert_eq!(
                candidate.raw_bits, baseline.raw_bits,
                "Q={queries} K={in_features} N={out_features}"
            );
            assert!(
                candidate
                    .output
                    .iter()
                    .zip(&baseline.output)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "FP16 mismatch Q={queries} K={in_features} N={out_features}"
            );
        }
    }
}
#[test]
fn k4_32x64_four_group_matches_k4_baseline_short_batch_shapes() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let kernels = LinearKernels::new().expect("K4 tile pipelines must compile");
    let rate = Exl3Rate::Integer(4);
    let shapes = [
        (5376usize, 2048usize),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ];
    for queries in [28usize, 29] {
        for &(in_features, out_features) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 3);
            let output_signs = signs(out_features, 5);
            let packed = packed_words(
                (in_features / 16) * (out_features / 16),
                rate,
                (in_features * 29 + out_features + queries) as u64,
            );
            let baseline = run_layout(
                &kernels,
                GEMM_MMA_VARIANT_K4_128X64,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
            );
            let candidate = run_layout(
                &kernels,
                GEMM_MMA_VARIANT_K4_32X64_4SG,
                &packed,
                &input,
                &input_signs,
                &output_signs,
                queries,
                in_features,
                out_features,
                rate,
                1,
            );
            assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_128X64);
            assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
            assert_eq!(
                candidate.raw_bits, baseline.raw_bits,
                "Q={queries} K={in_features} N={out_features}"
            );
            assert!(
                candidate
                    .output
                    .iter()
                    .zip(&baseline.output)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "FP16 mismatch Q={queries} K={in_features} N={out_features}"
            );
        }
    }
}
#[test]
#[ignore = "T5g13 isolated direct-A GPU timing probe; no model load"]
fn k4_64x64_direct_a_ab_probe_q33_5376x4096() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let (queries, in_features, out_features) = (33usize, 5376usize, 4096usize);
    let rate = Exl3Rate::Integer(4);
    let packed = packed_words(in_features / 16 * out_features / 16, rate, 0xD1A);
    let input = activations(queries, in_features);
    let input_signs = signs(in_features, 7);
    let output_signs = signs(out_features, 5);
    let time = |variant| {
        let run = run_layout(
            &kernels,
            variant,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        assert_eq!(run.dispatched, variant);
        run.gpu_ms
    };
    let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL);
    let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
    let mut pairs = Vec::with_capacity(10);
    for _ in 0..10 {
        let before = time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL);
        let candidate = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
        let after = time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL);
        pairs.push((before, candidate, after));
    }
    let mut gains = pairs
        .iter()
        .map(|(before, candidate, after)| {
            ((before + after) * 0.5 - candidate) / ((before + after) * 0.5) * 100.0
        })
        .collect::<Vec<_>>();
    let mut aa_deltas = pairs
        .iter()
        .map(|(before, _, after)| (before - after).abs() / ((before + after) * 0.5) * 100.0)
        .collect::<Vec<_>>();
    gains.sort_by(f64::total_cmp);
    aa_deltas.sort_by(f64::total_cmp);
    eprintln!(
        "K4 direct-A Q={queries} K={in_features} N={out_features}: pairs_ms={pairs:?} gain_pct={gains:?} A/A_pct={aa_deltas:?} medians gain={:.2}% A/A={:.2}%",
        gains[gains.len() / 2],
        aa_deltas[aa_deltas.len() / 2],
    );
}
#[test]
#[ignore = "T5g17 cache-distinct full-shape K4 Direct-A probe; no model load"]
fn k4_64x64_direct_a_cache_distinct_weighted_ab_probe() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    for queries in [33usize, 34, 39, 43, 51] {
        let mut weighted_baseline = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa_spread = 0.0;
        let mut max_aa_median = 0.0f64;
        let mut shape_results = Vec::new();
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let make_half_buffer = |values: &[u16]| {
                device.new_buffer_with_data(
                    values.as_ptr() as *const c_void,
                    size_of_val(values) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let input_buffer = make_half_buffer(&input);
            let input_sign_buffer = make_half_buffer(&input_signs);
            let output_sign_buffer = make_half_buffer(&output_signs);
            let scratch = |bytes: usize| {
                device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
            };
            let transformed = scratch((queries + 8) * in_features * size_of::<u16>());
            let raw = scratch(queries * out_features * size_of::<f32>());
            let output = scratch(queries * out_features * size_of::<u16>());
            let time = |variant, seed| {
                let packed = packed_words(
                    in_features / 16 * (out_features / 16),
                    rate,
                    seed ^ (in_features as u64).rotate_left(7) ^ out_features as u64,
                );
                let packed_buffer = make_half_buffer(&packed);
                force_gemm_mma_variant(variant);
                let mut encoder = MetalEncoder::new(&queue).expect("MetalEncoder");
                kernels
                    .encode_gemm(
                        &mut encoder,
                        PrefillEncodeRequest {
                            packed: &packed_buffer,
                            packed_offset: 0,
                            perm_mode: 1,
                            input: &input_buffer,
                            input_signs: &input_sign_buffer,
                            output_signs: &output_sign_buffer,
                            transformed: &transformed,
                            raw: &raw,
                            output: &output,
                            queries,
                            in_features,
                            out_features,
                            rate,
                            codebook: Exl3Codebook::Mcg,
                        },
                    )
                    .expect("encode K4 GEMM");
                encoder
                    .commit_stamped_and_wait("k4_direct_a_weighted")
                    .expect("submit stamped GEMM");
                let stamps = encoder.take_gpu_stamps();
                encoder.commit_and_wait().expect("close timestamp encoder");
                assert_eq!(last_gemm_mma_variant(), variant);
                stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>()
            };
            let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL, 1);
            let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, 2);
            let mut before = Vec::with_capacity(10);
            let mut candidate = Vec::with_capacity(10);
            let mut after = Vec::with_capacity(10);
            for sample in 0..10u64 {
                let seed = (queries as u64) << 48 | (in_features as u64) << 24 | sample * 3;
                before.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL, seed));
                candidate.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, seed + 1));
                after.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_TAIL, seed + 2));
            }
            let mut baseline_values = before.iter().chain(&after).copied().collect::<Vec<_>>();
            baseline_values.sort_by(f64::total_cmp);
            candidate.sort_by(f64::total_cmp);
            let baseline_median = baseline_values[baseline_values.len() / 2];
            let candidate_median = candidate[candidate.len() / 2];
            let mut aa_deltas = before
                .iter()
                .zip(&after)
                .map(|(a, b)| (a - b).abs() / ((a + b) * 0.5) * 100.0)
                .collect::<Vec<_>>();
            aa_deltas.sort_by(f64::total_cmp);
            let aa_median = aa_deltas[aa_deltas.len() / 2];
            weighted_baseline += multiplicity as f64 * baseline_median;
            weighted_candidate += multiplicity as f64 * candidate_median;
            weighted_aa_spread += multiplicity as f64 * aa_median;
            max_aa_median = max_aa_median.max(aa_median);
            shape_results.push((
                in_features,
                out_features,
                multiplicity,
                baseline_median,
                candidate_median,
                aa_median,
            ));
        }
        let gain = (weighted_baseline - weighted_candidate) / weighted_baseline * 100.0;
        eprintln!(
            "K4 direct-A cache-distinct weighted Q={queries}: baseline={weighted_baseline:.3} ms candidate={weighted_candidate:.3} ms gain={gain:.2}% weighted_shape_A/A_spread={:.2}% max_shape_A/A_median={max_aa_median:.2}% per_shape={shape_results:?}",
            weighted_aa_spread / shapes.iter().map(|shape| shape.2).sum::<usize>() as f64
        );
        force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
    }
}
#[test]
#[ignore = "T5g17 cache-distinct Q28/29 Direct-A vs 32x64 probe; no model load"]
fn k4_64x64_direct_a_short_cache_distinct_weighted_ab_probe() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    for queries in [28usize, 29] {
        let mut weighted_baseline = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa_spread = 0.0;
        let mut max_aa_median = 0.0f64;
        let mut shape_results = Vec::new();
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let make_half_buffer = |values: &[u16]| {
                device.new_buffer_with_data(
                    values.as_ptr() as *const c_void,
                    size_of_val(values) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let input_buffer = make_half_buffer(&input);
            let input_sign_buffer = make_half_buffer(&input_signs);
            let output_sign_buffer = make_half_buffer(&output_signs);
            let scratch = |bytes: usize| {
                device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
            };
            let transformed = scratch((queries + 8) * in_features * size_of::<u16>());
            let raw = scratch(queries * out_features * size_of::<f32>());
            let output = scratch(queries * out_features * size_of::<u16>());
            let time = |variant, seed| {
                let packed = packed_words(
                    in_features / 16 * (out_features / 16),
                    rate,
                    seed ^ (in_features as u64).rotate_left(7) ^ out_features as u64,
                );
                let packed_buffer = make_half_buffer(&packed);
                force_gemm_mma_variant(variant);
                let mut encoder = MetalEncoder::new(&queue).expect("MetalEncoder");
                kernels
                    .encode_gemm(
                        &mut encoder,
                        PrefillEncodeRequest {
                            packed: &packed_buffer,
                            packed_offset: 0,
                            perm_mode: 1,
                            input: &input_buffer,
                            input_signs: &input_sign_buffer,
                            output_signs: &output_sign_buffer,
                            transformed: &transformed,
                            raw: &raw,
                            output: &output,
                            queries,
                            in_features,
                            out_features,
                            rate,
                            codebook: Exl3Codebook::Mcg,
                        },
                    )
                    .expect("encode K4 GEMM");
                encoder
                    .commit_stamped_and_wait("k4_direct64_short_weighted")
                    .expect("submit stamped GEMM");
                let stamps = encoder.take_gpu_stamps();
                encoder.commit_and_wait().expect("close timestamp encoder");
                assert_eq!(last_gemm_mma_variant(), variant);
                stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>()
            };
            let _ = time(GEMM_MMA_VARIANT_K4_32X64_4SG, 1);
            let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, 2);
            let mut before = Vec::with_capacity(10);
            let mut candidate = Vec::with_capacity(10);
            let mut after = Vec::with_capacity(10);
            for sample in 0..10u64 {
                let seed = (queries as u64) << 48 | (in_features as u64) << 24 | sample * 3;
                before.push(time(GEMM_MMA_VARIANT_K4_32X64_4SG, seed));
                candidate.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, seed + 1));
                after.push(time(GEMM_MMA_VARIANT_K4_32X64_4SG, seed + 2));
            }
            let mut baseline_values = before.iter().chain(&after).copied().collect::<Vec<_>>();
            baseline_values.sort_by(f64::total_cmp);
            candidate.sort_by(f64::total_cmp);
            let baseline_median = baseline_values[baseline_values.len() / 2];
            let candidate_median = candidate[candidate.len() / 2];
            let mut aa_deltas = before
                .iter()
                .zip(&after)
                .map(|(a, b)| (a - b).abs() / ((a + b) * 0.5) * 100.0)
                .collect::<Vec<_>>();
            aa_deltas.sort_by(f64::total_cmp);
            let aa_median = aa_deltas[aa_deltas.len() / 2];
            weighted_baseline += multiplicity as f64 * baseline_median;
            weighted_candidate += multiplicity as f64 * candidate_median;
            weighted_aa_spread += multiplicity as f64 * aa_median;
            max_aa_median = max_aa_median.max(aa_median);
            shape_results.push((
                in_features,
                out_features,
                multiplicity,
                baseline_median,
                candidate_median,
                aa_median,
            ));
        }
        let gain = (weighted_baseline - weighted_candidate) / weighted_baseline * 100.0;
        eprintln!(
            "K4 direct64-vs-32 cache-distinct weighted Q={queries}: baseline={weighted_baseline:.3} ms candidate={weighted_candidate:.3} ms gain={gain:.2}% weighted_shape_A/A_spread={:.2}% max_shape_A/A_median={max_aa_median:.2}% per_shape={shape_results:?}",
            weighted_aa_spread / shapes.iter().map(|shape| shape.2).sum::<usize>() as f64
        );
        force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
    }
}
#[test]
#[ignore = "T5g19 cache-distinct 32x64 vs 128x64 probe; no model load"]
fn k4_32x64_vs_k4_128x64_cache_distinct_weighted_ab_probe() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    for queries in [28usize, 29, 33, 34, 39, 43, 51] {
        let mut weighted_baseline = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa_spread = 0.0;
        let mut max_aa_median = 0.0f64;
        let mut shape_results = Vec::new();
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let make_half_buffer = |values: &[u16]| {
                device.new_buffer_with_data(
                    values.as_ptr() as *const c_void,
                    size_of_val(values) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            };
            let input_buffer = make_half_buffer(&input);
            let input_sign_buffer = make_half_buffer(&input_signs);
            let output_sign_buffer = make_half_buffer(&output_signs);
            let scratch = |bytes: usize| {
                device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared)
            };
            let transformed = scratch((queries + 8) * in_features * size_of::<u16>());
            let raw = scratch(queries * out_features * size_of::<f32>());
            let output = scratch(queries * out_features * size_of::<u16>());
            let time = |variant, seed| {
                let packed = packed_words(
                    in_features / 16 * (out_features / 16),
                    rate,
                    seed ^ (in_features as u64).rotate_left(7) ^ out_features as u64,
                );
                let packed_buffer = make_half_buffer(&packed);
                force_gemm_mma_variant(variant);
                let mut encoder = MetalEncoder::new(&queue).expect("MetalEncoder");
                kernels
                    .encode_gemm(
                        &mut encoder,
                        PrefillEncodeRequest {
                            packed: &packed_buffer,
                            packed_offset: 0,
                            perm_mode: 1,
                            input: &input_buffer,
                            input_signs: &input_sign_buffer,
                            output_signs: &output_sign_buffer,
                            transformed: &transformed,
                            raw: &raw,
                            output: &output,
                            queries,
                            in_features,
                            out_features,
                            rate,
                            codebook: Exl3Codebook::Mcg,
                        },
                    )
                    .expect("encode K4 GEMM");
                encoder
                    .commit_stamped_and_wait("k4_32_vs_128_cold_weighted")
                    .expect("submit stamped GEMM");
                let stamps = encoder.take_gpu_stamps();
                encoder.commit_and_wait().expect("close timestamp encoder");
                assert_eq!(last_gemm_mma_variant(), variant);
                stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>()
            };
            let _ = time(GEMM_MMA_VARIANT_K4_128X64, 1);
            let _ = time(GEMM_MMA_VARIANT_K4_32X64_4SG, 2);
            let mut before = Vec::with_capacity(10);
            let mut candidate = Vec::with_capacity(10);
            let mut after = Vec::with_capacity(10);
            for sample in 0..10u64 {
                let seed = (queries as u64) << 48 | (in_features as u64) << 24 | sample * 3;
                before.push(time(GEMM_MMA_VARIANT_K4_128X64, seed));
                candidate.push(time(GEMM_MMA_VARIANT_K4_32X64_4SG, seed + 1));
                after.push(time(GEMM_MMA_VARIANT_K4_128X64, seed + 2));
            }
            let mut baseline_values = before.iter().chain(&after).copied().collect::<Vec<_>>();
            baseline_values.sort_by(f64::total_cmp);
            candidate.sort_by(f64::total_cmp);
            let baseline_median = baseline_values[baseline_values.len() / 2];
            let candidate_median = candidate[candidate.len() / 2];
            let mut aa_deltas = before
                .iter()
                .zip(&after)
                .map(|(a, b)| (a - b).abs() / ((a + b) * 0.5) * 100.0)
                .collect::<Vec<_>>();
            aa_deltas.sort_by(f64::total_cmp);
            let aa_median = aa_deltas[aa_deltas.len() / 2];
            weighted_baseline += multiplicity as f64 * baseline_median;
            weighted_candidate += multiplicity as f64 * candidate_median;
            weighted_aa_spread += multiplicity as f64 * aa_median;
            max_aa_median = max_aa_median.max(aa_median);
            shape_results.push((
                in_features,
                out_features,
                multiplicity,
                baseline_median,
                candidate_median,
                aa_median,
            ));
        }
        let gain = (weighted_baseline - weighted_candidate) / weighted_baseline * 100.0;
        eprintln!(
            "K4 32x64-vs-128x64 cache-distinct weighted Q={queries}: baseline={weighted_baseline:.3} ms candidate={weighted_candidate:.3} ms gain={gain:.2}% weighted_shape_A/A_spread={:.2}% max_shape_A/A_median={max_aa_median:.2}% per_shape={shape_results:?}",
            weighted_aa_spread / shapes.iter().map(|shape| shape.2).sum::<usize>() as f64
        );
        force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
    }
}
#[test]
fn k4_direct_a64_matches_k4_32x64_at_q36() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let shapes = [
        (5376usize, 2048usize),
        (5376, 4096),
        (8192, 5376),
        (16384, 5376),
        (21504, 5376),
        (5376, 8192),
        (5376, 16384),
        (5376, 21504),
    ];
    let rate = Exl3Rate::Integer(4);
    let queries = 36usize;
    for &(in_features, out_features) in &shapes {
        let packed = packed_words(
            in_features / 16 * (out_features / 16),
            rate,
            (queries * 17 + in_features + out_features) as u64,
        );
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let baseline = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_32X64_4SG,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        let candidate = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        let candidate_48 = run_layout(
            &kernels,
            GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A,
            &packed,
            &input,
            &input_signs,
            &output_signs,
            queries,
            in_features,
            out_features,
            rate,
            1,
        );
        assert_eq!(baseline.dispatched, GEMM_MMA_VARIANT_K4_32X64_4SG);
        assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
        assert_eq!(
            candidate_48.dispatched,
            GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A
        );
        assert_eq!(
            candidate.raw_bits, baseline.raw_bits,
            "raw Q=36 K={in_features} N={out_features}"
        );
        assert_eq!(
            candidate_48.raw_bits, candidate.raw_bits,
            "raw 48x64 Q=36 K={in_features} N={out_features}"
        );
        assert!(
            candidate
                .output
                .iter()
                .zip(&baseline.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final Q=36 K={in_features} N={out_features}"
        );
        assert!(
            candidate_48
                .output
                .iter()
                .zip(&candidate.output)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "final 48x64 Q=36 K={in_features} N={out_features}"
        );
    }
}
#[test]
#[ignore = "T5g21 cache-distinct Q36 64x64 Direct-A vs 32x64 probe; no model load"]
fn k4_direct_a64_vs_k4_32x64_cache_distinct_q36_probe() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    let queries = 36usize;
    let mut weighted_baseline = 0.0;
    let mut weighted_candidate = 0.0;
    let mut weighted_aa_spread = 0.0;
    let mut max_aa_median = 0.0f64;
    let mut shape_results = Vec::new();
    for &(in_features, out_features, multiplicity) in &shapes {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let make_buffer = |values: &[u16]| {
            device.new_buffer_with_data(
                values.as_ptr() as *const c_void,
                size_of_val(values) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let input_buffer = make_buffer(&input);
        let input_sign_buffer = make_buffer(&input_signs);
        let output_sign_buffer = make_buffer(&output_signs);
        let scratch =
            |bytes: usize| device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
        let transformed = scratch((queries + 8) * in_features * size_of::<u16>());
        let raw = scratch(queries * out_features * size_of::<f32>());
        let output = scratch(queries * out_features * size_of::<u16>());
        let time = |variant, seed| {
            let packed = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                seed ^ (in_features as u64).rotate_left(7) ^ out_features as u64,
            );
            let packed_buffer = make_buffer(&packed);
            force_gemm_mma_variant(variant);
            let mut encoder = MetalEncoder::new(&queue).expect("MetalEncoder");
            kernels
                .encode_gemm(
                    &mut encoder,
                    PrefillEncodeRequest {
                        packed: &packed_buffer,
                        packed_offset: 0,
                        perm_mode: 1,
                        input: &input_buffer,
                        input_signs: &input_sign_buffer,
                        output_signs: &output_sign_buffer,
                        transformed: &transformed,
                        raw: &raw,
                        output: &output,
                        queries,
                        in_features,
                        out_features,
                        rate,
                        codebook: Exl3Codebook::Mcg,
                    },
                )
                .expect("encode K4 GEMM");
            encoder
                .commit_stamped_and_wait("k4_direct_a64_q36_cold_weighted")
                .expect("submit stamped GEMM");
            let stamps = encoder.take_gpu_stamps();
            encoder.commit_and_wait().expect("close timestamp encoder");
            assert_eq!(last_gemm_mma_variant(), variant);
            stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>()
        };
        let _ = time(GEMM_MMA_VARIANT_K4_32X64_4SG, 1);
        let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, 2);
        let mut before = Vec::with_capacity(10);
        let mut candidate = Vec::with_capacity(10);
        let mut after = Vec::with_capacity(10);
        for sample in 0..10u64 {
            let seed = (queries as u64) << 48 | (in_features as u64) << 24 | sample * 3;
            before.push(time(GEMM_MMA_VARIANT_K4_32X64_4SG, seed));
            candidate.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, seed + 1));
            after.push(time(GEMM_MMA_VARIANT_K4_32X64_4SG, seed + 2));
        }
        let mut baseline_values = before.iter().chain(&after).copied().collect::<Vec<_>>();
        baseline_values.sort_by(f64::total_cmp);
        candidate.sort_by(f64::total_cmp);
        let baseline_median = baseline_values[baseline_values.len() / 2];
        let candidate_median = candidate[candidate.len() / 2];
        let mut aa_deltas = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs() / ((a + b) * 0.5) * 100.0)
            .collect::<Vec<_>>();
        aa_deltas.sort_by(f64::total_cmp);
        let aa_median = aa_deltas[aa_deltas.len() / 2];
        weighted_baseline += multiplicity as f64 * baseline_median;
        weighted_candidate += multiplicity as f64 * candidate_median;
        weighted_aa_spread += multiplicity as f64 * aa_median;
        max_aa_median = max_aa_median.max(aa_median);
        shape_results.push((
            in_features,
            out_features,
            multiplicity,
            baseline_median,
            candidate_median,
            aa_median,
        ));
    }
    let gain = (weighted_baseline - weighted_candidate) / weighted_baseline * 100.0;
    eprintln!(
        "K4 Direct-A64-vs-32x64 cache-distinct weighted Q=36: baseline={weighted_baseline:.3} ms candidate={weighted_candidate:.3} ms gain={gain:.2}% weighted_shape_A/A_spread={:.2}% max_shape_A/A_median={max_aa_median:.2}% per_shape={shape_results:?}",
        weighted_aa_spread / shapes.iter().map(|shape| shape.2).sum::<usize>() as f64
    );
    force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
}
#[test]
#[ignore = "T5g33 48x64 Direct-A frozen-query A/B/A sweep; no model load"]
fn k4_direct_a48_frozen_query_sweep() {
    let _guard = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let make_weight_buffer = |payload: &[u16]| {
        let mut guarded = vec![0xA55A; 16];
        guarded.extend_from_slice(payload);
        guarded.extend_from_slice(&[0x5AA5; 16]);
        device.new_buffer_with_data(
            guarded.as_ptr() as *const c_void,
            size_of_val(guarded.as_slice()) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    for queries in [33usize, 34, 36, 38, 39, 41, 43, 44, 46] {
        let mut weighted_base = 0.0;
        let mut weighted_candidate = 0.0;
        let mut weighted_aa = 0.0;
        let total_weight = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
        for &(in_features, out_features, multiplicity) in &shapes {
            let input = activations(queries, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let payload = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                (in_features as u64).rotate_left(31) ^ out_features as u64 ^ queries as u64,
            );
            let packed_a = make_weight_buffer(&payload);
            let packed_b = make_weight_buffer(&payload);
            drop(payload);
            let run = |variant, weights: &Buffer| {
                run_layout_with_weight_buffer(
                    &kernels,
                    variant,
                    &device,
                    &queue,
                    weights,
                    &input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                    1,
                    32,
                )
            };
            let mut base_times = Vec::with_capacity(10);
            let mut candidate_times = Vec::with_capacity(10);
            let mut aa = Vec::with_capacity(10);
            for sample in 0..10 {
                let (slot, other) = if sample % 2 == 0 {
                    (&packed_a, &packed_b)
                } else {
                    (&packed_b, &packed_a)
                };
                let before = run(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, slot);
                let candidate = run(GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A, other);
                let after = run(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, other);
                assert_eq!(before.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
                assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A);
                assert_eq!(after.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
                assert_eq!(before.raw_bits, candidate.raw_bits);
                assert_eq!(before.output, candidate.output);
                assert_eq!(after.raw_bits, candidate.raw_bits);
                assert_eq!(after.output, candidate.output);
                let base_pair = (before.gpu_ms + after.gpu_ms) * 0.5;
                base_times.push(base_pair);
                candidate_times.push(candidate.gpu_ms);
                aa.push((before.gpu_ms - after.gpu_ms).abs() / base_pair * 100.0);
            }
            let base_ms = median(&mut base_times);
            let candidate_ms = median(&mut candidate_times);
            let aa_pct = median(&mut aa);
            weighted_base += multiplicity as f64 * base_ms;
            weighted_candidate += multiplicity as f64 * candidate_ms;
            weighted_aa += multiplicity as f64 * aa_pct;
            eprintln!(
                "T5g33-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},base_ms={base_ms:.6},candidate_ms={candidate_ms:.6},aa_pct={aa_pct:.3}"
            );
        }
        eprintln!(
            "T5g33-total,q={queries},base_ms={weighted_base:.3},candidate_ms={weighted_candidate:.3},gain_pct={:.3},weighted_aa_pct={:.3}",
            (weighted_base - weighted_candidate) / weighted_base * 100.0,
            weighted_aa / total_weight
        );
    }
    let fallback_input = activations(51, 256);
    let fallback_packed = packed_words(16 * 16, rate, 0x48_51);
    let fallback = run_layout(
        &kernels,
        GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A,
        &fallback_packed,
        &fallback_input,
        &signs(256, 7),
        &signs(256, 5),
        51,
        256,
        256,
        rate,
        1,
    );
    assert_eq!(fallback.dispatched, GEMM_MMA_VARIANT_128X64);
    clear_gemm_mma_variant();
}
#[test]
#[ignore = "T5g22 cache-distinct Q36 48x64/6SG Direct-A vs 64x64/8SG Direct-A; no model load"]
fn k4_direct_a48_vs_direct_a64_cache_distinct_q36_probe() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    let rate = Exl3Rate::Integer(4);
    let queries = 36usize;
    let mut weighted_baseline = 0.0;
    let mut weighted_candidate = 0.0;
    let mut weighted_aa_spread = 0.0;
    let mut max_aa_median = 0.0f64;
    let mut shape_results = Vec::new();
    for &(in_features, out_features, multiplicity) in &shapes {
        let input = activations(queries, in_features);
        let input_signs = signs(in_features, 7);
        let output_signs = signs(out_features, 5);
        let make_buffer = |values: &[u16]| {
            device.new_buffer_with_data(
                values.as_ptr() as *const c_void,
                size_of_val(values) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let input_buffer = make_buffer(&input);
        let input_sign_buffer = make_buffer(&input_signs);
        let output_sign_buffer = make_buffer(&output_signs);
        let scratch =
            |bytes: usize| device.new_buffer(bytes as u64, MTLResourceOptions::StorageModeShared);
        let transformed = scratch((queries + 8) * in_features * size_of::<u16>());
        let raw = scratch(queries * out_features * size_of::<f32>());
        let output = scratch(queries * out_features * size_of::<u16>());
        let time = |variant, seed| {
            let packed = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                seed ^ (in_features as u64).rotate_left(7) ^ out_features as u64,
            );
            let packed_buffer = make_buffer(&packed);
            force_gemm_mma_variant(variant);
            let mut encoder = MetalEncoder::new(&queue).expect("MetalEncoder");
            kernels
                .encode_gemm(
                    &mut encoder,
                    PrefillEncodeRequest {
                        packed: &packed_buffer,
                        packed_offset: 0,
                        perm_mode: 1,
                        input: &input_buffer,
                        input_signs: &input_sign_buffer,
                        output_signs: &output_sign_buffer,
                        transformed: &transformed,
                        raw: &raw,
                        output: &output,
                        queries,
                        in_features,
                        out_features,
                        rate,
                        codebook: Exl3Codebook::Mcg,
                    },
                )
                .expect("encode K4 GEMM");
            encoder
                .commit_stamped_and_wait("k4_direct_a48_q36_cold_weighted")
                .expect("submit stamped GEMM");
            let stamps = encoder.take_gpu_stamps();
            encoder.commit_and_wait().expect("close timestamp encoder");
            assert_eq!(last_gemm_mma_variant(), variant);
            stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>()
        };
        let _ = time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, 1);
        let _ = time(GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A, 2);
        // The first two 10-pair runs straddled the 5% usefulness threshold,
        // so use 30 cache-distinct pairs per shape for a lower-noise decision.
        let mut before = Vec::with_capacity(30);
        let mut candidate = Vec::with_capacity(30);
        let mut after = Vec::with_capacity(30);
        for sample in 0..30u64 {
            let seed = (queries as u64) << 48 | (in_features as u64) << 24 | sample * 3;
            before.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, seed));
            candidate.push(time(GEMM_MMA_VARIANT_K4_48X64_6SG_DIRECT_A, seed + 1));
            after.push(time(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, seed + 2));
        }
        let mut baseline_values = before.iter().chain(&after).copied().collect::<Vec<_>>();
        baseline_values.sort_by(f64::total_cmp);
        candidate.sort_by(f64::total_cmp);
        let baseline_median = baseline_values[baseline_values.len() / 2];
        let candidate_median = candidate[candidate.len() / 2];
        let mut aa_deltas = before
            .iter()
            .zip(&after)
            .map(|(a, b)| (a - b).abs() / ((a + b) * 0.5) * 100.0)
            .collect::<Vec<_>>();
        aa_deltas.sort_by(f64::total_cmp);
        let aa_median = aa_deltas[aa_deltas.len() / 2];
        weighted_baseline += multiplicity as f64 * baseline_median;
        weighted_candidate += multiplicity as f64 * candidate_median;
        weighted_aa_spread += multiplicity as f64 * aa_median;
        max_aa_median = max_aa_median.max(aa_median);
        shape_results.push((
            in_features,
            out_features,
            multiplicity,
            baseline_median,
            candidate_median,
            aa_median,
        ));
    }
    let gain = (weighted_baseline - weighted_candidate) / weighted_baseline * 100.0;
    eprintln!(
        "K4 Direct-A48-vs-Direct-A64 cache-distinct weighted Q=36: baseline={weighted_baseline:.3} ms candidate={weighted_candidate:.3} ms gain={gain:.2}% weighted_shape_A/A_spread={:.2}% max_shape_A/A_median={max_aa_median:.2}% per_shape={shape_results:?}",
        weighted_aa_spread / shapes.iter().map(|shape| shape.2).sum::<usize>() as f64
    );
    force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
}
#[test]
#[ignore = "T5g23 model-like hot K4 Q sweep; no model load"]
fn k4_hot_model_like_short_query_sweep() {
    let _serial = SERIAL.lock().expect("test mutex");
    let Some(kernels) = kernels() else { return };
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let shapes = [
        (5376usize, 2048usize, 10usize),
        (5376, 4096, 100),
        (8192, 5376, 50),
        (16384, 5376, 10),
        (21504, 5376, 60),
        (5376, 8192, 50),
        (5376, 16384, 10),
        (5376, 21504, 120),
    ];
    // Q=14 is the observed first-turn `--chat` prefill for `hi` on this model.
    let query_counts = [14usize, 16, 20, 24, 26, 28, 29, 32, 33, 36, 48, 49, 64];
    let rate = Exl3Rate::Integer(4);
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let middle = values.len() / 2;
        if values.len() % 2 == 0 {
            (values[middle - 1] + values[middle]) * 0.5
        } else {
            values[middle]
        }
    };
    let stats = |values: &[f64]| {
        let mut sorted = values.to_vec();
        let center = median(&mut sorted);
        let range = sorted[sorted.len() - 1] - sorted[0];
        let mut deviations = values
            .iter()
            .map(|value| (value - center).abs())
            .collect::<Vec<_>>();
        let mad = median(&mut deviations);
        (center, range, mad)
    };
    let make_weight_buffer = |values: &[u16]| {
        device.new_buffer_with_data(
            values.as_ptr() as *const c_void,
            size_of_val(values) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    };
    for &queries in &query_counts {
        let mut weighted_128 = 0.0;
        let mut weighted_32 = 0.0;
        let mut weighted_128_aa = 0.0;
        let mut weighted_32_direct = 0.0;
        let mut weighted_64 = 0.0;
        let mut weighted_32_aa = 0.0;
        let mut max_aa = 0.0f64;
        for &(in_features, out_features, multiplicity) in &shapes {
            let input_all = activations(64, in_features);
            let input_signs = signs(in_features, 7);
            let output_signs = signs(out_features, 5);
            let packed = packed_words(
                in_features / 16 * (out_features / 16),
                rate,
                (in_features as u64).rotate_left(13) ^ out_features as u64,
            );
            // Two resident, identical regions preserve exact A/B inputs while
            // preventing each timed arm from allocating a new packed buffer.
            let packed_a = make_weight_buffer(&packed);
            let packed_b = make_weight_buffer(&packed);
            drop(packed);
            let input = &input_all[..queries * in_features];
            let run = |variant, packed_buffer: &Buffer| {
                run_layout_with_weight_buffer(
                    &kernels,
                    variant,
                    &device,
                    &queue,
                    packed_buffer,
                    input,
                    &input_signs,
                    &output_signs,
                    queries,
                    in_features,
                    out_features,
                    rate,
                    1,
                    0,
                )
            };
            let baseline_128 = GEMM_MMA_VARIANT_K4_128X64;
            let candidate_32 = GEMM_MMA_VARIANT_K4_32X64_4SG;
            let before = run(baseline_128, &packed_a);
            let candidate = run(candidate_32, &packed_b);
            let after = run(baseline_128, &packed_b);
            assert_eq!(before.dispatched, baseline_128);
            assert_eq!(candidate.dispatched, candidate_32);
            assert_eq!(after.dispatched, baseline_128);
            assert_eq!(
                before.raw_bits, candidate.raw_bits,
                "Q={queries} K={in_features} N={out_features}: 32x64 raw mismatch"
            );
            assert_eq!(
                before.output, candidate.output,
                "Q={queries} K={in_features} N={out_features}: 32x64 finalized mismatch"
            );
            if queries >= 33 {
                let direct64 = run(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, &packed_a);
                assert_eq!(direct64.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
                assert_eq!(
                    before.raw_bits, direct64.raw_bits,
                    "Q={queries} K={in_features} N={out_features}: Direct-A64 raw mismatch"
                );
                assert_eq!(
                    before.output, direct64.output,
                    "Q={queries} K={in_features} N={out_features}: Direct-A64 finalized mismatch"
                );
            }
            let mut base_pair = Vec::with_capacity(10);
            let mut candidate_32_times = Vec::with_capacity(10);
            let mut base_aa = Vec::with_capacity(10);
            for sample in 0..10 {
                let slot = if sample % 2 == 0 {
                    &packed_a
                } else {
                    &packed_b
                };
                let other_slot = if sample % 2 == 0 {
                    &packed_b
                } else {
                    &packed_a
                };
                let before = run(baseline_128, slot);
                let candidate = run(candidate_32, other_slot);
                let after = run(baseline_128, other_slot);
                assert_eq!(before.dispatched, baseline_128);
                assert_eq!(candidate.dispatched, candidate_32);
                assert_eq!(after.dispatched, baseline_128);
                assert_eq!(
                    before.raw_bits, candidate.raw_bits,
                    "Q={queries} K={in_features} N={out_features} sample={sample}: 32x64 raw mismatch"
                );
                assert_eq!(
                    before.output, candidate.output,
                    "Q={queries} K={in_features} N={out_features} sample={sample}: 32x64 finalized mismatch"
                );
                base_pair.push((before.gpu_ms + after.gpu_ms) * 0.5);
                candidate_32_times.push(candidate.gpu_ms);
                base_aa.push(
                    (before.gpu_ms - after.gpu_ms).abs() / ((before.gpu_ms + after.gpu_ms) * 0.5)
                        * 100.0,
                );
                eprintln!(
                    "T5g23,q={queries},k={in_features},n={out_features},mult={multiplicity},sample={sample},route=128-vs-32,before_ms={:.6},candidate_ms={:.6},after_ms={:.6},rows128={},rows32={}",
                    before.gpu_ms,
                    candidate.gpu_ms,
                    after.gpu_ms,
                    queries.div_ceil(128) * 128,
                    queries.div_ceil(32) * 32
                );
            }
            let (baseline_128_ms, baseline_128_range, baseline_128_mad) = stats(&base_pair);
            let (candidate_32_ms, candidate_32_range, candidate_32_mad) =
                stats(&candidate_32_times);
            let (base_aa_pct, base_aa_range, base_aa_mad) = stats(&base_aa);
            weighted_128 += multiplicity as f64 * baseline_128_ms;
            weighted_32 += multiplicity as f64 * candidate_32_ms;
            weighted_128_aa += multiplicity as f64 * base_aa_pct;
            max_aa = max_aa.max(base_aa_pct);
            if queries >= 33 {
                let mut before_times = Vec::with_capacity(10);
                let mut candidate_64_times = Vec::with_capacity(10);
                let mut aa_32 = Vec::with_capacity(10);
                for sample in 0..10 {
                    let slot = if sample % 2 == 0 {
                        &packed_a
                    } else {
                        &packed_b
                    };
                    let other_slot = if sample % 2 == 0 {
                        &packed_b
                    } else {
                        &packed_a
                    };
                    let before = run(candidate_32, slot);
                    let candidate = run(GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, other_slot);
                    let after = run(candidate_32, other_slot);
                    assert_eq!(before.dispatched, candidate_32);
                    assert_eq!(candidate.dispatched, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A);
                    assert_eq!(after.dispatched, candidate_32);
                    assert_eq!(
                        before.raw_bits, candidate.raw_bits,
                        "Q={queries} K={in_features} N={out_features} sample={sample}: Direct-A64 raw mismatch"
                    );
                    assert_eq!(
                        before.output, candidate.output,
                        "Q={queries} K={in_features} N={out_features} sample={sample}: Direct-A64 finalized mismatch"
                    );
                    before_times.push((before.gpu_ms + after.gpu_ms) * 0.5);
                    candidate_64_times.push(candidate.gpu_ms);
                    aa_32.push(
                        (before.gpu_ms - after.gpu_ms).abs()
                            / ((before.gpu_ms + after.gpu_ms) * 0.5)
                            * 100.0,
                    );
                    eprintln!(
                        "T5g23,q={queries},k={in_features},n={out_features},mult={multiplicity},sample={sample},route=32-vs-64,before_ms={:.6},candidate_ms={:.6},after_ms={:.6},rows32={},rows64={}",
                        before.gpu_ms,
                        candidate.gpu_ms,
                        after.gpu_ms,
                        queries.div_ceil(32) * 32,
                        queries.div_ceil(64) * 64
                    );
                }
                let (baseline_32_ms, baseline_32_range, baseline_32_mad) = stats(&before_times);
                let (candidate_64_ms, candidate_64_range, candidate_64_mad) =
                    stats(&candidate_64_times);
                let (aa_32_pct, aa_32_range, aa_32_mad) = stats(&aa_32);
                weighted_32_direct += multiplicity as f64 * baseline_32_ms;
                weighted_64 += multiplicity as f64 * candidate_64_ms;
                weighted_32_aa += multiplicity as f64 * aa_32_pct;
                max_aa = max_aa.max(aa_32_pct);
                eprintln!(
                    "T5g23-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},route=32-vs-64,baseline32_ms={baseline_32_ms:.6},baseline32_range_ms={baseline_32_range:.6},baseline32_mad_ms={baseline_32_mad:.6},candidate64_ms={candidate_64_ms:.6},candidate64_range_ms={candidate_64_range:.6},candidate64_mad_ms={candidate_64_mad:.6},aa_pct={aa_32_pct:.3},aa_range_pct={aa_32_range:.3},aa_mad_pct={aa_32_mad:.3}"
                );
            }
            eprintln!(
                "T5g23-shape,q={queries},k={in_features},n={out_features},mult={multiplicity},route=128-vs-32,baseline128_ms={baseline_128_ms:.6},baseline128_range_ms={baseline_128_range:.6},baseline128_mad_ms={baseline_128_mad:.6},candidate32_ms={candidate_32_ms:.6},candidate32_range_ms={candidate_32_range:.6},candidate32_mad_ms={candidate_32_mad:.6},aa_pct={base_aa_pct:.3},aa_range_pct={base_aa_range:.3},aa_mad_pct={base_aa_mad:.3}"
            );
        }
        let weight_count = shapes.iter().map(|shape| shape.2).sum::<usize>() as f64;
        eprintln!(
            "T5g23-total,q={queries},route=128-vs-32,baseline128_ms={weighted_128:.3},candidate32_ms={weighted_32:.3},gain_pct={:.3},weighted_aa_pct={:.3},max_shape_aa_pct={max_aa:.3},rows128={},rows32={}",
            (weighted_128 - weighted_32) / weighted_128 * 100.0,
            weighted_128_aa / weight_count,
            queries.div_ceil(128) * 128,
            queries.div_ceil(32) * 32
        );
        if queries >= 33 {
            eprintln!(
                "T5g23-total,q={queries},route=32-vs-64,baseline32_ms={weighted_32_direct:.3},candidate64_ms={weighted_64:.3},gain_pct={:.3},weighted_aa_pct={:.3},rows32={},rows64={}",
                (weighted_32_direct - weighted_64) / weighted_32_direct * 100.0,
                weighted_32_aa / weight_count,
                queries.div_ceil(32) * 32,
                queries.div_ceil(64) * 64
            );
        }
    }
    force_gemm_mma_variant(kaplumba_kernels::linear::GEMM_MMA_VARIANT_AUTO);
}
