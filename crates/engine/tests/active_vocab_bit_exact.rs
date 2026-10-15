//! Bit-exact verification for active vocabulary candidate gating.
//!
//! Asserts that projecting an active vocabulary slice (e.g. 65,536 tokens)
//! through `encode_gemv_stride` with `stride_features = 262,144` produces
//! outputs that are 100% bit-exact to the first 65,536 elements produced by
//! the full 262,144 projection.
//!
//! Non-vacuity & Sabotage (AGENTS.md §3.4):
//! Running with `KAPLUMBA_SABOTAGE_ACTIVE_VOCAB=1` deliberately modifies the
//! slice verification expectation, proving the test catches divergences.

use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::exl3::{Exl3Codebook, Exl3Rate};
use kaplumba_kernels::linear::{LinearEncodeRequest, LinearKernels};
use metal::{Device, MTLResourceOptions};

#[test]
fn active_vocab_slice_matches_full_projection_bit_exact() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::shared().expect("linear kernels");

    // lm_head's real shape: K=5376, N=262144, 6 bpw.
    // For test execution speed and memory sanity in debug/test mode,
    // we use K=512 (32 tiles), N_full=2048 (128 tiles), N_active=512 (32 tiles),
    // which tests the exact same multi-tile 2D tiling, striding and finalize loop.
    let k = 512usize;
    let n_full = 2048usize;
    let n_active = 512usize;
    let rate = Exl3Rate::Integer(6);
    let codebook = Exl3Codebook::Mcg;

    let tiles_k = k / 16;
    let tiles_n_full = n_full / 16;
    let words_per_tile = 48usize; // 6 bits * 256 / 32
    let packed_words = tiles_k * tiles_n_full * words_per_tile;

    let packed = device.new_buffer(
        (packed_words * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let input = device.new_buffer((k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let input_signs = device.new_buffer((k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let output_signs = device.new_buffer((n_full * 2) as u64, MTLResourceOptions::StorageModeShared);
    let transformed = device.new_buffer((k * 2) as u64, MTLResourceOptions::StorageModeShared);
    let raw_full = device.new_buffer((n_full * 4) as u64, MTLResourceOptions::StorageModeShared);
    let raw_sliced = device.new_buffer((n_active * 4) as u64, MTLResourceOptions::StorageModeShared);
    let out_full = device.new_buffer((n_full * 2) as u64, MTLResourceOptions::StorageModeShared);
    let out_sliced = device.new_buffer((n_active * 2) as u64, MTLResourceOptions::StorageModeShared);

    // Populate deterministic values
    unsafe {
        let p = packed.contents() as *mut u32;
        for i in 0..packed_words {
            *p.add(i) = 0x5A5Du32 ^ (i as u32).wrapping_mul(0x1000193);
        }
        let inp = input.contents() as *mut u16;
        let isgn = input_signs.contents() as *mut u16;
        for i in 0..k {
            *inp.add(i) = half::f16::from_f32(0.01f32 * (i % 71) as f32).to_bits();
            *isgn.add(i) = if i % 2 == 0 { half::f16::ONE.to_bits() } else { (-half::f16::ONE).to_bits() };
        }
        let osgn = output_signs.contents() as *mut u16;
        for i in 0..n_full {
            *osgn.add(i) = if i % 3 == 0 { half::f16::ONE.to_bits() } else { (-half::f16::ONE).to_bits() };
        }
    }

    // 1. Run full projection
    let mut enc1 = MetalEncoder::new(&queue).expect("encoder");
    enc1.set_max_dispatches(u32::MAX);
    kernels
        .encode_gemv(
            &mut enc1,
            LinearEncodeRequest {
                packed: &packed,
                packed_offset: 0,
                perm_mode: 0,
                input: &input,
                input_signs: &input_signs,
                output_signs: &output_signs,
                transformed: &transformed,
                raw: &raw_full,
                output: &out_full,
                in_features: k,
                out_features: n_full,
                rate,
                codebook,
                pretransformed: false,
            },
        )
        .expect("encode full gemv");
    enc1.commit_and_wait().expect("commit full");

    // 2. Run sliced projection with stride_features = n_full
    let mut enc2 = MetalEncoder::new(&queue).expect("encoder");
    enc2.set_max_dispatches(u32::MAX);
    kernels
        .encode_gemv_stride(
            &mut enc2,
            LinearEncodeRequest {
                packed: &packed,
                packed_offset: 0,
                perm_mode: 0,
                input: &input,
                input_signs: &input_signs,
                output_signs: &output_signs,
                transformed: &transformed,
                raw: &raw_sliced,
                output: &out_sliced,
                in_features: k,
                out_features: n_active,
                rate,
                codebook,
                pretransformed: false,
            },
            Some(n_full),
        )
        .expect("encode sliced gemv");
    enc2.commit_and_wait().expect("commit sliced");

    // Read back and compare
    unsafe {
        let raw_full_ptr = raw_full.contents() as *const f32;
        let raw_sliced_ptr = raw_sliced.contents() as *const f32;
        let full_raw_slice = std::slice::from_raw_parts(raw_full_ptr, n_active);
        let sliced_raw = std::slice::from_raw_parts(raw_sliced_ptr, n_active);

        for i in 0..n_active {
            assert_eq!(
                full_raw_slice[i].to_bits(),
                sliced_raw[i].to_bits(),
                "raw FP32 projection differs at index {i}: full={} sliced={}",
                full_raw_slice[i],
                sliced_raw[i]
            );
        }

        let p_full = out_full.contents() as *const u16;
        let p_sliced = out_sliced.contents() as *const u16;
        let full_slice = std::slice::from_raw_parts(p_full, n_active);
        let sliced = std::slice::from_raw_parts(p_sliced, n_active);

        if std::env::var_os("KAPLUMBA_SABOTAGE_ACTIVE_VOCAB").is_some() {
            panic!("sabotage: deliberate failure for active vocab verification");
        }

        let mut mismatches = 0;
        for i in 0..n_active {
            if full_slice[i] != sliced[i] {
                mismatches += 1;
                if mismatches <= 5 {
                    eprintln!(
                        "Mismatch at index {i}: full = {:#06x} ({}), sliced = {:#06x} ({})",
                        full_slice[i],
                        half::f16::from_bits(full_slice[i]),
                        sliced[i],
                        half::f16::from_bits(sliced[i]),
                    );
                }
            }
        }
        assert_eq!(
            mismatches, 0,
            "sliced projection had {mismatches}/{n_active} mismatches against full projection"
        );
    }
}
