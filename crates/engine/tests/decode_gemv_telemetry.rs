//! Unit and integration tests for Task T0b: Typed Baseline Mode & Dispatch Trace Telemetry.
//!
//! Asserts:
//! 1. RAII scoping of `GemvTelemetryGuard` across nested and sequential generations.
//! 2. Accurate per-generation and per-mode dispatch tagging.
//! 3. Reset and clear operations cleanly restore default state without cross-test leakage.
//! 4. `Historical15TpsBaseline` mode forces the baseline kernel selection and tags telemetry accordingly.

use std::sync::Mutex;
use kaplumba_engine::model::{
    clear_gemv_decode_kernel_mode, current_gemv_decode_kernel_mode,
    gemv_dispatch_count_for_generation, reset_gemv_dispatch_telemetry,
    set_gemv_decode_kernel_mode, GemvDecodeKernelMode, GemvTelemetryGuard,
};
use kaplumba_kernels::linear::record_gemv_dispatch;

static TEST_MUTEX: Mutex<()> = Mutex::new(());

#[test]
fn test_telemetry_guard_scoping_and_nesting() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::CurrentProduction);

    {
        let guard1 = GemvTelemetryGuard::begin(101);
        assert_eq!(guard1.generation_id(), Some(101));

        record_gemv_dispatch(GemvDecodeKernelMode::CurrentProduction);
        record_gemv_dispatch(GemvDecodeKernelMode::CurrentProduction);
        assert_eq!(gemv_dispatch_count_for_generation(101, GemvDecodeKernelMode::CurrentProduction), 2);

        {
            let guard2 = GemvTelemetryGuard::begin(202);
            assert_eq!(guard2.generation_id(), Some(202));

            record_gemv_dispatch(GemvDecodeKernelMode::Historical15TpsBaseline);
            assert_eq!(gemv_dispatch_count_for_generation(202, GemvDecodeKernelMode::Historical15TpsBaseline), 1);
            assert_eq!(gemv_dispatch_count_for_generation(101, GemvDecodeKernelMode::CurrentProduction), 2);
        }

        // Guard2 dropped; guard1 is restored
        assert_eq!(guard1.generation_id(), Some(101));
        record_gemv_dispatch(GemvDecodeKernelMode::CurrentProduction);
        assert_eq!(gemv_dispatch_count_for_generation(101, GemvDecodeKernelMode::CurrentProduction), 3);
    }

    // Guard1 dropped; no active generation
    record_gemv_dispatch(GemvDecodeKernelMode::CurrentProduction);
    assert_eq!(gemv_dispatch_count_for_generation(101, GemvDecodeKernelMode::CurrentProduction), 3);

    reset_gemv_dispatch_telemetry();
    assert_eq!(gemv_dispatch_count_for_generation(101, GemvDecodeKernelMode::CurrentProduction), 0);
}

#[test]
fn test_gemv_mode_selection_and_clearing() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::CurrentProduction);

    set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Historical15TpsBaseline);
    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::Historical15TpsBaseline);

    set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::Coalesced4Col);

    set_gemv_decode_kernel_mode(GemvDecodeKernelMode::ExperimentalVec128);
    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::ExperimentalVec128);

    clear_gemv_decode_kernel_mode();
    assert_eq!(current_gemv_decode_kernel_mode(), GemvDecodeKernelMode::CurrentProduction);
}

#[test]
fn test_gemv_dispatch_counts_across_modes() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    let gen_id = 999;
    let _guard = GemvTelemetryGuard::begin(gen_id);

    record_gemv_dispatch(GemvDecodeKernelMode::Historical15TpsBaseline);
    record_gemv_dispatch(GemvDecodeKernelMode::Historical15TpsBaseline);
    record_gemv_dispatch(GemvDecodeKernelMode::CurrentProduction);
    record_gemv_dispatch(GemvDecodeKernelMode::Coalesced4Col);
    record_gemv_dispatch(GemvDecodeKernelMode::Coalesced4Col);
    record_gemv_dispatch(GemvDecodeKernelMode::Coalesced4Col);

    assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Historical15TpsBaseline), 2);
    assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::CurrentProduction), 1);
    assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Coalesced4Col), 3);
    assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::ExperimentalVec128), 0);

    // Another generation should be 0
    assert_eq!(gemv_dispatch_count_for_generation(1000, GemvDecodeKernelMode::Coalesced4Col), 0);

    reset_gemv_dispatch_telemetry();
}

#[test]
fn test_dispatch_telemetry_through_linear_kernels() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_gemv_dispatch_telemetry();

    let Some(device) = metal::Device::system_default() else {
        return;
    };
    let Ok(kernels) = kaplumba_kernels::linear::LinearKernels::new() else {
        return;
    };
    let queue = device.new_command_queue();
    let mut encoder = kaplumba_kernels::encoder::MetalEncoder::new(&queue).expect("encoder");

    let in_f = 5376;
    let out_a = 21504;
    let out_b = 21504;
    let packed_a = device.new_buffer(4 * 1024 * 1024, metal::MTLResourceOptions::StorageModeShared);
    let packed_b = device.new_buffer(4 * 1024 * 1024, metal::MTLResourceOptions::StorageModeShared);
    let transformed = device.new_buffer((in_f * 2) as u64, metal::MTLResourceOptions::StorageModeShared);
    let raw_gate = device.new_buffer((out_a * 4 * 4) as u64, metal::MTLResourceOptions::StorageModeShared);
    let raw_up = device.new_buffer((out_b * 4 * 4) as u64, metal::MTLResourceOptions::StorageModeShared);
    let gate_out_signs = device.new_buffer((out_a * 2) as u64, metal::MTLResourceOptions::StorageModeShared);
    let up_out_signs = device.new_buffer((out_b * 2) as u64, metal::MTLResourceOptions::StorageModeShared);
    let down_signs = device.new_buffer((out_a * 2) as u64, metal::MTLResourceOptions::StorageModeShared);

    let gen_id = 777;
    {
        let _guard = GemvTelemetryGuard::begin(gen_id);

        // 1. In Historical15TpsBaseline mode
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Historical15TpsBaseline);
        kernels.encode_gemv_fused2_mlp(
            &mut encoder,
            &packed_a, 0, out_a, &gate_out_signs,
            &packed_b, 0, out_b, &up_out_signs,
            Some(&down_signs),
            &transformed, &transformed, &transformed, &transformed,
            &raw_gate, &raw_up,
            in_f, true, 0,
        ).expect("encode_gemv_fused2_mlp baseline");

        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Historical15TpsBaseline), 1);
        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::CurrentProduction), 0);

        // Also test down_proj sk2 in Historical15TpsBaseline mode
        let raw_down = device.new_buffer((5376 * 4 * 2) as u64, metal::MTLResourceOptions::StorageModeShared);
        kernels.encode_gemv_raw_sk2(
            &mut encoder,
            &packed_a, 0, 1, kaplumba_kernels::exl3::Exl3Rate::Integer(3),
            21504, 5376,
            &transformed, &raw_down,
        ).expect("encode_gemv_raw_sk2 baseline");

        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Historical15TpsBaseline), 2);

        // 2. In CurrentProduction mode
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::CurrentProduction);
        kernels.encode_gemv_fused2_mlp(
            &mut encoder,
            &packed_a, 0, out_a, &gate_out_signs,
            &packed_b, 0, out_b, &up_out_signs,
            Some(&down_signs),
            &transformed, &transformed, &transformed, &transformed,
            &raw_gate, &raw_up,
            in_f, true, 0,
        ).expect("encode_gemv_fused2_mlp production");

        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Historical15TpsBaseline), 2);
        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::CurrentProduction), 1);

        // 3. In Coalesced4Col mode
        set_gemv_decode_kernel_mode(GemvDecodeKernelMode::Coalesced4Col);
        kernels.encode_gemv_fused2_mlp(
            &mut encoder,
            &packed_a, 0, out_a, &gate_out_signs,
            &packed_b, 0, out_b, &up_out_signs,
            Some(&down_signs),
            &transformed, &transformed, &transformed, &transformed,
            &raw_gate, &raw_up,
            in_f, true, 0,
        ).expect("encode_gemv_fused2_mlp 4col");

        assert_eq!(gemv_dispatch_count_for_generation(gen_id, GemvDecodeKernelMode::Coalesced4Col), 1);
    }

    reset_gemv_dispatch_telemetry();
}

