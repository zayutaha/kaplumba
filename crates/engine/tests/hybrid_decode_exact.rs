#[cfg(target_arch = "aarch64")]
use kaplumba_engine::exl3::decode_mcg_state4_simd;
use kaplumba_engine::exl3::{
    decode_mcg_state_exact, decode_mcg_state_vector_exact, decode_mcg_window8,
    decode_mcg_window8_vector, decode_state, Codebook,
};
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions, MTLSize};

const LINEAR: &str = include_str!("../../kernels/src/linear.metal");
const REPACKED: &str = include_str!("../../kernels/src/linear_repacked.metal");
const TEST_KERNELS: &str = r#"
kernel void hybrid_test_decode_states(
    const device ushort *states [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    output[gid] = decode_state_mcg(uint(states[gid]));
}
kernel void hybrid_test_decode_plain_states(
    const device ushort *states [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    output[gid] = decode_state_plain(uint(states[gid]));
}
kernel void hybrid_test_decode_windows(
    const device uint *windows [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const uint window = gid / 8u;
    const uint lane = gid & 7u;
    const uint wa = windows[window * 3u];
    const uint wb = windows[window * 3u + 1u];
    const uint shift = windows[window * 3u + 2u];
    const uint state = extract_state_mcg_32(wa, wb, shift, 32u - shift, lane);
    output[gid] = decode_state_mcg(state);
}
kernel void hybrid_test_decode_vector_states(
    const device uint *windows [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const uint wa = windows[gid * 3u];
    const uint wb = windows[gid * 3u + 1u];
    const uint shift = windows[gid * 3u + 2u];
    const mcg_v8 decoded = extract_v_mcg_32(wa, wb, shift, 32u - shift);
    output[gid * 8u + 0u] = decoded.lo.x;
    output[gid * 8u + 1u] = decoded.lo.y;
    output[gid * 8u + 2u] = decoded.lo.z;
    output[gid * 8u + 3u] = decoded.lo.w;
    output[gid * 8u + 4u] = decoded.hi.x;
    output[gid * 8u + 5u] = decoded.hi.y;
    output[gid * 8u + 6u] = decoded.hi.z;
    output[gid * 8u + 7u] = decoded.hi.w;
}
kernel void hybrid_test_decode_vector_windows(
    const device uint *windows [[buffer(0)]],
    device float *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const uint window = gid / 8u;
    const uint lane = gid & 7u;
    const uint shift = windows[window * 3u + 2u];
    const mcg_v8 decoded = extract_v_mcg_32(
        windows[window * 3u], windows[window * 3u + 1u], shift, 32u - shift);
    if (lane == 0u) output[gid] = decoded.lo.x;
    else if (lane == 1u) output[gid] = decoded.lo.y;
    else if (lane == 2u) output[gid] = decoded.lo.z;
    else if (lane == 3u) output[gid] = decoded.lo.w;
    else if (lane == 4u) output[gid] = decoded.hi.x;
    else if (lane == 5u) output[gid] = decoded.hi.y;
    else if (lane == 6u) output[gid] = decoded.hi.z;
    else output[gid] = decoded.hi.w;
}
kernel void hybrid_test_extract_vector_window_states(
    const device uint *windows [[buffer(0)]],
    device uint *output [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
    const uint window = gid / 8u;
    const uint lane = gid & 7u;
    const uint wa = windows[window * 3u];
    const uint wb = windows[window * 3u + 1u];
    const uint shift = windows[window * 3u + 2u];
    const uint rshift = 32u - shift;
    const uint A_hi = (wa << shift) | (wb >> rshift);
    const uint A_lo = wb << shift;
    if (lane < 6u) {
        output[gid] = extract_bits(A_hi, 16u - 3u * lane, 16u);
    } else if (lane == 6u) {
        output[gid] = ((A_hi << 2u) | (A_lo >> 30u)) & 0xffffu;
    } else {
        output[gid] = ((A_hi << 5u) | (A_lo >> 27u)) & 0xffffu;
    }
}
"#;

fn buffer_with_bytes(device: &Device, bytes: &[u8]) -> Buffer {
    device.new_buffer_with_data(
        bytes.as_ptr().cast(),
        bytes.len() as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn pipeline(device: &Device, library: &metal::Library, name: &str) -> ComputePipelineState {
    let function = library
        .get_function(name, None)
        .unwrap_or_else(|error| panic!("missing test Metal function {name}: {error}"));
    device
        .new_compute_pipeline_state_with_function(&function)
        .unwrap_or_else(|error| panic!("failed to build test Metal function {name}: {error}"))
}

fn run(
    device: &Device,
    pipeline: &ComputePipelineState,
    inputs: &[&Buffer],
    output: &Buffer,
    count: usize,
) {
    let queue = device.new_command_queue();
    let command = queue.new_command_buffer().to_owned();
    let encoder = command.new_compute_command_encoder().to_owned();
    encoder.set_compute_pipeline_state(pipeline);
    for (index, buffer) in inputs.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.set_buffer(inputs.len() as u64, Some(output), 0);
    encoder.dispatch_thread_groups(
        MTLSize::new(count.div_ceil(256) as u64, 1, 1),
        MTLSize::new(256, 1, 1),
    );
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    assert_eq!(command.status(), metal::MTLCommandBufferStatus::Completed);
}

fn output_bits(buffer: &Buffer, count: usize) -> Vec<u32> {
    let ptr = buffer.contents() as *const f32;
    (0..count)
        .map(|index| unsafe { ptr.add(index).read().to_bits() })
        .collect()
}

#[test]
fn all_mcg_states_and_production_windows_match_metal_bit_for_bit() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping production decoder oracle");
        return;
    };
    let mut source = String::with_capacity(LINEAR.len() + REPACKED.len() + TEST_KERNELS.len() + 2);
    source.push_str(LINEAR);
    source.push('\n');
    source.push_str(REPACKED);
    source.push('\n');
    source.push_str(TEST_KERNELS);
    let library = device
        .new_library_with_source(&source, &CompileOptions::new())
        .expect("compile committed production Metal source plus test-only entrypoints");
    let decode_pipeline = pipeline(&device, &library, "hybrid_test_decode_states");
    let plain_pipeline = pipeline(&device, &library, "hybrid_test_decode_plain_states");
    let window_pipeline = pipeline(&device, &library, "hybrid_test_decode_windows");
    let vector_state_pipeline = pipeline(&device, &library, "hybrid_test_decode_vector_states");
    let vector_window_pipeline = pipeline(&device, &library, "hybrid_test_decode_vector_windows");
    let vector_state_extract_pipeline = pipeline(
        &device,
        &library,
        "hybrid_test_extract_vector_window_states",
    );

    let states = (0..=u16::MAX).collect::<Vec<_>>();
    let state_input = buffer_with_bytes(&device, bytemuck_u16_bytes(&states));
    let state_output = device.new_buffer(
        (states.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &decode_pipeline,
        &[&state_input],
        &state_output,
        states.len(),
    );
    let metal_bits = output_bits(&state_output, states.len());
    let plain_output = device.new_buffer(
        (states.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &plain_pipeline,
        &[&state_input],
        &plain_output,
        states.len(),
    );
    let plain_metal_bits = output_bits(&plain_output, states.len());
    let mut vector_state_windows = Vec::with_capacity(states.len() * 8 * 3);
    let mut vector_state_expectations = Vec::with_capacity(states.len() * 8);
    for lane in 0..8_u32 {
        for &state in &states {
            let (a_hi, a_lo) = match lane {
                0..=5 => (u32::from(state) << (16 - 3 * lane), 0),
                6 => (u32::from(state) >> 2, u32::from(state & 0x3) << 30),
                7 => (u32::from(state) >> 5, u32::from(state & 0x1f) << 27),
                _ => unreachable!(),
            };
            let wa = a_hi >> 16;
            let wb = (a_hi << 16) | (a_lo >> 16);
            vector_state_windows.extend_from_slice(&[wa, wb, 16]);
            vector_state_expectations.push((
                lane as usize,
                state,
                decode_mcg_state_vector_exact(state),
            ));
        }
    }
    let vector_state_input = buffer_with_bytes(&device, bytemuck_u32_bytes(&vector_state_windows));
    let vector_state_output = device.new_buffer(
        (vector_state_expectations.len() * 8 * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &vector_state_pipeline,
        &[&vector_state_input],
        &vector_state_output,
        vector_state_expectations.len(),
    );
    let vector_metal_bits = output_bits(&vector_state_output, vector_state_expectations.len() * 8);
    let state_extract_output = device.new_buffer(
        (vector_state_expectations.len() * 8 * std::mem::size_of::<u32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &vector_state_extract_pipeline,
        &[&vector_state_input],
        &state_extract_output,
        vector_state_expectations.len() * 8,
    );
    let extracted_state_ptr = state_extract_output.contents() as *const u32;
    let mut scalar_mismatches = Vec::new();
    let mut plain_mismatches = Vec::new();
    let mut reference_mismatches = Vec::new();
    let mut vector_mismatches = Vec::new();
    for (index, &state) in states.iter().enumerate() {
        let expected = metal_bits[index];
        let scalar = decode_mcg_state_exact(state).to_bits();
        if scalar != expected && scalar_mismatches.len() < 16 {
            scalar_mismatches.push((state, scalar, expected));
        }
        let plain_cpu = decode_state(state, Codebook::Plain).to_bits();
        if plain_cpu != plain_metal_bits[index] && plain_mismatches.len() < 16 {
            plain_mismatches.push((state, plain_cpu, plain_metal_bits[index]));
        }
        if decode_state(state, Codebook::Mcg).to_bits() != expected
            && reference_mismatches.len() < 16
        {
            reference_mismatches.push((
                state,
                decode_state(state, Codebook::Mcg).to_bits(),
                expected,
            ));
        }
    }
    for (index, &(lane, state, expected)) in vector_state_expectations.iter().enumerate() {
        let extracted_state = unsafe { extracted_state_ptr.add(index * 8 + lane).read() } as u16;
        assert_eq!(
            state,
            extracted_state,
            "test input did not place state at lane {lane}: expected {state:#06x}, got {extracted_state:#06x}"
        );
        let metal = vector_metal_bits[index * 8 + lane];
        if expected.to_bits() != metal && vector_mismatches.len() < 16 {
            vector_mismatches.push((state, lane, expected.to_bits(), metal));
        }
    }
    assert!(
        scalar_mismatches.is_empty(),
        "scalar MCG decoder has Metal mismatches (first 16 state/cpu/metal triples): {scalar_mismatches:#x?}"
    );
    assert!(
        plain_mismatches.is_empty(),
        "plain MCG-independent decoder reference has Metal mismatches (first 16 state/cpu/metal triples): {plain_mismatches:#x?}"
    );
    assert!(
        reference_mismatches.is_empty(),
        "existing scalar reference has Metal mismatches (first 16 state/cpu/metal triples): {reference_mismatches:#x?}"
    );
    assert!(
        vector_mismatches.is_empty(),
        "vector MCG decoder has production-helper mismatches (first 16 state/cpu/metal triples): {vector_mismatches:#x?}"
    );

    #[cfg(target_arch = "aarch64")]
    for base in (0..states.len()).step_by(4) {
        let decoded = decode_mcg_state4_simd([
            states[base],
            states[base + 1],
            states[base + 2],
            states[base + 3],
        ]);
        for lane in 0..4 {
            assert_eq!(
                decoded[lane].to_bits(),
                vector_metal_bits[(base + lane) * 8],
                "NEON MCG decoder mismatch at state {:#06x}, lane {lane}",
                states[base + lane]
            );
        }
    }

    let mut seed = 0x8bad_f00d_u32;
    let mut windows = Vec::with_capacity(4096 * 3);
    let mut cpu_windows = Vec::with_capacity(4096 * 8);
    let mut cpu_vector_windows = Vec::with_capacity(4096 * 8);
    let mut cpu_window_states = Vec::with_capacity(4096 * 8);
    for index in 0..4096 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let wa = seed;
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let wb = seed;
        let shift = match index % 8 {
            0 => 1,
            1 => 2,
            2 => 3,
            3 => 4,
            4 => 15,
            5 => 16,
            6 => 30,
            7 => 31,
            _ => unreachable!(),
        };
        windows.extend_from_slice(&[wa, wb, shift]);
        cpu_windows.extend_from_slice(&decode_mcg_window8(wa, wb, shift).unwrap());
        cpu_vector_windows.extend_from_slice(&decode_mcg_window8_vector(wa, wb, shift).unwrap());
        let a_hi = wa.wrapping_shl(shift) | wb.wrapping_shr(32 - shift);
        let a_lo = wb.wrapping_shl(shift);
        for lane in 0..8 {
            let state = match lane {
                0..=5 => (a_hi >> (16 - 3 * lane)) & 0xffff,
                6 => ((a_hi << 2) | (a_lo >> 30)) & 0xffff,
                7 => ((a_hi << 5) | (a_lo >> 27)) & 0xffff,
                _ => unreachable!(),
            };
            cpu_window_states.push(state);
        }
    }
    assert!(decode_mcg_window8(0, 0, 0).is_none());
    assert!(decode_mcg_window8(0, 0, 32).is_none());
    let window_input = buffer_with_bytes(&device, bytemuck_u32_bytes(&windows));
    let window_output = device.new_buffer(
        (cpu_windows.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &window_pipeline,
        &[&window_input],
        &window_output,
        cpu_windows.len(),
    );
    let gpu_windows = output_bits(&window_output, cpu_windows.len());
    for (index, (cpu, metal)) in cpu_windows.iter().zip(gpu_windows).enumerate() {
        assert_eq!(
            cpu.to_bits(),
            metal,
            "production MCG window mismatch at case {}, lane {}",
            index / 8,
            index % 8
        );
    }
    let vector_window_output = device.new_buffer(
        (cpu_vector_windows.len() * std::mem::size_of::<f32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &vector_window_pipeline,
        &[&window_input],
        &vector_window_output,
        cpu_vector_windows.len(),
    );
    let vector_gpu_windows = output_bits(&vector_window_output, cpu_vector_windows.len());
    let raw_state_output = device.new_buffer(
        (cpu_window_states.len() * std::mem::size_of::<u32>()) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    run(
        &device,
        &vector_state_extract_pipeline,
        &[&window_input],
        &raw_state_output,
        cpu_window_states.len(),
    );
    let raw_state_ptr = raw_state_output.contents() as *const u32;
    for (index, expected) in cpu_window_states.iter().enumerate() {
        let actual = unsafe { raw_state_ptr.add(index).read() };
        assert_eq!(
            *expected,
            actual,
            "production vector state extraction mismatch at case {}, lane {}",
            index / 8,
            index % 8
        );
    }
    for (index, (cpu, metal)) in cpu_vector_windows
        .iter()
        .zip(vector_gpu_windows)
        .enumerate()
    {
        assert_eq!(
            cpu.to_bits(),
            metal,
            "production vector MCG window mismatch at case {}, lane {}",
            index / 8,
            index % 8
        );
    }
}

fn bytemuck_u16_bytes(values: &[u16]) -> &[u8] {
    // SAFETY: u16 has no padding; this borrowed byte view is used only for the
    // duration of the shared Metal buffer copy.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 2) }
}

fn bytemuck_u32_bytes(values: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding; this borrowed byte view is used only for the
    // duration of the shared Metal buffer copy.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}
