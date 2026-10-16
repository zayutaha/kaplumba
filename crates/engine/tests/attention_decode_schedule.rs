use half::f16;
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

const KEY_COUNT: usize = 16_384;
const SPLITS: usize = 16;
const Q_HEADS: usize = 32;
const KV_HEADS: usize = 4;
const HEAD_DIM: usize = 512;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    queries: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    key_count: u32,
    scale: f32,
    window: u32,
    splits: u32,
    keys_per_split: u32,
    pass_begin: u32,
    pass_keys: u32,
}

struct Inputs {
    queries: Buffer,
    keys: Buffer,
    values: Buffer,
    query_positions: Buffer,
    key_positions: Buffer,
}

fn replace_once(source: &mut String, from: &str, to: &str) {
    assert!(source.contains(from), "source anchor must exist");
    let index = source.rfind(from).expect("source anchor exists");
    source.replace_range(index..index + from.len(), to);
}

fn pipeline(device: &Device, head_major: bool, corrupt_partial: bool) -> ComputePipelineState {
    let mut source = include_str!("../../kernels/src/attention.metal").to_owned();
    if head_major {
        replace_once(
            &mut source,
            "KAPLUMBA_FA_DECODE_FLASH(attention_decode_flash_512_8, 512, 8)",
            "KAPLUMBA_FA_DECODE_FLASH(attention_decode_flash_512_8_head_major, 512, 8)",
        );
        replace_once(
            &mut source,
            "const uint key_head = PARTIALS ? tgid - (tgid / params.kv_heads) * params.kv_heads\n                                   : tgid - qg * params.kv_heads;",
            "const uint key_head = PARTIALS ? tgid / params.splits\n                                   : tgid - qg * params.kv_heads;",
        );
        replace_once(
            &mut source,
            "const uint split = PARTIALS ? tgid / params.kv_heads : 0u;",
            "const uint split = PARTIALS ? tgid - (tgid / params.splits) * params.splits : 0u;",
        );
    }
    if corrupt_partial {
        replace_once(
            &mut source,
            "KAPLUMBA_FA_DECODE_FLASH(attention_decode_flash_512_8_head_major, 512, 8)",
            "KAPLUMBA_FA_DECODE_FLASH(attention_decode_flash_512_8_head_major_bad_partial, 512, 8)",
        );
        replace_once(
            &mut source,
            "orow[nt * 8u + fn + 0u] = acc[0][j].thread_elements()[0];",
            "orow[nt * 8u + fn + 0u] = acc[0][j].thread_elements()[0] + 1.0f;",
        );
    }
    let name = if corrupt_partial {
        "attention_decode_flash_512_8_head_major_bad_partial"
    } else if head_major {
        "attention_decode_flash_512_8_head_major"
    } else {
        "attention_decode_flash_512_8"
    };
    let library = device
        .new_library_with_source(&source, &CompileOptions::new())
        .expect("compile attention decode schedule source");
    let function = library
        .get_function(name, None)
        .expect("attention decode schedule entry point");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("compile attention decode schedule pipeline")
}

fn upload_u16(device: &Device, values: &[u16]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn upload_u32(device: &Device, values: &[u32]) -> Buffer {
    device.new_buffer_with_data(
        values.as_ptr().cast(),
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn inputs(device: &Device, salt: u32) -> Inputs {
    let mut state = salt.max(1);
    let mut make_half = |len: usize| {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                f16::from_f32((state as i16 as f32) / 32768.0 * 0.25).to_bits()
            })
            .collect::<Vec<_>>()
    };
    let query = make_half(Q_HEADS * HEAD_DIM);
    let kv_elems = KEY_COUNT * KV_HEADS * HEAD_DIM;
    let key = make_half(kv_elems);
    let value = make_half(kv_elems);
    Inputs {
        queries: upload_u16(device, &query),
        keys: upload_u16(device, &key),
        values: upload_u16(device, &value),
        query_positions: upload_u32(device, &[KEY_COUNT as u32]),
        key_positions: upload_u32(device, &(0..KEY_COUNT as u32).collect::<Vec<_>>()),
    }
}

fn params() -> Params {
    Params {
        queries: 1,
        q_heads: Q_HEADS as u32,
        kv_heads: KV_HEADS as u32,
        head_dim: HEAD_DIM as u32,
        key_count: KEY_COUNT as u32,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        window: 0,
        splits: SPLITS as u32,
        keys_per_split: (KEY_COUNT / SPLITS) as u32,
        pass_begin: 0,
        pass_keys: 0,
    }
}

fn dispatch<'a>(
    pipeline: &ComputePipelineState,
    queue: &'a metal::CommandQueue,
    inputs: &Inputs,
    partials: &Buffer,
) -> MetalEncoder<'a> {
    let mut encoder = MetalEncoder::new(queue).expect("attention schedule encoder");
    encoder
        .dispatch_groups(
            pipeline,
            &[
                Some(&inputs.queries),
                Some(&inputs.keys),
                Some(&inputs.values),
                Some(&inputs.query_positions),
                Some(&inputs.key_positions),
                Some(partials),
            ],
            bytemuck_params(&params()),
            (SPLITS * KV_HEADS) as u64,
            256,
        )
        .expect("encode attention decode schedule");
    encoder
}

fn bytemuck_params(value: &Params) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(
            (value as *const Params).cast::<u8>(),
            std::mem::size_of::<Params>(),
        )
    }
}

fn partial_values(buffer: &Buffer) -> Vec<u32> {
    let len = SPLITS * Q_HEADS * (HEAD_DIM + 2);
    let ptr = buffer.as_ref().contents() as *const u32;
    (0..len).map(|i| unsafe { ptr.add(i).read() }).collect()
}

#[test]
fn head_major_decode_mapping_matches_partials_and_detects_store_mutation() {
    let Some(device) = Device::system_default() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let queue = device.new_command_queue().to_owned();
    let production = pipeline(&device, false, false);
    let candidate = pipeline(&device, true, false);
    let sabotaged = pipeline(&device, true, true);
    let inputs = inputs(&device, 0x1a92_63d7);
    let partial_bytes = (SPLITS * Q_HEADS * (HEAD_DIM + 2) * 4) as u64;
    let a = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    let b = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    let bad = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    let mut run = |pipeline: &ComputePipelineState, output: &Buffer| {
        dispatch(pipeline, &queue, &inputs, output)
            .commit_and_wait()
            .expect("wait for attention schedule");
        partial_values(output)
    };
    let expected = run(&production, &a);
    let actual = run(&candidate, &b);
    assert!(
        expected
            .iter()
            .all(|bits| f32::from_bits(*bits).is_finite()),
        "production decode mapping left a partial unwritten"
    );
    assert!(
        actual.iter().all(|bits| f32::from_bits(*bits).is_finite()),
        "head-major decode mapping left a partial unwritten"
    );
    assert_eq!(
        actual, expected,
        "head-major mapping changed raw partial bits"
    );
    let corrupted = run(&sabotaged, &bad);
    assert_ne!(
        corrupted, expected,
        "fail-first partial-store mutation unexpectedly preserved raw output"
    );
}

#[test]
#[ignore = "microbenchmark; run explicitly after raw partial parity passes"]
fn head_major_decode_mapping_streaming_microbenchmark() {
    const ROTATIONS: usize = 4;
    const SAMPLES: usize = 20;
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let production = pipeline(&device, false, false);
    let candidate = pipeline(&device, true, false);
    let inputs: Vec<Inputs> = (0..ROTATIONS)
        .map(|i| inputs(&device, 0xa17c_55e1 + i as u32))
        .collect();
    let partial_bytes = (SPLITS * Q_HEADS * (HEAD_DIM + 2) * 4) as u64;
    let a = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    let b = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    let c = device.new_buffer(partial_bytes, MTLResourceOptions::StorageModeShared);
    for input in &inputs {
        for kernel in [&production, &candidate] {
            dispatch(kernel, &queue, input, &a)
                .commit_and_wait()
                .expect("warm attention schedule and rotated KV buffers");
        }
    }
    let candidate_first = [
        true, false, false, true, false, true, true, false, true, false, false, true, true, false,
        true, false, false, true, false, true,
    ];
    for sample in 0..SAMPLES {
        let input = &inputs[sample % ROTATIONS];
        let order = if candidate_first[sample] {
            [
                ("head_a", &candidate, &a),
                ("prod", &production, &b),
                ("head_b", &candidate, &c),
            ]
        } else {
            [
                ("prod_a", &production, &a),
                ("head", &candidate, &b),
                ("prod_b", &production, &c),
            ]
        };
        for (label, pipeline, output) in order {
            let mut encoder = dispatch(pipeline, &queue, input, output);
            encoder
                .commit_stamped_and_wait(label)
                .expect("finish attention schedule benchmark dispatch");
            let gpu_ms: f64 = encoder
                .take_gpu_stamps()
                .iter()
                .map(|stamp| stamp.own_ms)
                .sum();
            let kv_bytes = (KEY_COUNT * KV_HEADS * HEAD_DIM * 4) as f64;
            let gbps = kv_bytes / (gpu_ms.max(1e-9) * 1e-3) / 1e9;
            println!(
                "sample={sample} variant={label} groups={} gpu_ms={gpu_ms:.3} KV_GBps={gbps:.2}",
                SPLITS * KV_HEADS
            );
        }
    }
}
