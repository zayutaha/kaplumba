use half::f16;
use kaplumba_kernels::attention::{
    AttentionEncodeRequest, AttentionKernels, AttentionQk, SlidingAttentionEncodeRequest,
    decode_partial_elements,
};
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Buffer, CommandQueue, Device, MTLResourceOptions};

const Q_HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 256;
const STREAM: usize = KV_HEADS * HEAD_DIM;
const HISTORY_CAP: usize = 4;
const BASELINE_CAP: usize = 8;
const START: usize = 7;
const TOKENS: usize = 3;
const END: usize = START + TOKENS;
const KEY_COUNT: usize = 8;
const WINDOW: usize = 4;
const EMPTY: u32 = u32::MAX;

struct Fixture {
    device: Device,
    queue: CommandQueue,
    kernels: AttentionKernels,
}

impl Fixture {
    fn new() -> Self {
        let device = Device::system_default().expect("Metal device");
        let queue = device.new_command_queue().to_owned();
        Self {
            kernels: AttentionKernels::new().expect("attention pipelines"),
            device,
            queue,
        }
    }

    fn u16(&self, values: &[u16]) -> Buffer {
        self.device.new_buffer_with_data(
            values.as_ptr() as *const std::ffi::c_void,
            (values.len() * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn u32(&self, values: &[u32]) -> Buffer {
        self.device.new_buffer_with_data(
            values.as_ptr() as *const std::ffi::c_void,
            (values.len() * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn output(&self, queries: usize) -> Buffer {
        self.device.new_buffer(
            (queries * Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn read(&self, buffer: &Buffer, elements: usize) -> Vec<u16> {
        unsafe { std::slice::from_raw_parts(buffer.contents() as *const u16, elements).to_vec() }
    }
}

fn row(position: usize, salt: usize) -> Vec<u16> {
    (0..STREAM)
        .map(|i| {
            let x = (((position * 17 + i * 7 + salt) % 101) as f32 - 50.0) * 0.001;
            f16::from_f32(x).to_bits()
        })
        .collect()
}

fn latest_position(slot: usize) -> usize {
    slot + ((END - 1 - slot) / BASELINE_CAP) * BASELINE_CAP
}

fn assert_bits(label: &str, expected: &[u16], actual: &[u16]) {
    assert_eq!(expected.len(), actual.len(), "{label}: length differs");
    if let Some(index) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        panic!(
            "{label}: fp16 mismatch at element {index}: baseline=0x{:04x}, candidate=0x{:04x}",
            expected[index], actual[index]
        );
    }
}

#[test]
fn bounded_history_prefill_and_decode_match_baseline_fp16_bits() {
    let fixture = Fixture::new();
    let mut baseline_keys = vec![0u16; KEY_COUNT * STREAM];
    let mut baseline_values = vec![0u16; KEY_COUNT * STREAM];
    let mut baseline_positions = vec![0u32; KEY_COUNT];
    for slot in 0..KEY_COUNT {
        let position = latest_position(slot);
        baseline_positions[slot] = position as u32;
        baseline_keys[slot * STREAM..(slot + 1) * STREAM].copy_from_slice(&row(position, 1));
        baseline_values[slot * STREAM..(slot + 1) * STREAM].copy_from_slice(&row(position, 39));
    }

    let mut history_keys = vec![0u16; HISTORY_CAP * STREAM];
    let mut history_values = vec![0u16; HISTORY_CAP * STREAM];
    let mut history_positions = vec![EMPTY; HISTORY_CAP];
    for position in 3..START {
        let slot = position % HISTORY_CAP;
        history_positions[slot] = position as u32;
        history_keys[slot * STREAM..(slot + 1) * STREAM].copy_from_slice(&row(position, 1));
        history_values[slot * STREAM..(slot + 1) * STREAM].copy_from_slice(&row(position, 39));
    }
    let current_keys: Vec<u16> = (START..END).flat_map(|p| row(p, 1)).collect();
    let current_values: Vec<u16> = (START..END).flat_map(|p| row(p, 39)).collect();
    let query_data: Vec<u16> = (0..TOKENS)
        .flat_map(|q| {
            (0..Q_HEADS * HEAD_DIM).map(move |i| {
                f16::from_f32((((q * 13 + i * 5) % 71) as f32 - 35.0) * 0.001).to_bits()
            })
        })
        .collect();
    let history_keys = fixture.u16(&history_keys);
    let history_values = fixture.u16(&history_values);
    let history_positions = fixture.u32(&history_positions);
    let current_keys = fixture.u16(&current_keys);
    let current_values = fixture.u16(&current_values);
    let queries = fixture.u16(&query_data);
    let baseline_keys = fixture.u16(&baseline_keys);
    let baseline_values = fixture.u16(&baseline_values);
    let baseline_positions = fixture.u32(&baseline_positions);
    let query_positions = fixture.u32(&[7, 8, 9]);
    let baseline_prefill = fixture.output(TOKENS);
    let history_prefill = fixture.output(TOKENS);
    let baseline_decode = fixture.output(1);
    let history_decode = fixture.output(1);
    let baseline_decode_single = fixture.output(1);
    let history_decode_single = fixture.output(1);
    let partials_a = fixture.device.new_buffer(
        (decode_partial_elements(Q_HEADS, HEAD_DIM) * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let partials_b = fixture.device.new_buffer(
        (decode_partial_elements(Q_HEADS, HEAD_DIM) * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let prefill_request = AttentionEncodeRequest {
        queries: &queries,
        keys: &baseline_keys,
        values: &baseline_values,
        query_positions: &query_positions,
        key_positions: &baseline_positions,
        output: &baseline_prefill,
        queries_count: TOKENS,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        key_count: KEY_COUNT,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        window: WINDOW,
    };
    let mut encoder = MetalEncoder::new(&fixture.queue).expect("encoder");
    fixture
        .kernels
        .encode_online_attention_qk(&mut encoder, prefill_request, AttentionQk::Scalar)
        .expect("baseline prefill");
    fixture
        .kernels
        .encode_sliding_history_attention(
            &mut encoder,
            SlidingAttentionEncodeRequest {
                attention: AttentionEncodeRequest {
                    keys: &history_keys,
                    values: &history_values,
                    key_positions: &history_positions,
                    ..AttentionEncodeRequest {
                        output: &history_prefill,
                        ..prefill_request
                    }
                },
                current_keys: &current_keys,
                current_values: &current_values,
                current_start: START,
                current_count: TOKENS,
                history_capacity: HISTORY_CAP,
                baseline_capacity: BASELINE_CAP,
            },
            None,
        )
        .expect("history prefill");
    encoder.commit_and_wait().expect("prefill completion");
    assert_bits(
        "prefill",
        &fixture.read(&baseline_prefill, TOKENS * Q_HEADS * HEAD_DIM),
        &fixture.read(&history_prefill, TOKENS * Q_HEADS * HEAD_DIM),
    );

    let decode_query = fixture.u16(&query_data[2 * Q_HEADS * HEAD_DIM..]);
    let decode_position = fixture.u32(&[9]);
    let decode_request = AttentionEncodeRequest {
        queries: &decode_query,
        keys: &baseline_keys,
        values: &baseline_values,
        query_positions: &decode_position,
        key_positions: &baseline_positions,
        output: &baseline_decode,
        queries_count: 1,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        key_count: KEY_COUNT,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        window: WINDOW,
    };
    let mut encoder = MetalEncoder::new(&fixture.queue).expect("encoder");
    fixture
        .kernels
        .encode_online_attention_split(&mut encoder, decode_request, &partials_a)
        .expect("baseline decode");
    fixture
        .kernels
        .encode_sliding_history_attention(
            &mut encoder,
            SlidingAttentionEncodeRequest {
                attention: AttentionEncodeRequest {
                    keys: &history_keys,
                    values: &history_values,
                    key_positions: &history_positions,
                    ..AttentionEncodeRequest {
                        output: &history_decode,
                        ..decode_request
                    }
                },
                current_keys: &current_keys,
                current_values: &current_values,
                current_start: START,
                current_count: TOKENS,
                history_capacity: HISTORY_CAP,
                baseline_capacity: BASELINE_CAP,
            },
            Some(&partials_b),
        )
        .expect("history decode");
    let single_index = kaplumba_kernels::attention::decode_gqa_index(HEAD_DIM, Q_HEADS, KV_HEADS)
        .expect("single-pass shape");
    fixture
        .kernels
        .encode_decode_single_pass(
            &mut encoder,
            AttentionEncodeRequest {
                output: &baseline_decode_single,
                ..decode_request
            },
            single_index,
        )
        .expect("baseline single-pass decode");
    fixture
        .kernels
        .encode_sliding_history_attention(
            &mut encoder,
            SlidingAttentionEncodeRequest {
                attention: AttentionEncodeRequest {
                    keys: &history_keys,
                    values: &history_values,
                    key_positions: &history_positions,
                    output: &history_decode_single,
                    ..decode_request
                },
                current_keys: &current_keys,
                current_values: &current_values,
                current_start: START,
                current_count: TOKENS,
                history_capacity: HISTORY_CAP,
                baseline_capacity: BASELINE_CAP,
            },
            None,
        )
        .expect("history single-pass decode");
    encoder.commit_and_wait().expect("decode completion");
    assert_bits(
        "decode",
        &fixture.read(&baseline_decode, Q_HEADS * HEAD_DIM),
        &fixture.read(&history_decode, Q_HEADS * HEAD_DIM),
    );
    assert_bits(
        "single-pass decode",
        &fixture.read(&baseline_decode_single, Q_HEADS * HEAD_DIM),
        &fixture.read(&history_decode_single, Q_HEADS * HEAD_DIM),
    );

    // A decode beyond 1024 keys uses multiple partials. Keep the physical
    // baseline capacity at 2048 while the history ring stores only 1024 rows.
    let long_start = 1024usize;
    let long_count = long_start + 1;
    let long_positions: Vec<u32> = (0..long_count as u32).collect();
    let long_keys: Vec<u16> = (0..long_count).flat_map(|p| row(p, 1)).collect();
    let long_values: Vec<u16> = (0..long_count).flat_map(|p| row(p, 39)).collect();
    let mut long_history_keys = vec![0u16; long_start * STREAM];
    let mut long_history_values = vec![0u16; long_start * STREAM];
    let mut long_history_positions = vec![EMPTY; long_start];
    for position in 0..long_start {
        long_history_positions[position] = position as u32;
        long_history_keys[position * STREAM..(position + 1) * STREAM]
            .copy_from_slice(&row(position, 1));
        long_history_values[position * STREAM..(position + 1) * STREAM]
            .copy_from_slice(&row(position, 39));
    }
    let long_baseline_keys = fixture.u16(&long_keys);
    let long_baseline_values = fixture.u16(&long_values);
    let long_baseline_positions = fixture.u32(&long_positions);
    let long_history_keys = fixture.u16(&long_history_keys);
    let long_history_values = fixture.u16(&long_history_values);
    let long_history_positions = fixture.u32(&long_history_positions);
    let long_current_keys = fixture.u16(&row(long_start, 1));
    let long_current_values = fixture.u16(&row(long_start, 39));
    let long_query_positions = fixture.u32(&[long_start as u32]);
    let long_baseline_output = fixture.output(1);
    let long_history_output = fixture.output(1);
    let splits = kaplumba_kernels::attention::decode_splits(Q_HEADS, KV_HEADS, long_count);
    assert_eq!(splits, 16, "fixture must exercise the active split policy");
    let long_partials_a = fixture.device.new_buffer(
        (decode_partial_elements(Q_HEADS, HEAD_DIM) * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let long_partials_b = fixture.device.new_buffer(
        (decode_partial_elements(Q_HEADS, HEAD_DIM) * 4) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let long_request = AttentionEncodeRequest {
        queries: &decode_query,
        keys: &long_baseline_keys,
        values: &long_baseline_values,
        query_positions: &long_query_positions,
        key_positions: &long_baseline_positions,
        output: &long_baseline_output,
        queries_count: 1,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        key_count: long_count,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        window: WINDOW,
    };
    let mut encoder = MetalEncoder::new(&fixture.queue).expect("encoder");
    fixture
        .kernels
        .encode_online_attention_split(&mut encoder, long_request, &long_partials_a)
        .expect("baseline multi-split decode");
    fixture
        .kernels
        .encode_sliding_history_attention(
            &mut encoder,
            SlidingAttentionEncodeRequest {
                attention: AttentionEncodeRequest {
                    keys: &long_history_keys,
                    values: &long_history_values,
                    key_positions: &long_history_positions,
                    output: &long_history_output,
                    ..long_request
                },
                current_keys: &long_current_keys,
                current_values: &long_current_values,
                current_start: long_start,
                current_count: 1,
                history_capacity: long_start,
                baseline_capacity: 2048,
            },
            Some(&long_partials_b),
        )
        .expect("history multi-split decode");
    encoder.commit_and_wait().expect("multi-split completion");
    assert_bits(
        "multi-split decode",
        &fixture.read(&long_baseline_output, Q_HEADS * HEAD_DIM),
        &fixture.read(&long_history_output, Q_HEADS * HEAD_DIM),
    );
}
