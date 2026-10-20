use std::mem::size_of;

use half::f16;
use kaplumba_engine::gpu_cache::GpuKvCache;
use kaplumba_kernels::attention::{
    AttentionEncodeRequest, AttentionKernels, SlidingAttentionEncodeRequest,
    decode_partial_elements,
};
use kaplumba_kernels::elements::ElementKernels;
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Device, MTLResourceOptions};

const Q_HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 256;
const STREAM: usize = KV_HEADS * HEAD_DIM;
const WINDOW: usize = 4;
const MAX_CHUNK: usize = 6;

fn row(position: usize, salt: usize, width: usize) -> Vec<u16> {
    (0..width)
        .map(|index| {
            let value = (((position * 17 + index * 7 + salt) % 101) as f32 - 50.0) * 0.001;
            f16::from_f32(value).to_bits()
        })
        .collect()
}

fn upload(device: &Device, data: &[u16]) -> metal::Buffer {
    device.new_buffer_with_data(
        data.as_ptr().cast(),
        (data.len() * size_of::<u16>()) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn output(device: &Device, tokens: usize) -> metal::Buffer {
    device.new_buffer(
        (tokens * Q_HEADS * HEAD_DIM * size_of::<u16>()) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

fn read(buffer: &metal::Buffer, count: usize) -> Vec<u16> {
    unsafe { std::slice::from_raw_parts(buffer.contents() as *const u16, count).to_vec() }
}

fn assert_bits(expected: &[u16], actual: &[u16], position: usize) {
    assert_eq!(expected.len(), actual.len());
    if let Some(index) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        panic!(
            "chunk at {position}: FP16 mismatch at {index}: baseline=0x{:04x}, history=0x{:04x}",
            expected[index], actual[index]
        );
    }
}

#[test]
fn bounded_cache_matches_baseline_across_prefill_wrap_decode_and_retract() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue().to_owned();
    let elements = ElementKernels::shared().expect("element pipelines");
    let attention = AttentionKernels::new().expect("attention pipelines");
    let mut baseline = GpuKvCache::new(&device, 2, KV_HEADS, HEAD_DIM).unwrap();
    let mut history = GpuKvCache::new_sliding_history(&device, 2, KV_HEADS, HEAD_DIM).unwrap();
    let chunks = [3usize, 3, 6];

    for tokens in chunks.into_iter().chain([1]) {
        if baseline.next_position() == 12 {
            baseline.retract(1);
            history.retract(1);
        }
        let position = baseline.next_position();
        let max_capacity = WINDOW + MAX_CHUNK;
        baseline
            .ensure_sliding_capacity(&device, WINDOW, tokens, max_capacity)
            .unwrap();
        history
            .ensure_sliding_capacity(&device, WINDOW, tokens, max_capacity)
            .unwrap();
        assert_eq!(history.baseline_capacity(), baseline.capacity());
        assert!(history.capacity() <= WINDOW);

        let current_keys = upload(
            &device,
            &(position..position + tokens)
                .flat_map(|p| row(p, 1, STREAM))
                .collect::<Vec<_>>(),
        );
        let current_values = upload(
            &device,
            &(position..position + tokens)
                .flat_map(|p| row(p, 39, STREAM))
                .collect::<Vec<_>>(),
        );
        let queries = upload(
            &device,
            &(0..tokens)
                .flat_map(|q| row(position + q, 71, Q_HEADS * HEAD_DIM))
                .collect::<Vec<_>>(),
        );
        let query_positions = device.new_buffer_with_data(
            (position..position + tokens)
                .map(|p| p as u32)
                .collect::<Vec<_>>()
                .as_ptr()
                .cast(),
            (tokens * size_of::<u32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let baseline_slot = baseline.slot_for(position, false);
        let baseline_count = baseline.capacity().min(position + tokens);
        let history_count = history.baseline_capacity().min(position + tokens);
        let baseline_output = output(&device, tokens);
        let history_output = output(&device, tokens);
        let mut encoder = MetalEncoder::new(&queue).unwrap();
        elements
            .encode_cache_append(
                &mut encoder,
                &current_keys,
                &current_values,
                baseline.keys(),
                baseline.values(),
                baseline.positions(),
                tokens,
                STREAM,
                baseline.capacity(),
                baseline_slot,
                position,
            )
            .unwrap();
        baseline.advance(tokens);
        let baseline_request = AttentionEncodeRequest {
            queries: &queries,
            keys: baseline.keys(),
            values: baseline.values(),
            query_positions: &query_positions,
            key_positions: baseline.positions(),
            output: &baseline_output,
            queries_count: tokens,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            key_count: baseline_count,
            scale: 1.0 / (HEAD_DIM as f32).sqrt(),
            window: WINDOW,
        };
        attention
            .encode_online_attention_qk(
                &mut encoder,
                baseline_request,
                kaplumba_kernels::attention::AttentionQk::Scalar,
            )
            .unwrap();
        let partials = device.new_buffer(
            (decode_partial_elements(Q_HEADS, HEAD_DIM) * size_of::<f32>()) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        attention
            .encode_sliding_history_attention(
                &mut encoder,
                SlidingAttentionEncodeRequest {
                    attention: AttentionEncodeRequest {
                        keys: history.keys(),
                        values: history.values(),
                        key_positions: history.positions(),
                        output: &history_output,
                        key_count: history_count,
                        ..baseline_request
                    },
                    current_keys: &current_keys,
                    current_values: &current_values,
                    current_start: position,
                    current_count: tokens,
                    history_capacity: history.capacity(),
                    baseline_capacity: history.baseline_capacity(),
                },
                (tokens == 1).then_some(&partials),
            )
            .unwrap();

        let append_count = tokens.min(WINDOW);
        let source_start = tokens - append_count;
        elements
            .encode_cache_append_rows(
                &mut encoder,
                &current_keys,
                &current_values,
                history.keys(),
                history.values(),
                history.positions(),
                append_count,
                STREAM,
                history.capacity(),
                (position + source_start) % history.capacity(),
                position,
                source_start,
            )
            .unwrap();
        history.advance(tokens);
        encoder.commit_and_wait().unwrap();
        assert_bits(
            &read(&baseline_output, tokens * Q_HEADS * HEAD_DIM),
            &read(&history_output, tokens * Q_HEADS * HEAD_DIM),
            position,
        );
    }

    assert_eq!(baseline.next_position(), 12);
    assert_eq!(history.next_position(), 12);
    assert_eq!(history.capacity(), WINDOW);
}
