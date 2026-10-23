use std::ffi::c_void;

use half::f16;
use kaplumba_kernels::elements::ElementKernels;
use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::qwen_sampling::QwenSamplingKernels;
use metal::{Device, MTLResourceOptions};

const VOCAB: usize = 4096;
const TOP_K: usize = 20;

fn reference_sample(logits: &[f32], order: &[usize], seed: u64) -> u32 {
    let maximum = logits[order[0]];
    let weights = order
        .iter()
        .map(|index| ((logits[*index] - maximum) / 0.7_f32).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f32>();
    let mut cumulative = 0.0_f32;
    let mut selected = 0;
    for (index, weight) in weights.iter().enumerate() {
        cumulative += *weight / total;
        selected = index;
        if cumulative >= 0.8 {
            break;
        }
    }
    let selected_total = weights[..=selected].iter().sum::<f32>();
    let mut state = seed;
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let unit = (((bits >> 11) as f64) / ((1_u64 << 53) as f64)) as f32;
    let target = unit * selected_total;
    let mut running = 0.0_f32;
    for (index, weight) in weights.iter().take(selected + 1).enumerate() {
        running += *weight;
        if target <= running {
            return order[index] as u32;
        }
    }
    order[selected] as u32
}

fn shared(device: &Device, bytes: usize) -> metal::Buffer {
    device.new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
}

fn shared_data<T>(device: &Device, values: &[T]) -> metal::Buffer {
    device.new_buffer_with_data(
        values.as_ptr() as *const c_void,
        std::mem::size_of_val(values) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

#[test]
fn presence_ranking_and_gpu_bitmap_update_match_cpu_reference() {
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = ElementKernels::new().expect("element kernels");
    let qwen_kernels = QwenSamplingKernels::new().expect("Qwen sampling kernels");
    let logits = (0..VOCAB)
        .map(|index| ((index * 17 % 101) as f32 / 50.0) - 1.0)
        .collect::<Vec<_>>();
    let logits_half = logits
        .iter()
        .map(|value| f16::from_f32(*value).to_bits())
        .collect::<Vec<_>>();
    let presence_tokens = [95_u32, 89];
    let repetition_tokens = [5_u32, 100];
    let mut presence = vec![0_u32; VOCAB.div_ceil(32)];
    let mut repetition = vec![0_u32; VOCAB.div_ceil(32)];
    let excluded = vec![0_u32; VOCAB.div_ceil(32)];
    for token in presence_tokens {
        presence[token as usize / 32] |= 1 << (token % 32);
    }
    for token in repetition_tokens {
        repetition[token as usize / 32] |= 1 << (token % 32);
    }
    let logits_buffer = shared_data(&device, &logits_half);
    let repetition_buffer = shared_data(&device, &repetition);
    let dirty_presence = vec![u32::MAX; presence.len()];
    let presence_buffer = shared_data(&device, &dirty_presence);
    let excluded_buffer = shared_data(&device, &excluded);
    let (count, k_padded, blocks, _) =
        ElementKernels::sample_geometry(VOCAB, TOP_K).expect("sample geometry");
    let candidates_buffer = shared(&device, blocks as usize * k_padded as usize * 8);
    let rng_seed = 0x1234_5678_9abc_def0_u64;
    let rng_buffer = shared_data(&device, &[rng_seed]);
    let token_buffer = shared(&device, 4);
    let ranked_buffer = shared(&device, TOP_K * 4);

    let mut encoder = MetalEncoder::new(&queue).expect("encoder");
    qwen_kernels
        .encode_presence_clear(&mut encoder, &presence_buffer, VOCAB)
        .expect("clear previous reply presence");
    for token in presence_tokens {
        let token_buffer = shared_data(&device, &[token]);
        qwen_kernels
            .encode_presence_update(&mut encoder, &token_buffer, &presence_buffer, VOCAB)
            .expect("seed generated prefix");
    }
    qwen_kernels
        .encode_topk_presence(
            &mut encoder,
            &logits_buffer,
            &candidates_buffer,
            &repetition_buffer,
            &presence_buffer,
            VOCAB,
            TOP_K,
            1.2,
            1.5,
        )
        .expect("presence top-k");
    kernels
        .encode_sample_draw(
            &mut encoder,
            &candidates_buffer,
            &rng_buffer,
            &repetition_buffer,
            &excluded_buffer,
            Some(&token_buffer),
            None,
            Some(&ranked_buffer),
            VOCAB,
            TOP_K,
            0.7,
            0.8,
            0.0,
            1.2,
            0,
        )
        .expect("sample draw");
    qwen_kernels
        .encode_presence_update(&mut encoder, &token_buffer, &presence_buffer, VOCAB)
        .expect("presence update");
    encoder.commit_and_wait().expect("GPU completion");

    let mut adjusted = logits_half
        .iter()
        .map(|bits| f16::from_bits(*bits).to_f32())
        .collect::<Vec<_>>();
    for token in presence_tokens {
        adjusted[token as usize] -= 1.5;
    }
    for token in repetition_tokens {
        let value = &mut adjusted[token as usize];
        *value = if *value > 0.0 {
            *value / 1.2
        } else if *value < 0.0 {
            *value * 1.2
        } else {
            *value
        };
    }
    let mut expected = (0..VOCAB).collect::<Vec<_>>();
    expected.sort_by(|left, right| {
        adjusted[*right]
            .total_cmp(&adjusted[*left])
            .then_with(|| left.cmp(right))
    });
    let ranked = unsafe {
        std::slice::from_raw_parts(ranked_buffer.contents() as *const u32, TOP_K).to_vec()
    };
    assert_eq!(
        ranked,
        expected[..TOP_K]
            .iter()
            .map(|index| *index as u32)
            .collect::<Vec<_>>()
    );

    let sampled = unsafe { *(token_buffer.contents() as *const u32) };
    assert!((sampled as usize) < VOCAB);
    assert_eq!(
        sampled,
        reference_sample(&adjusted, &expected[..TOP_K], rng_seed)
    );
    presence[sampled as usize / 32] |= 1 << (sampled % 32);
    let got_presence = unsafe {
        std::slice::from_raw_parts(presence_buffer.contents() as *const u32, VOCAB.div_ceil(32))
    };
    assert_eq!(got_presence, presence);
    assert_eq!(count as usize, VOCAB);
}
