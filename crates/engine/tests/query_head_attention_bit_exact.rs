//! Bit-exact parity and GPU performance benchmark for Query-Head Single-Pass
//! Decode Attention vs baseline AttentionKernels on sliding shape (32q / 16kv / head_dim 256).

use half::f16;
use kaplumba_kernels::attention::{AttentionEncodeRequest, AttentionKernels, decode_gqa_index};
use kaplumba_kernels::encoder::MetalEncoder;
use metal::{Buffer, CompileOptions, ComputePipelineState, Device, MTLResourceOptions};

#[repr(C)]
struct AttentionParams {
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

const Q_HEADS: usize = 32;
const KV_HEADS: usize = 16;
const HEAD_DIM: usize = 256;
const WINDOW: usize = 1024;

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

fn raw_u16(buffer: &Buffer, n: usize) -> Vec<u16> {
    let ptr = buffer.as_ref().contents() as *const u16;
    (0..n)
        .map(|index| unsafe { ptr.add(index).read() })
        .collect()
}

fn params_bytes<T: Sized>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

struct Fixture {
    device: Device,
    queue: metal::CommandQueue,
    kernels: AttentionKernels,
}

impl Fixture {
    fn new() -> Option<Self> {
        let device = Device::system_default()?;
        let queue = device.new_command_queue().to_owned();
        let kernels = AttentionKernels::new().ok()?;
        Some(Self {
            device,
            queue,
            kernels,
        })
    }

    fn generate_data(
        &self,
        key_count: usize,
        seed: u32,
    ) -> (Buffer, Buffer, Buffer, Buffer, Buffer) {
        let mut state = seed;
        let mut next_f16 = || -> u16 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let val = ((state as f32 / u32::MAX as f32) - 0.5) * 0.1;
            f16::from_f32(val).to_bits()
        };

        // queries: [1, Q_HEADS, HEAD_DIM]
        let queries_vec: Vec<u16> = (0..Q_HEADS * HEAD_DIM).map(|_| next_f16()).collect();
        // keys: [key_count, KV_HEADS, HEAD_DIM]
        let keys_vec: Vec<u16> = (0..key_count * KV_HEADS * HEAD_DIM)
            .map(|_| next_f16())
            .collect();
        // values: [key_count, KV_HEADS, HEAD_DIM]
        let values_vec: Vec<u16> = (0..key_count * KV_HEADS * HEAD_DIM)
            .map(|_| next_f16())
            .collect();

        let query_positions = vec![key_count as u32];
        let key_positions: Vec<u32> = (0..key_count as u32).collect();

        (
            upload_u16(&self.device, &queries_vec),
            upload_u16(&self.device, &keys_vec),
            upload_u16(&self.device, &values_vec),
            upload_u32(&self.device, &query_positions),
            upload_u32(&self.device, &key_positions),
        )
    }
}

const CANDIDATE_KERNEL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct AttentionParams {
    uint queries;
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint key_count;
    float scale;
    uint window;
    uint splits;
    uint keys_per_split;
    uint pass_begin;
    uint pass_keys;
};

static inline float2 unpack_half2(uint v) {
    return float2(as_type<half2>(v));
}

kernel void attention_decode_single_query_head_256_2(
    const device half *queries [[buffer(0)]],
    const device half *keys [[buffer(1)]],
    const device half *values [[buffer(2)]],
    const device uint *query_positions [[buffer(3)]],
    const device uint *key_positions [[buffer(4)]],
    device half *output [[buffer(5)]],
    constant AttentionParams &params [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]]) {
    constexpr float NEG = -1.701411733864e+38f;
    constexpr int HEAD_DIM = 256;
    constexpr int VPT = 8;

    const uint head = tgid; // 0..31
    const uint groups = params.q_heads / params.kv_heads; // 2
    const uint key_head = head / groups; // 0..15
    const uint query_base = head * uint(HEAD_DIM);
    const uint q_abs = query_positions[0];
    const uint kv_stride = params.kv_heads * uint(HEAD_DIM);
    const uint head_base = key_head * uint(HEAD_DIM);
    const device half *qrow = queries + query_base;

    threadgroup float qf[HEAD_DIM];
    const uint lane = tid;
    // 32 threads stage 256 floats (8 floats per lane)
    for (int c = int(lane); c < HEAD_DIM / 4; c += 32) {
        const uint2 qraw = *reinterpret_cast<const device uint2 *>(qrow + 4 * c);
        const float2 h0 = unpack_half2(qraw.x);
        const float2 h1 = unpack_half2(qraw.y);
        qf[4 * c + 0] = h0.x;
        qf[4 * c + 1] = h0.y;
        qf[4 * c + 2] = h1.x;
        qf[4 * c + 3] = h1.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane_dim = lane * uint(VPT);
    float4 acc_lo = float4(0.0f);
    float4 acc_hi = float4(0.0f);
    float m = NEG;
    float s = 0.0f;

    for (uint base = 0u; base < params.key_count; base += 32u) {
        const uint n = min(32u, params.key_count - base);
        const uint k = base + lane;

        float score = NEG;
        bool live = (k < params.key_count);
        if (live) {
            const uint k_abs = key_positions[k];
            live = (k_abs <= q_abs) && (params.window == 0u || (q_abs - k_abs) < params.window);
        }
        if (live) {
            const device half *krow = keys + k * kv_stride + head_base;
            float dot = 0.0f;
            for (int i = 0; i < HEAD_DIM / 4; ++i) {
                const uint2 kraw = *reinterpret_cast<const device uint2 *>(krow + 4 * i);
                const float2 kh0 = unpack_half2(kraw.x);
                const float2 kh1 = unpack_half2(kraw.y);
                const float4 qv = *reinterpret_cast<const threadgroup float4 *>(qf + 4 * i);
                dot += qv.x * kh0.x;
                dot += qv.y * kh0.y;
                dot += qv.z * kh1.x;
                dot += qv.w * kh1.y;
            }
            score = dot * params.scale;
        }

        const float m_old = m;
        m = simd_max(max(m, score));
        const float ms = exp(m_old - m);
        const float w = live ? exp(score - m) : 0.0f;
        s = s * ms + simd_sum(w);

        acc_lo *= ms;
        acc_hi *= ms;

        for (uint t = 0; t < n; ++t) {
            const float wt = simd_shuffle(w, t);
            if (wt == 0.0f) {
                continue;
            }
            const device half *vrow = values + (base + t) * kv_stride + head_base + lane_dim;
            const uint4 raw = *reinterpret_cast<const device uint4 *>(vrow);
            const float2 vlo0 = unpack_half2(raw.x);
            const float2 vlo1 = unpack_half2(raw.y);
            const float2 vhi0 = unpack_half2(raw.z);
            const float2 vhi1 = unpack_half2(raw.w);
            acc_lo += wt * float4(vlo0, vlo1);
            acc_hi += wt * float4(vhi0, vhi1);
        }
    }

    const float norm = s > 0.0f ? 1.0f / s : 0.0f;
    device half *orow = output + query_base + lane_dim;
    const float4 lo = acc_lo * norm;
    const float4 hi = acc_hi * norm;
    *reinterpret_cast<device half2 *>(orow + 0) = half2(half(lo.x), half(lo.y));
    *reinterpret_cast<device half2 *>(orow + 2) = half2(half(lo.z), half(lo.w));
    *reinterpret_cast<device half2 *>(orow + 4) = half2(half(hi.x), half(hi.y));
    *reinterpret_cast<device half2 *>(orow + 6) = half2(half(hi.z), half(hi.w));
}
"#;

fn build_candidate_pipeline(device: &Device, sabotage: bool) -> ComputePipelineState {
    let mut src = CANDIDATE_KERNEL_SOURCE.to_string();
    if sabotage {
        src = src.replace(
            "acc_lo += wt * float4(vlo0, vlo1);",
            "acc_lo += 999.0f * float4(vlo0, vlo1);",
        );
    }
    let options = CompileOptions::new();
    let library = device
        .new_library_with_source(&src, &options)
        .expect("compile candidate attention kernel");
    let function = library
        .get_function("attention_decode_single_query_head_256_2", None)
        .expect("find candidate function");
    device
        .new_compute_pipeline_state_with_function(&function)
        .expect("build compute pipeline")
}

#[test]
fn test_query_head_attention_bit_exact_against_single_pass() {
    let Some(fx) = Fixture::new() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let candidate = build_candidate_pipeline(&fx.device, false);
    let gqa_idx = decode_gqa_index(HEAD_DIM, Q_HEADS, KV_HEADS).expect("gqa index");

    for key_count in [1usize, 16, 31, 32, 33, 64, 127, 128, 256, 512, 1024] {
        let (q, k, v, q_pos, k_pos) = fx.generate_data(key_count, 0x1234 + key_count as u32);
        let out_baseline = fx.device.new_buffer(
            (Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_candidate = fx.device.new_buffer(
            (Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let req_baseline = AttentionEncodeRequest {
            queries: &q,
            keys: &k,
            values: &v,
            query_positions: &q_pos,
            key_positions: &k_pos,
            output: &out_baseline,
            queries_count: 1,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            key_count,
            scale: 1.0,
            window: WINDOW,
        };

        // Run baseline single-pass
        {
            let mut enc = MetalEncoder::new(&fx.queue).expect("encoder");
            fx.kernels
                .encode_decode_single_pass(&mut enc, req_baseline, gqa_idx)
                .expect("encode single pass baseline");
            enc.commit_and_wait().expect("wait");
        }

        // Run candidate query-head single-pass
        {
            let params = AttentionParams {
                queries: 1,
                q_heads: Q_HEADS as u32,
                kv_heads: KV_HEADS as u32,
                head_dim: HEAD_DIM as u32,
                key_count: key_count as u32,
                scale: 1.0,
                window: WINDOW as u32,
                splits: 0,
                keys_per_split: 0,
                pass_begin: 0,
                pass_keys: 0,
            };
            let mut enc = MetalEncoder::new(&fx.queue).expect("encoder");
            enc.dispatch_groups(
                &candidate,
                &[
                    Some(&q),
                    Some(&k),
                    Some(&v),
                    Some(&q_pos),
                    Some(&k_pos),
                    Some(&out_candidate),
                ],
                params_bytes(&params),
                Q_HEADS as u64, // 32 threadgroups
                32,             // 32 threads per threadgroup
            )
            .expect("dispatch candidate");
            enc.commit_and_wait().expect("wait");
        }

        let base_words = raw_u16(&out_baseline, Q_HEADS * HEAD_DIM);
        let cand_words = raw_u16(&out_candidate, Q_HEADS * HEAD_DIM);

        assert_eq!(
            base_words.len(),
            cand_words.len(),
            "output buffer length mismatch"
        );
        for i in 0..base_words.len() {
            assert_eq!(
                base_words[i],
                cand_words[i],
                "Mismatch at key_count {key_count}, index {i} (head {}, dim {}): base=0x{:04x} ({:?}), cand=0x{:04x} ({:?})",
                i / HEAD_DIM,
                i % HEAD_DIM,
                base_words[i],
                f16::from_bits(base_words[i]),
                cand_words[i],
                f16::from_bits(cand_words[i])
            );
        }
    }
    println!("SUCCESS: 100% bit-exact across all key counts (1 to 1024)!");
}

#[test]
#[should_panic(expected = "Mismatch at key_count")]
fn test_query_head_attention_sabotage_fails() {
    let Some(fx) = Fixture::new() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let sabotaged = build_candidate_pipeline(&fx.device, true);
    let gqa_idx = decode_gqa_index(HEAD_DIM, Q_HEADS, KV_HEADS).expect("gqa index");

    let key_count = 64usize;
    let (q, k, v, q_pos, k_pos) = fx.generate_data(key_count, 0x5678);
    let out_baseline = fx.device.new_buffer(
        (Q_HEADS * HEAD_DIM * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let out_sabotaged = fx.device.new_buffer(
        (Q_HEADS * HEAD_DIM * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );

    let req_baseline = AttentionEncodeRequest {
        queries: &q,
        keys: &k,
        values: &v,
        query_positions: &q_pos,
        key_positions: &k_pos,
        output: &out_baseline,
        queries_count: 1,
        q_heads: Q_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        key_count,
        scale: 1.0,
        window: WINDOW,
    };

    {
        let mut enc = MetalEncoder::new(&fx.queue).expect("encoder");
        fx.kernels
            .encode_decode_single_pass(&mut enc, req_baseline, gqa_idx)
            .expect("encode single pass baseline");
        enc.commit_and_wait().expect("wait");
    }

    {
        let params = AttentionParams {
            queries: 1,
            q_heads: Q_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            key_count: key_count as u32,
            scale: 1.0,
            window: WINDOW as u32,
            splits: 0,
            keys_per_split: 0,
            pass_begin: 0,
            pass_keys: 0,
        };
        let mut enc = MetalEncoder::new(&fx.queue).expect("encoder");
        enc.dispatch_groups(
            &sabotaged,
            &[
                Some(&q),
                Some(&k),
                Some(&v),
                Some(&q_pos),
                Some(&k_pos),
                Some(&out_sabotaged),
            ],
            params_bytes(&params),
            Q_HEADS as u64,
            32,
        )
        .expect("dispatch sabotaged");
        enc.commit_and_wait().expect("wait");
    }

    let base_words = raw_u16(&out_baseline, Q_HEADS * HEAD_DIM);
    let sab_words = raw_u16(&out_sabotaged, Q_HEADS * HEAD_DIM);

    for i in 0..base_words.len() {
        assert_eq!(
            base_words[i], sab_words[i],
            "Mismatch at key_count {key_count}, index {i}"
        );
    }
}

#[test]
fn test_query_head_attention_performance_comparison() {
    let Some(fx) = Fixture::new() else {
        eprintln!("no Metal device; skipping");
        return;
    };
    let candidate = build_candidate_pipeline(&fx.device, false);
    let gqa_idx = decode_gqa_index(HEAD_DIM, Q_HEADS, KV_HEADS).expect("gqa index");

    println!("\n=== ATTENTION PERFORMANCE COMPARISON (50 SLIDING LAYERS PROJECTED) ===");
    println!(
        "{:<10} {:>12} {:>12} {:>12} {:>10}",
        "key_count", "split+comb", "old single", "query-head", "speedup"
    );

    for key_count in [64usize, 256, 512, 1024] {
        let (q, k, v, q_pos, k_pos) = fx.generate_data(key_count, 0x9999);
        let out_a = fx.device.new_buffer(
            (Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_b = fx.device.new_buffer(
            (Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let out_c = fx.device.new_buffer(
            (Q_HEADS * HEAD_DIM * 2) as u64,
            MTLResourceOptions::StorageModeShared,
        );
        let partials = fx.device.new_buffer(
            (kaplumba_kernels::attention::decode_partial_elements(Q_HEADS, HEAD_DIM) * 4) as u64,
            MTLResourceOptions::StorageModeShared,
        );

        let req_a = AttentionEncodeRequest {
            queries: &q,
            keys: &k,
            values: &v,
            query_positions: &q_pos,
            key_positions: &k_pos,
            output: &out_a,
            queries_count: 1,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            key_count,
            scale: 1.0,
            window: WINDOW,
        };
        let req_b = AttentionEncodeRequest {
            queries: &q,
            keys: &k,
            values: &v,
            query_positions: &q_pos,
            key_positions: &k_pos,
            output: &out_b,
            queries_count: 1,
            q_heads: Q_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            key_count,
            scale: 1.0,
            window: WINDOW,
        };

        let params = AttentionParams {
            queries: 1,
            q_heads: Q_HEADS as u32,
            kv_heads: KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            key_count: key_count as u32,
            scale: 1.0,
            window: WINDOW as u32,
            splits: 0,
            keys_per_split: 0,
            pass_begin: 0,
            pass_keys: 0,
        };

        let mut time_split = Vec::new();
        let mut time_old_single = Vec::new();
        let mut time_cand = Vec::new();

        // Warmup
        for _ in 0..3 {
            let mut enc = MetalEncoder::new(&fx.queue).unwrap();
            let _ = fx
                .kernels
                .encode_online_attention_split(&mut enc, req_a, &partials);
            enc.commit_and_wait().unwrap();
        }

        // Benchmark loop
        for _ in 0..15 {
            // Split + combine
            let mut enc1 = MetalEncoder::new(&fx.queue).unwrap();
            fx.kernels
                .encode_online_attention_split(&mut enc1, req_a, &partials)
                .unwrap();
            enc1.commit_stamped_and_wait("split_comb").unwrap();
            let s1 = enc1.take_gpu_stamps();
            let ms1: f64 = s1.iter().map(|s| s.own_ms).sum();
            time_split.push(ms1);

            // Old single pass
            let mut enc2 = MetalEncoder::new(&fx.queue).unwrap();
            fx.kernels
                .encode_decode_single_pass(&mut enc2, req_b, gqa_idx)
                .unwrap();
            enc2.commit_stamped_and_wait("old_single").unwrap();
            let s2 = enc2.take_gpu_stamps();
            let ms2: f64 = s2.iter().map(|s| s.own_ms).sum();
            time_old_single.push(ms2);

            // Candidate query-head single pass
            let mut enc3 = MetalEncoder::new(&fx.queue).unwrap();
            enc3.dispatch_groups(
                &candidate,
                &[
                    Some(&q),
                    Some(&k),
                    Some(&v),
                    Some(&q_pos),
                    Some(&k_pos),
                    Some(&out_c),
                ],
                params_bytes(&params),
                Q_HEADS as u64,
                32,
            )
            .unwrap();
            enc3.commit_stamped_and_wait("cand_single").unwrap();
            let s3 = enc3.take_gpu_stamps();
            let ms3: f64 = s3.iter().map(|s| s.own_ms).sum();
            time_cand.push(ms3);
        }

        time_split.sort_by(|a, b| a.partial_cmp(b).unwrap());
        time_old_single.sort_by(|a, b| a.partial_cmp(b).unwrap());
        time_cand.sort_by(|a, b| a.partial_cmp(b).unwrap());

        let med_split = time_split[time_split.len() / 2];
        let med_old = time_old_single[time_old_single.len() / 2];
        let med_cand = time_cand[time_cand.len() / 2];

        // 50 layers projected time
        let ms_split_50 = med_split * 50.0;
        let ms_old_50 = med_old * 50.0;
        let ms_cand_50 = med_cand * 50.0;

        let speedup = med_split / med_cand;
        println!(
            "{:<10} {:>10.3} ms {:>10.3} ms {:>10.3} ms {:>9.2}x",
            key_count, ms_split_50, ms_old_50, ms_cand_50, speedup
        );
    }
}
