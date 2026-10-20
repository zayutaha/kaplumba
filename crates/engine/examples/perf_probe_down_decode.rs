//! T2/R8: production-shaped ALU-free bound for the 3 bpw down projection.
//!
//! Compiles the checked-in `linear_gemv_ishizuki_k3_colmajor_2col_sk2` kernel
//! verbatim, then appends a source-extracted sibling that changes only its MCG
//! accumulation helper. Both are dispatched at K=21504, N=5376, 336 groups ×
//! 256 threads, using the same 24-word ring indexing and split-K schedule.
//!
//! This is a model-free bandwidth instrument, not a correctness implementation.
//! The control intentionally accumulates raw extracted fields, so its output is
//! not numerically comparable to production. It must still write all 2*N output
//! values. No shipping kernel, dispatcher, generator, or Python source changes.
//!
//! ```sh
//! cargo build --release -p kaplumba-engine --example perf_probe_down_decode
//! scripts/gpuq try -- ./target/release/examples/perf_probe_down_decode
//! ```

use kaplumba_kernels::encoder::MetalEncoder;
use kaplumba_kernels::linear::LinearKernels;
use metal::{ComputePipelineState, Device, MTLResourceOptions};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const K: u32 = 21_504;
const N: u32 = 5_376;
const GROUPS: u64 = 336;
const THREADS: u64 = 256;
const WORDS_PER_TILE: usize = 24;
const WEIGHT_WORDS: usize = (K as usize / 16) * (N as usize / 16) * WORDS_PER_TILE;
const WEIGHT_BYTES: usize = WEIGHT_WORDS * 4;
const COPIES: usize = 8;
const PASSES: usize = 4;
const ROUNDS: usize = 18;
const PRODUCTION: &str = "linear_gemv_ishizuki_k3_colmajor_2col_sk2";
const CONTROL: &str = "linear_gemv_ishizuki_k3_colmajor_2col_sk2_nodequant";
const ACC_CALLS: usize = 14;
const TENSOR: &str = "model.language_model.layers.0.mlp.down_proj.trellis";

const PREAMBLE: &str = r#"
#include <metal_stdlib>
using namespace metal;
static inline float decode_state_mcg(uint value) {
    value = value * 0xCBAC1FEDu;
    value = 0x3b603b60u ^ (value & 0x8fff8fffu);
    half2 h = as_type<half2>(value);
    return float(h.x + h.y);
}
"#;

const REPACKED: &str = include_str!("../../kernels/src/linear_repacked.metal");

// Retain the exact two-window/8-field unpack and float4 dot/accumulator shape.
// Three integer adds combine each four-field vector before a single conversion;
// the production MCG multiply, mask/XOR, half2 conversion/add, and per-field
// float conversions are removed. The repeated scalar is deliberate: the control
// output is garbage, but all input-vector components still feed the same dot.
const NODEQUANT_HELPER: &str = r#"
static inline void accumulate_raw_32(
    uint wa,
    uint wb,
    uint sh0,
    uint rsh0,
    float4 x,
    thread float &acc_lo,
    thread float &acc_hi) {
    const uint A_hi = (wa << sh0) | (wb >> rsh0), A_lo = wb << sh0;
    const uint4 c0 = uint4(
        extract_bits(A_hi, 16u, 16u), extract_bits(A_hi, 13u, 16u),
        extract_bits(A_hi, 10u, 16u), extract_bits(A_hi, 7u, 16u));
    const uint4 c1 = uint4(
        extract_bits(A_hi, 4u, 16u), extract_bits(A_hi, 1u, 16u),
        ((A_hi << 2) | (A_lo >> 30)) & 0xffffu,
        ((A_hi << 5) | (A_lo >> 27)) & 0xffffu);
    const float v0 = float(c0.x + c0.y + c0.z + c0.w);
    const float v1 = float(c1.x + c1.y + c1.z + c1.w);
    acc_lo += dot(x, float4(v0));
    acc_hi += dot(x, float4(v1));
}
"#;

fn source_with_control(repacked: &str) -> Result<String, String> {
    let start_marker = format!("kernel void {PRODUCTION}(");
    let start = repacked
        .find(&start_marker)
        .ok_or_else(|| format!("missing source marker: {start_marker}"))?;
    let body_start = start + start_marker.len() - 1;
    let body_end = repacked[body_start + 1..]
        .find("\nkernel void ")
        .map(|offset| body_start + 1 + offset)
        .ok_or_else(|| "production kernel has no following kernel boundary".to_string())?;
    let body = &repacked[start..body_end];
    let calls = body.matches("accumulate_mcg_32(").count();
    if calls != ACC_CALLS {
        return Err(format!(
            "expected {ACC_CALLS} production accumulate calls, found {calls}"
        ));
    }
    if body.matches(&start_marker).count() != 1 {
        return Err("production kernel entry marker is not unique".into());
    }

    let renamed = body.replacen(&start_marker, &format!("kernel void {CONTROL}("), 1);
    let sibling = renamed.replace("accumulate_mcg_32(", "accumulate_raw_32(");
    if sibling.matches("accumulate_raw_32(").count() != ACC_CALLS
        || sibling.contains("accumulate_mcg_32(")
    {
        return Err("control call-site substitution was incomplete".into());
    }

    let helper_end = repacked
        .find("\nkernel void ")
        .ok_or_else(|| "repacked shader has no kernel boundary".to_string())?;
    let shared_helpers = &repacked[..helper_end];
    let mut source =
        String::with_capacity(PREAMBLE.len() + shared_helpers.len() + body.len() * 2 + 8_192);
    source.push_str(PREAMBLE);
    source.push_str(shared_helpers);
    source.push('\n');
    source.push_str(body);
    source.push_str(NODEQUANT_HELPER);
    source.push_str(&sibling);
    Ok(source)
}

#[test]
fn source_extraction_is_fail_first_and_preserves_the_production_body() {
    let source = source_with_control(REPACKED).expect("source extraction");
    assert!(source.contains(&format!("kernel void {PRODUCTION}(")));
    assert!(source.contains(&format!("kernel void {CONTROL}(")));
    assert_eq!(source.matches("accumulate_raw_32(").count(), ACC_CALLS + 1);

    // Sabotage one retained call exactly as an edit/format drift would; the
    // source guard must reject it rather than timing a partly-dequantized arm.
    let start_marker = format!("kernel void {PRODUCTION}(");
    let start = REPACKED.find(&start_marker).expect("production marker");
    let body_start = start + start_marker.len() - 1;
    let end = body_start + 1 + REPACKED[body_start + 1..].find("\nkernel void ").unwrap();
    let body = &REPACKED[start..end];
    let sabotaged_body = body.replacen(
        "accumulate_mcg_32(w0_0.x",
        "accumulate_mcg_broken(w0_0.x",
        1,
    );
    assert_ne!(
        body, sabotaged_body,
        "sabotage must modify the selected kernel"
    );
    let sabotaged = format!(
        "{}{}{}",
        &REPACKED[..start],
        sabotaged_body,
        &REPACKED[end..]
    );
    let error = match source_with_control(&sabotaged) {
        Err(error) => error,
        Ok(_) => panic!("sabotage unexpectedly passed source guard"),
    };
    assert_eq!(
        error,
        format!(
            "expected {ACC_CALLS} production accumulate calls, found {}",
            ACC_CALLS - 1
        )
    );
}

fn build_pipelines(device: &Device) -> (ComputePipelineState, ComputePipelineState) {
    let source = source_with_control(REPACKED).expect("checked source extraction");
    let library = device
        .new_library_with_source(&source, &metal::CompileOptions::new())
        .expect("compile production and no-dequant kernels");
    let pipeline = |name: &str| {
        let function = library
            .get_function(name, None)
            .unwrap_or_else(|_| panic!("compiled library has no {name}"));
        device
            .new_compute_pipeline_state_with_function(&function)
            .unwrap_or_else(|_| panic!("could not build pipeline {name}"))
    };
    (pipeline(PRODUCTION), pipeline(CONTROL))
}

fn checkpoint_model() -> PathBuf {
    if let Some(path) = std::env::var_os("KAPLUMBA_TEST_MODEL") {
        return PathBuf::from(path);
    }
    PathBuf::from(std::env::var_os("HOME").expect("HOME is unset"))
        .join(".kaplumba/models/Gxma-repacked")
}

fn checkpoint_packed(model: &Path) -> Vec<u32> {
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(model.join("model.safetensors.index.json")).expect("checkpoint index"),
    )
    .expect("checkpoint index JSON");
    let shard = index["weight_map"][TENSOR]
        .as_str()
        .unwrap_or_else(|| panic!("checkpoint index has no {TENSOR}"));
    let mut file = File::open(model.join(shard)).expect("open checkpoint shard");
    let mut length_bytes = [0u8; 8];
    file.read_exact(&mut length_bytes)
        .expect("read safetensors header length");
    let header_len = u64::from_le_bytes(length_bytes) as usize;
    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .expect("read safetensors header");
    let header: serde_json::Value =
        serde_json::from_slice(&header_bytes).expect("safetensors header JSON");
    let offsets = header[TENSOR]["data_offsets"]
        .as_array()
        .unwrap_or_else(|| panic!("safetensors header has no offsets for {TENSOR}"));
    let start = 8 + header_len as u64 + offsets[0].as_u64().expect("start offset");
    let end = 8 + header_len as u64 + offsets[1].as_u64().expect("end offset");
    assert_eq!(
        (end - start) as usize,
        WEIGHT_BYTES,
        "checkpoint tensor size"
    );
    assert_eq!(WEIGHT_BYTES % 4, 0);
    file.seek(SeekFrom::Start(start))
        .expect("seek checkpoint payload");
    let mut bytes = vec![0u8; WEIGHT_BYTES];
    file.read_exact(&mut bytes)
        .expect("read checkpoint payload");
    bytes
        .chunks_exact(4)
        .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("u32 chunk")))
        .collect()
}

fn packed_copies(device: &Device, source: &[u32]) -> Vec<metal::Buffer> {
    assert_eq!(source.len(), WEIGHT_WORDS);
    (0..COPIES)
        .map(|_| {
            // Exact same checkpoint bytes at distinct GPU addresses. This
            // enlarges the rotating footprint without inventing packed values.
            device.new_buffer_with_data(
                source.as_ptr().cast(),
                WEIGHT_BYTES as u64,
                MTLResourceOptions::StorageModeShared,
            )
        })
        .collect()
}

fn poison(output: &metal::Buffer) {
    let count = (2 * N) as usize;
    let ptr = output.contents() as *mut f32;
    for i in 0..count {
        unsafe { ptr.add(i).write(-1.0e30) };
    }
}

fn assert_live(output: &metal::Buffer, label: &str) {
    let ptr = output.contents() as *const f32;
    let values = unsafe { std::slice::from_raw_parts(ptr, (2 * N) as usize) };
    let untouched = values.iter().filter(|&&value| value == -1.0e30).count();
    assert_eq!(
        untouched, 0,
        "{label} left {untouched} output slots untouched"
    );
}

fn time_batch(
    queue: &metal::CommandQueue,
    pipeline: &ComputePipelineState,
    weights: &metal::Buffer,
    input: &metal::Buffer,
    output: &metal::Buffer,
    params: &[u8; 8],
    label: &str,
) -> f64 {
    let mut encoder = MetalEncoder::new(queue).expect("MetalEncoder");
    encoder.set_max_dispatches(u32::MAX);
    for _ in 0..PASSES {
        encoder
            .dispatch_groups(
                pipeline,
                &[Some(weights), Some(input), Some(output)],
                params,
                GROUPS,
                THREADS,
            )
            .expect("dispatch production-shaped GEMV");
    }
    encoder
        .commit_stamped_and_wait(label)
        .expect("submit and wait for measured batch");
    let stamps = encoder.take_gpu_stamps();
    let gpu_ms = stamps.iter().map(|stamp| stamp.own_ms).sum::<f64>();
    encoder
        .commit_and_wait()
        .expect("close empty command buffer");
    assert!(gpu_ms > 0.0, "{label}: missing GPU timestamp");
    gpu_ms / PASSES as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("finite sample"));
    sorted[sorted.len() / 2]
}

fn dispatch_once(
    queue: &metal::CommandQueue,
    pipeline: &ComputePipelineState,
    weights: &metal::Buffer,
    input: &metal::Buffer,
    output: &metal::Buffer,
    params: &[u8; 8],
) {
    let mut encoder = MetalEncoder::new(queue).expect("MetalEncoder");
    encoder
        .dispatch_groups(
            pipeline,
            &[Some(weights), Some(input), Some(output)],
            params,
            GROUPS,
            THREADS,
        )
        .expect("dispatch fidelity gate");
    encoder
        .commit_and_wait()
        .expect("fidelity dispatch completion");
}

fn main() {
    assert_eq!(WEIGHT_BYTES, 43_352_064);
    let device = Device::system_default().expect("Metal device");
    let queue = device.new_command_queue();
    let kernels = LinearKernels::shared().expect("shipping Metal library");
    let production = kernels
        .ishizuki_gemv_pipeline_by_name(PRODUCTION)
        .expect("shipping library has down-projection production kernel");
    let (replica, nodequant) = build_pipelines(&device);
    let model = checkpoint_model();
    let packed = checkpoint_packed(&model);
    let weights = packed_copies(&device, &packed);
    println!(
        "checkpoint tensor: {TENSOR} from {} ({WEIGHT_BYTES} bytes)",
        model.display()
    );
    let mut input_data = vec![0x3c00u16; K as usize];
    let input = device.new_buffer_with_data(
        input_data.as_mut_ptr().cast(),
        (input_data.len() * 2) as u64,
        MTLResourceOptions::StorageModeShared,
    );
    let output = device.new_buffer((2 * N * 4) as u64, MTLResourceOptions::StorageModeShared);
    let params = [K.to_le_bytes(), N.to_le_bytes()].concat();
    let params: [u8; 8] = params.try_into().expect("shape bytes");

    // Fail closed unless the source-extracted sibling compiles to the same
    // output as the kernel the shipping library actually dispatches.
    poison(&output);
    dispatch_once(&queue, production, &weights[0], &input, &output, &params);
    assert_live(&output, "shipping-library fidelity arm");
    let expected = unsafe {
        std::slice::from_raw_parts(output.contents() as *const f32, (2 * N) as usize)
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    poison(&output);
    dispatch_once(&queue, &replica, &weights[0], &input, &output, &params);
    assert_live(&output, "source replica fidelity arm");
    let actual = unsafe {
        std::slice::from_raw_parts(output.contents() as *const f32, (2 * N) as usize)
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        expected, actual,
        "source-extracted production replica differs"
    );
    println!("fidelity: shipping library and extracted production kernel match bit-for-bit");

    // Warm both pipelines across the full rotating footprint before samples.
    // One batch on one copy left a 3x clock-up outlier in the first pair.
    for data in &weights {
        poison(&output);
        let _ = time_batch(
            &queue,
            production,
            data,
            &input,
            &output,
            &params,
            "warm-prod",
        );
        assert_live(&output, "production warmup");
        poison(&output);
        let _ = time_batch(
            &queue,
            &nodequant,
            data,
            &input,
            &output,
            &params,
            "warm-control",
        );
        assert_live(&output, "control warmup");
    }

    let (mut prod_samples, mut control_samples, mut ratios) = (
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
        Vec::with_capacity(ROUNDS),
    );
    for round in 0..ROUNDS {
        let data = &weights[round % COPIES];
        let (prod, control) = if round % 2 == 0 {
            poison(&output);
            let prod = time_batch(&queue, production, data, &input, &output, &params, "prod");
            assert_live(&output, "production");
            poison(&output);
            let control = time_batch(
                &queue,
                &nodequant,
                data,
                &input,
                &output,
                &params,
                "nodequant",
            );
            assert_live(&output, "no-dequant control");
            (prod, control)
        } else {
            poison(&output);
            let control = time_batch(
                &queue,
                &nodequant,
                data,
                &input,
                &output,
                &params,
                "nodequant",
            );
            assert_live(&output, "no-dequant control");
            poison(&output);
            let prod = time_batch(&queue, production, data, &input, &output, &params, "prod");
            assert_live(&output, "production");
            (prod, control)
        };
        prod_samples.push(prod);
        control_samples.push(control);
        let pair_ratio = control / prod;
        ratios.push(pair_ratio);
        println!(
            "pair {round}: production={prod:.4} ms ({:.1} GB/s), no-dequant={control:.4} ms ({:.1} GB/s), ratio={pair_ratio:.3}x",
            WEIGHT_BYTES as f64 / (prod * 1e6),
            WEIGHT_BYTES as f64 / (control * 1e6),
        );
    }

    let prod_ms = median(&prod_samples);
    let control_ms = median(&control_samples);
    let ratio = median(&ratios);
    let prod_gbps = WEIGHT_BYTES as f64 / (prod_ms * 1e6);
    let control_gbps = WEIGHT_BYTES as f64 / (control_ms * 1e6);
    assert!(
        control_gbps <= 273.0,
        "no-dequant arm exceeds the 273 GB/s hardware pin: {control_gbps:.1}"
    );
    assert!(
        control_ms < prod_ms,
        "no-dequant arm is not faster (prod {prod_ms:.4} ms, no-dequant {control_ms:.4} ms); do not quote a bound"
    );
    let implied_tps = |gbps: f64| 1000.0 / (12_055.2 / gbps + 4.4);
    println!(
        "SUMMARY pairs={ROUNDS} passes/batch={PASSES} weight_bytes={WEIGHT_BYTES} copies={COPIES}"
    );
    println!(
        "production median={prod_ms:.4} ms [{:.4},{:.4}], {prod_gbps:.1} GB/s, short-context={:.2} tok/s",
        prod_samples.iter().copied().fold(f64::INFINITY, f64::min),
        prod_samples.iter().copied().fold(0.0, f64::max),
        implied_tps(prod_gbps)
    );
    println!(
        "no-dequant median={control_ms:.4} ms [{:.4},{:.4}], {control_gbps:.1} GB/s, short-context={:.2} tok/s, paired-ratio median={ratio:.3}x",
        control_samples
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
        control_samples.iter().copied().fold(0.0, f64::max),
        implied_tps(control_gbps)
    );
}
