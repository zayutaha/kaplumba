//! Full-checkpoint qualification for the existing K4 64x64 Direct-A prefill tile.
//! Run each forced variant in a separate process through scripts/gpuq.

use kaplumba_engine::model::TextModel;
use kaplumba_engine::tokenizer::GemmaTokenizer;
use kaplumba_kernels::linear::{
    GEMM_MMA_VARIANT_K4_32X64_4SG, GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, force_gemm_mma_variant,
    last_gemm_mma_variant,
};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Instant;

fn differing_values(left: &Value, right: &Value) -> usize {
    let left = left.as_array().expect("left logit vector is an array");
    let right = right.as_array().expect("right logit vector is an array");
    assert_eq!(left.len(), right.len(), "logit vector length changed");
    left.iter().zip(right).filter(|(a, b)| a != b).count()
}

#[test]
fn full_model_long_prefill_logits_match_exactly() {
    let baseline_path = std::env::var_os("KAPLUMBA_DIRECT_A_BASELINE_EVIDENCE")
        .expect("KAPLUMBA_DIRECT_A_BASELINE_EVIDENCE is required");
    let candidate_path = std::env::var_os("KAPLUMBA_DIRECT_A_CANDIDATE_EVIDENCE")
        .expect("KAPLUMBA_DIRECT_A_CANDIDATE_EVIDENCE is required");
    let baseline: Value =
        serde_json::from_slice(&std::fs::read(&baseline_path).expect("read baseline evidence"))
            .expect("parse baseline evidence");
    let candidate: Value =
        serde_json::from_slice(&std::fs::read(&candidate_path).expect("read candidate evidence"))
            .expect("parse candidate evidence");

    assert_eq!(baseline["query_tokens"], candidate["query_tokens"]);
    assert_eq!(baseline["input_token_ids"], candidate["input_token_ids"]);
    assert_eq!(baseline["baseline_route"], true);
    assert_eq!(candidate["candidate_route"], true);
    assert_eq!(
        baseline["dispatched_variant"],
        GEMM_MMA_VARIANT_K4_32X64_4SG
    );
    assert_eq!(
        candidate["dispatched_variant"],
        GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A
    );
    assert_eq!(
        differing_values(&baseline["logits_u16"], &candidate["logits_u16"]),
        0,
        "long-prefill logits differ"
    );
}

#[test]
#[ignore = "loads the full checkpoint; run serially through scripts/gpuq"]
fn emit_full_model_long_prefill() {
    let model_path = PathBuf::from(
        std::env::var_os("KAPLUMBA_TEST_MODEL").expect("KAPLUMBA_TEST_MODEL is required"),
    );
    let output_path = PathBuf::from(
        std::env::var_os("KAPLUMBA_DIRECT_A_EVIDENCE_OUT")
            .expect("KAPLUMBA_DIRECT_A_EVIDENCE_OUT is required"),
    );
    let query_tokens = std::env::var("KAPLUMBA_DIRECT_A_QUERY_TOKENS")
        .expect("KAPLUMBA_DIRECT_A_QUERY_TOKENS is required")
        .parse::<usize>()
        .expect("query token count is a usize");
    let route =
        std::env::var("KAPLUMBA_DIRECT_A_ROUTE").expect("KAPLUMBA_DIRECT_A_ROUTE is required");
    let (variant, baseline_route, candidate_route) = match route.as_str() {
        "baseline" => (GEMM_MMA_VARIANT_K4_32X64_4SG, true, false),
        "direct-a" => (GEMM_MMA_VARIANT_K4_64X64_8SG_DIRECT_A, false, true),
        _ => panic!("unknown route {route}"),
    };
    force_gemm_mma_variant(variant);

    let tokenizer = GemmaTokenizer::from_model_dir(&model_path).expect("load tokenizer");
    let mut text = String::new();
    let mut input_token_ids = Vec::new();
    while input_token_ids.len() < query_tokens {
        text.push_str("The sky appears blue because molecules scatter shorter wavelengths. ");
        input_token_ids = tokenizer.encode_prompt(&text).expect("encode prompt");
    }
    input_token_ids.truncate(query_tokens);

    let mut model = TextModel::load_from_dir(&model_path).expect("load model");
    let positions = (0..query_tokens as u32).collect::<Vec<_>>();
    let mut logits = Vec::new();
    let start = Instant::now();
    model
        .forward_buffer_into_vec(&input_token_ids, &positions, &mut logits)
        .expect("prefill");
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let dispatched_variant = last_gemm_mma_variant();
    assert_eq!(
        dispatched_variant, variant,
        "forced GEMM variant not selected"
    );

    let evidence = json!({
        "model": model_path.display().to_string(),
        "query_tokens": query_tokens,
        "input_token_ids": input_token_ids,
        "baseline_route": baseline_route,
        "candidate_route": candidate_route,
        "dispatched_variant": dispatched_variant,
        "elapsed_ms": elapsed_ms,
        "logits_u16": logits,
    });
    std::fs::write(
        &output_path,
        serde_json::to_vec(&evidence).expect("serialize evidence"),
    )
    .unwrap_or_else(|error| panic!("write {}: {error}", output_path.display()));
}
