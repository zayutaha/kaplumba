//! Full-checkpoint exactness probe for the opt-in K4 fused QKV decode route.
//!
//! Run twice in separate processes, with `KAPLUMBA_K4_FUSED_QKV_EXPERIMENT`
//! unset/set, and compare the emitted JSON. The model is intentionally loaded
//! once per process and this test is ignored by default.

use half::f16;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::tokenizer::GemmaTokenizer;
use serde_json::{Value, json};
use std::path::PathBuf;

fn argmax(logits: &[u16]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            f16::from_bits(**left)
                .to_f32()
                .total_cmp(&f16::from_bits(**right).to_f32())
        })
        .map(|(index, _)| index)
        .expect("non-empty logits")
}

fn differing_values(left: &Value, right: &Value) -> usize {
    let left = left.as_array().expect("left logit row is an array");
    let right = right.as_array().expect("right logit row is an array");
    assert_eq!(left.len(), right.len(), "logit row length changed");
    left.iter().zip(right).filter(|(a, b)| a != b).count()
}

#[test]
fn full_model_qkv_prefill_and_decode_logits_match_exactly() {
    let baseline_path = std::env::var_os("KAPLUMBA_QKV_BASELINE_EVIDENCE")
        .expect("KAPLUMBA_QKV_BASELINE_EVIDENCE is required");
    let candidate_path = std::env::var_os("KAPLUMBA_QKV_CANDIDATE_EVIDENCE")
        .expect("KAPLUMBA_QKV_CANDIDATE_EVIDENCE is required");
    let baseline: Value =
        serde_json::from_slice(&std::fs::read(&baseline_path).expect("read baseline evidence"))
            .expect("parse baseline evidence");
    let candidate: Value =
        serde_json::from_slice(&std::fs::read(&candidate_path).expect("read candidate evidence"))
            .expect("parse candidate evidence");

    assert_eq!(baseline["prompt_ids"], candidate["prompt_ids"]);
    assert_eq!(baseline["generated_ids"], candidate["generated_ids"]);
    assert_eq!(baseline["fused_qkv_enabled"], false);
    assert_eq!(candidate["fused_qkv_enabled"], true);
    assert_eq!(
        differing_values(
            &baseline["prefill_logits_u16"],
            &candidate["prefill_logits_u16"]
        ),
        0,
        "prefill logits differ"
    );
    let baseline_rows = baseline["decode_logits_u16"]
        .as_array()
        .expect("baseline decode rows");
    let candidate_rows = candidate["decode_logits_u16"]
        .as_array()
        .expect("candidate decode rows");
    assert_eq!(baseline_rows.len(), candidate_rows.len());
    for (step, (baseline, candidate)) in baseline_rows.iter().zip(candidate_rows).enumerate() {
        assert_eq!(
            differing_values(baseline, candidate),
            0,
            "decode logits differ at step {step}"
        );
    }
}

#[test]
#[ignore = "loads the full checkpoint; run serially through scripts/gpuq"]
fn emit_full_model_qkv_decode_logits() {
    let model_path = PathBuf::from(
        std::env::var_os("KAPLUMBA_TEST_MODEL").expect("KAPLUMBA_TEST_MODEL is required"),
    );
    let output_path = PathBuf::from(
        std::env::var_os("KAPLUMBA_QKV_EVIDENCE_OUT")
            .expect("KAPLUMBA_QKV_EVIDENCE_OUT is required"),
    );
    let tokenizer = GemmaTokenizer::from_model_dir(&model_path).expect("load tokenizer");
    let prompt = "Hey";
    let prompt_ids = tokenizer.encode_prompt(prompt).expect("encode prompt");
    let mut model = TextModel::load_from_dir(&model_path).expect("load model");
    let mut positions = (0..prompt_ids.len() as u32).collect::<Vec<_>>();
    let mut logits = Vec::new();
    model
        .forward_buffer_into_vec(&prompt_ids, &positions, &mut logits)
        .expect("prefill");
    let prefill_logits = logits.clone();
    let mut generated = Vec::new();
    let mut decode_logits = Vec::new();

    for step in 0..12usize {
        let token = argmax(&logits) as u32;
        generated.push(token);
        if tokenizer.is_special_id(token) {
            break;
        }
        positions.clear();
        positions.push(u32::try_from(prompt_ids.len() + step).expect("position fits u32"));
        model
            .forward_buffer_into_vec(&[token], &positions, &mut logits)
            .unwrap_or_else(|error| panic!("decode step {step}: {error}"));
        decode_logits.push(logits.clone());
    }

    let evidence = json!({
        "model": model_path.display().to_string(),
        "prompt": prompt,
        "prompt_ids": prompt_ids,
        "fused_qkv_enabled": std::env::var_os("KAPLUMBA_K4_FUSED_QKV_EXPERIMENT").is_some(),
        "transform_reuse_enabled": std::env::var_os("KAPLUMBA_K4_TRANSFORM_REUSE").is_some(),
        "generated_ids": generated,
        "prefill_logits_u16": prefill_logits,
        "decode_logits_u16": decode_logits,
    });
    std::fs::write(
        &output_path,
        serde_json::to_vec(&evidence).expect("serialize evidence"),
    )
    .unwrap_or_else(|error| panic!("write {}: {error}", output_path.display()));
}
