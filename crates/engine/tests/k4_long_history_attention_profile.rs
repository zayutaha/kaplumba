//! Attribute one ordinary K4 decode after a near-20k prefill.
//!
//! Run alone through `scripts/gpuq`; kernel mode is intentionally attribution
//! only because its per-boundary waits perturb wall time.

use kaplumba_engine::decode_profile::{self, Mode};
use kaplumba_engine::model::TextModel;
use kaplumba_engine::tokenizer::GemmaTokenizer;
use std::path::PathBuf;

#[test]
#[ignore = "loads the full checkpoint; run serially through scripts/gpuq"]
fn profile_attention_after_19872_token_prefill() {
    assert_eq!(decode_profile::active_mode(), Mode::Kernel);

    let model_path = PathBuf::from(
        std::env::var_os("KAPLUMBA_TEST_MODEL").expect("KAPLUMBA_TEST_MODEL is required"),
    );
    let query_tokens = 19_872usize;
    let tokenizer = GemmaTokenizer::from_model_dir(&model_path).expect("load tokenizer");
    let mut text = String::new();
    let mut token_ids = Vec::new();
    while token_ids.len() < query_tokens {
        text.push_str("The sky appears blue because molecules scatter shorter wavelengths. ");
        token_ids = tokenizer.encode_prompt(&text).expect("encode prompt");
    }
    token_ids.truncate(query_tokens);
    assert_eq!(token_ids.len(), query_tokens);

    // The user explicitly asked that runs proceed even when the OS memory
    // estimate rejects them. This bypasses only the pre-load gate; weight
    // residency and hot-weight locking retain their normal behavior.
    let mut model = TextModel::load_from_dir_with_force_load(&model_path, true)
        .expect("force-load model for the requested profiling run");
    let positions = (0..query_tokens as u32).collect::<Vec<_>>();
    let mut logits = Vec::new();
    model
        .forward_buffer_into_vec(&token_ids, &positions, &mut logits)
        .expect("prefill 19,872 tokens");
    assert!(!logits.is_empty(), "prefill returned no logits");

    // One ordinary token forward at the actual long-history position is enough
    // to measure attention's share. Reuse the final prompt token; response
    // quality is not under test in this attribution-only probe.
    let next_token = token_ids[query_tokens - 1];
    logits.clear();
    decode_profile::reset_for_tests();
    model
        .forward_buffer_into_vec(&[next_token], &[query_tokens as u32], &mut logits)
        .expect("one-token decode at position 19,872");
    assert!(!logits.is_empty(), "decode returned no logits");
    let report = decode_profile::report_for_tests();
    assert!(
        report.contains("dp_steps_recorded=1"),
        "expected a single attributed decode step, got:\n{report}"
    );
    assert!(
        report.contains("dpk=full_attention"),
        "missing full-attention row"
    );
    assert!(
        report.contains("dpk=sliding_attention"),
        "missing sliding-attention row"
    );

    eprintln!(
        "T16 query_tokens={} decode_position={} decode_token_id={}",
        token_ids.len(),
        query_tokens,
        next_token
    );
    decode_profile::report();
}
