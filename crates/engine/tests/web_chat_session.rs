//! GPU integration coverage for browser-controlled chat turns.
//!
//! Run only through `scripts/gpuq try --` and after `scripts/gpuq status` reports
//! enough free memory. Each test loads the configured local model.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use kaplumba_engine::chat::{ChatError, ChatSession, TurnStatus, default_context_limit};
use kaplumba_engine::config::load_generation_config;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::sampler::SamplerConfig;
use kaplumba_engine::tokenizer::GemmaTokenizer;

fn model_path() -> PathBuf {
    std::env::var_os("KAPLUMBA_TEST_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/Users/zayaantaha/.kaplumba/models/Gxma/Gxma"))
}

fn session<'a>(model: &'a mut TextModel, tokenizer: &'a GemmaTokenizer) -> ChatSession<'a> {
    let config = load_generation_config(&model_path().join("generation_config.json")).unwrap();
    ChatSession::new_greedy(
        model,
        tokenizer,
        SamplerConfig::default(),
        7,
        64,
        config.eos_token_ids,
        default_context_limit(),
    )
    .unwrap()
}

#[test]
#[ignore = "loads the configured local model; run via scripts/gpuq try -- after checking memory"]
fn cancellation_before_prefill_does_not_add_a_turn_or_invalidate_cache() {
    let path = model_path();
    let mut model = TextModel::load_from_dir(&path).unwrap();
    let tokenizer = GemmaTokenizer::from_model_dir(&path).unwrap();
    let mut chat = session(&mut model, &tokenizer);
    let outcome = chat.turn_controlled("hello", || true, |_| Ok(())).unwrap();
    assert_eq!(outcome.status, TurnStatus::Stopped);
    assert!(outcome.generated_token_ids.is_empty());
    assert!(outcome.kv_cache_valid);
    assert_eq!(chat.turns(), 0);
    assert!(chat.messages().is_empty());
    assert_eq!(chat.context_used(), 0);
}

#[test]
#[ignore = "loads the configured local model; run via scripts/gpuq try -- after checking memory"]
fn cancellation_drains_and_invalidates_both_decode_paths() {
    let path = model_path();
    let mut model = TextModel::load_from_dir(&path).unwrap();
    let tokenizer = GemmaTokenizer::from_model_dir(&path).unwrap();

    for no_pipeline in [false, true] {
        // This process-local switch is safe here because the ignored GPU test is
        // run with one test thread and restored before the next branch.
        unsafe {
            if no_pipeline {
                std::env::set_var("KAPLUMBA_NO_PIPELINE", "1");
            } else {
                std::env::remove_var("KAPLUMBA_NO_PIPELINE");
            }
        }
        let mut chat = session(&mut model, &tokenizer);
        let polls = AtomicUsize::new(0);
        let outcome = chat
            .turn_controlled(
                "Count from 1 to 100.",
                || polls.fetch_add(1, Ordering::SeqCst) + 1 >= 4,
                |_| Ok(()),
            )
            .unwrap();
        assert_eq!(
            outcome.status,
            TurnStatus::Stopped,
            "no_pipeline={no_pipeline}"
        );
        assert!(
            !outcome.generated_token_ids.is_empty(),
            "no_pipeline={no_pipeline}"
        );
        assert!(!outcome.kv_cache_valid, "no_pipeline={no_pipeline}");
        assert_eq!(chat.messages().len(), 2);
        assert_eq!(chat.messages()[1].token_ids, outcome.generated_token_ids);
        assert!(matches!(
            chat.turn_controlled("continue", || false, |_| Ok(())),
            Err(ChatError::KvCacheInvalid)
        ));
        assert_eq!(chat.context_used(), 0);
    }
    unsafe {
        std::env::remove_var("KAPLUMBA_NO_PIPELINE");
    }
}
