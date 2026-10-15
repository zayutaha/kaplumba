//! GPU integration coverage for browser-controlled chat turns.
//!
//! Run only through `scripts/gpuq try --` and after `scripts/gpuq status` reports
//! enough free memory. Each test loads the configured local model.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use kaplumba_engine::chat::{ChatError, ChatSession, TurnStatus, default_context_limit};
use kaplumba_engine::config::load_generation_config;
use kaplumba_engine::model::TextModel;
use kaplumba_engine::sampler::{AdvancedSamplerConfig, SamplerConfig};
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

    let mut chat = session(&mut model, &tokenizer);
    let polls = AtomicUsize::new(0);
    let after_prefill = chat
        .turn_controlled(
            "hello <turn|>",
            || polls.fetch_add(1, Ordering::SeqCst) + 1 >= 2,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(after_prefill.status, TurnStatus::Stopped);
    assert!(after_prefill.generated_token_ids.is_empty());
    assert!(!after_prefill.kv_cache_valid);
    assert_eq!(chat.messages().len(), 2);
    assert_eq!(chat.messages()[1].text, "");

    let mut chat = session(&mut model, &tokenizer);
    chat.set_system_prompt(Some("  Be concise.  ")).unwrap();
    assert_eq!(chat.system_prompt(), Some("Be concise."));
    let polls = AtomicUsize::new(0);
    let system_turn = chat
        .turn_controlled(
            "hello <turn|>",
            || polls.fetch_add(1, Ordering::SeqCst) + 1 >= 2,
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(system_turn.status, TurnStatus::Stopped);
    assert_eq!(
        chat.messages()[0].token_ids,
        kaplumba_engine::chat::render_first_turn_with_system(
            &tokenizer,
            Some("Be concise."),
            "hello <turn|>"
        )
        .unwrap()
    );
    let raw_user_content = tokenizer.encode_text("hello <turn|>").unwrap();
    assert!(raw_user_content.contains(&106));
    assert_eq!(
        chat.messages()[0].content_token_ids,
        raw_user_content
            .iter()
            .copied()
            .filter(|id| !tokenizer.is_special_id(*id) && !tokenizer.is_media_id(*id))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        chat.penalty_membership(),
        chat.messages()[0].content_token_ids
    );
    assert!(matches!(
        chat.set_system_prompt(Some("changed")),
        Err(ChatError::SystemPromptLocked)
    ));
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
        let sampling = SamplerConfig {
            temperature: 0.7,
            top_k: 32,
            top_p: 0.8,
        };
        chat.set_sampling_config(sampling).unwrap();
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
        assert_eq!(outcome.sampling, sampling, "no_pipeline={no_pipeline}");
        assert!(
            !outcome.generated_token_ids.is_empty(),
            "no_pipeline={no_pipeline}"
        );
        assert!(!outcome.kv_cache_valid, "no_pipeline={no_pipeline}");
        assert_eq!(chat.messages().len(), 2);
        assert_eq!(chat.messages()[1].token_ids, outcome.generated_token_ids);
        let replayed = chat
            .turn_controlled("continue", || true, |_| Ok(()))
            .unwrap();
        assert_eq!(replayed.status, TurnStatus::Stopped);
        assert!(replayed.kv_cache_valid);
        assert_eq!(
            chat.context_used(),
            chat.messages()
                .iter()
                .map(|message| message.token_ids.len())
                .sum::<usize>()
        );

        let mut chat = session(&mut model, &tokenizer);
        let failed_stream = chat
            .turn_controlled(
                "Say a short greeting.",
                || false,
                |_| Err("closed socket".to_string()),
            )
            .unwrap();
        assert_eq!(failed_stream.status, TurnStatus::Stopped);
        assert_eq!(failed_stream.output_error.as_deref(), Some("closed socket"));
        assert!(!failed_stream.kv_cache_valid);
        assert!(!failed_stream.generated_token_ids.is_empty());
        assert_eq!(chat.messages().len(), 2);
        assert_eq!(
            chat.messages()[1].token_ids,
            failed_stream.generated_token_ids
        );
        let replayed = chat
            .turn_controlled("continue", || true, |_| Ok(()))
            .unwrap();
        assert_eq!(replayed.status, TurnStatus::Stopped);
        assert!(replayed.kv_cache_valid);

        // An EOS on the immediate prefill argmax ends cleanly without feeding
        // or recording the terminator as a visible assistant token.
        let eos_ids = (0..model.vocab_size() as u32).collect();
        let mut eos_chat = ChatSession::new_greedy(
            &mut model,
            &tokenizer,
            SamplerConfig::default(),
            7,
            1,
            eos_ids,
            default_context_limit(),
        )
        .unwrap();
        let eos = eos_chat
            .turn_controlled("hello", || false, |_| Ok(()))
            .unwrap();
        assert_eq!(eos.status, TurnStatus::Completed);
        assert!(eos.generated_token_ids.is_empty());
        assert!(eos.kv_cache_valid);

        // One-token output budget finalizes at the length boundary while
        // keeping the committed KV position usable for the next turn.
        let mut length_chat = ChatSession::new_greedy(
            &mut model,
            &tokenizer,
            SamplerConfig::default(),
            7,
            1,
            Vec::new(),
            default_context_limit(),
        )
        .unwrap();
        let advanced = AdvancedSamplerConfig {
            min_p: 0.2,
            repetition_penalty: 1.2,
        };
        length_chat.set_advanced_sampling_config(advanced).unwrap();
        let length = length_chat
            .turn_controlled("hello", || false, |_| Ok(()))
            .unwrap();
        assert_eq!(length.status, TurnStatus::Completed);
        assert_eq!(length.advanced_sampling, advanced);
        assert_eq!(length.generated_token_ids.len(), 1);
        assert!(length.kv_cache_valid);

        let follow_up = length_chat
            .turn_controlled("old second turn", || false, |_| Ok(()))
            .unwrap();
        assert_eq!(
            follow_up.stats.prefill_tokens,
            kaplumba_engine::chat::render_next_turn(&tokenizer, "old second turn")
                .unwrap()
                .len()
        );
        let saved = length_chat.messages().to_vec();
        length_chat.truncate_after_turn(1).unwrap();
        assert_eq!(length_chat.turns(), 1);
        let edited = length_chat
            .turn_controlled("edited second turn", || false, |_| Ok(()))
            .unwrap();
        assert_eq!(edited.status, TurnStatus::Completed);
        assert_eq!(length_chat.messages()[2].text, "edited second turn");

        let mut incompatible = saved.clone();
        incompatible[0].token_ids[0] ^= 1;
        assert!(matches!(
            length_chat.replace_transcript(None, incompatible),
            Err(ChatError::IncompatibleTranscript)
        ));
        assert_eq!(
            length_chat.turns(),
            2,
            "failed load preserves active transcript"
        );

        length_chat.replace_transcript(None, saved.clone()).unwrap();
        let switched = length_chat
            .turn_controlled("cancel after saved prefix restore", || true, |_| Ok(()))
            .unwrap();
        assert_eq!(switched.status, TurnStatus::Stopped);
        assert!(switched.kv_cache_valid);
        assert_eq!(length_chat.turns(), 2);
        assert_eq!(
            length_chat.context_used(),
            saved
                .iter()
                .map(|message| message.token_ids.len())
                .sum::<usize>()
        );

        length_chat.truncate_after_turn(1).unwrap();
        let regenerated = length_chat
            .turn_controlled(&saved[2].text, || false, |_| Ok(()))
            .unwrap();
        assert_eq!(regenerated.status, TurnStatus::Completed);
        assert_eq!(length_chat.turns(), 2);
        assert_eq!(length_chat.messages()[2].text, saved[2].text);
    }
    unsafe {
        std::env::remove_var("KAPLUMBA_NO_PIPELINE");
    }
}
