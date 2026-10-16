use kaplumba_chat_protocol::{
    ChatRecord, ModelState, ModelStatus, SamplingSettings, ValidationError,
};

pub fn can_send(model: Option<&ModelStatus>, busy: bool, text: &str) -> bool {
    can_start_run(model, busy, text, false)
}

pub fn can_start_run(
    model: Option<&ModelStatus>,
    busy: bool,
    text: &str,
    regenerate: bool,
) -> bool {
    !busy
        && model.is_some_and(|model| model.state == ModelState::Ready)
        && (regenerate || (!text.trim().is_empty() && !message_too_long(text)))
}

pub fn chat_matches_model(chat_fingerprint: Option<&str>, model: Option<&ModelStatus>) -> bool {
    chat_fingerprint.is_none_or(|fingerprint| {
        model.is_some_and(|status| fingerprint == status.model_fingerprint)
    })
}

pub fn message_too_long(text: &str) -> bool {
    text.len() > 64 * 1024
}

pub fn should_submit_enter(key: &str, shift: bool, composing: bool, key_code: u32) -> bool {
    key == "Enter" && !shift && !composing && key_code != 229
}

pub fn replace_chat(chats: &mut Vec<ChatRecord>, chat: ChatRecord) {
    if let Some(existing) = chats.iter_mut().find(|item| item.id == chat.id) {
        *existing = chat;
    } else {
        chats.push(chat);
    }
    chats.sort_by(|left, right| right.updated_at_ms.cmp(&left.updated_at_ms));
}

pub fn next_sequence(expected: u64, start: u64, end: u64) -> Option<u64> {
    (start == expected && end >= start).then(|| end.saturating_add(1))
}

pub fn validate_sampling(
    settings: &SamplingSettings,
    top_k_limit: u32,
    context_limit: u32,
) -> Result<(), ValidationError> {
    settings.validate(top_k_limit, context_limit)
}

#[cfg(test)]
mod tests {
    use super::{
        can_send, can_start_run, chat_matches_model, message_too_long, next_sequence,
        should_submit_enter, validate_sampling,
    };
    use kaplumba_chat_protocol::{ModelState, ModelStatus, SamplingSettings};

    fn model(state: ModelState) -> ModelStatus {
        ModelStatus {
            model_name: "test".into(),
            model_fingerprint: "fp".into(),
            state,
            context_limit: 32768,
            top_k_limit: 64,
            active_run_id: None,
        }
    }

    #[test]
    fn composer_submits_only_ready_nonempty_unlocked_messages() {
        assert!(!can_send(None, false, "hello"));
        assert!(!can_send(Some(&model(ModelState::Loading)), false, "hello"));
        assert!(!can_send(Some(&model(ModelState::Failed)), false, "hello"));
        assert!(!can_send(Some(&model(ModelState::Ready)), true, "hello"));
        assert!(!can_send(Some(&model(ModelState::Ready)), false, " \n "));
        assert!(can_send(
            Some(&model(ModelState::Ready)),
            false,
            "  hi 🐢\n "
        ));
        assert!(!can_send(
            Some(&model(ModelState::Ready)),
            false,
            &"x".repeat(64 * 1024 + 1)
        ));
    }

    #[test]
    fn message_limit_counts_utf8_bytes_and_accepts_exact_boundary() {
        assert!(!message_too_long(&"x".repeat(64 * 1024)));
        assert!(message_too_long(&"x".repeat(64 * 1024 + 1)));
        let unicode = "🦀".repeat((64 * 1024) / 4);
        assert!(!message_too_long(&unicode));
        assert!(message_too_long(&format!("{unicode}x")));
    }

    #[test]
    fn regenerate_can_start_without_a_draft_but_still_requires_ready_idle_model() {
        assert!(can_start_run(
            Some(&model(ModelState::Ready)),
            false,
            "",
            true
        ));
        assert!(!can_start_run(
            Some(&model(ModelState::Loading)),
            false,
            "",
            true
        ));
        assert!(!can_start_run(
            Some(&model(ModelState::Ready)),
            true,
            "",
            true
        ));
        assert!(!can_start_run(
            Some(&model(ModelState::Ready)),
            false,
            "",
            false
        ));
    }

    #[test]
    fn saved_chats_only_continue_on_their_original_model_fingerprint() {
        let ready = model(ModelState::Ready);
        assert!(chat_matches_model(None, None));
        assert!(chat_matches_model(Some("fp"), Some(&ready)));
        assert!(!chat_matches_model(Some("old-fp"), Some(&ready)));
        assert!(!chat_matches_model(Some("fp"), None));
    }

    #[test]
    fn enter_respects_shift_and_ime_composition() {
        assert!(should_submit_enter("Enter", false, false, 13));
        assert!(!should_submit_enter("Enter", true, false, 13));
        assert!(!should_submit_enter("Enter", false, true, 13));
        assert!(!should_submit_enter("Enter", false, false, 229));
        assert!(!should_submit_enter("a", false, false, 0));
    }

    #[test]
    fn delta_sequence_rejects_gaps_and_reversed_ranges() {
        assert_eq!(next_sequence(0, 0, 0), Some(1));
        assert_eq!(next_sequence(1, 1, 4), Some(5));
        assert_eq!(next_sequence(2, 3, 4), None);
        assert_eq!(next_sequence(2, 1, 1), None);
        assert_eq!(next_sequence(2, 2, 1), None);
    }

    #[test]
    fn sampling_controls_enforce_every_shared_numeric_and_seed_bound() {
        let valid = SamplingSettings::default();
        assert!(validate_sampling(&valid, 64, 32768).is_ok());
        let mut invalid = Vec::new();
        let mut value = valid.clone();
        value.temperature = f32::NAN;
        invalid.push(value);
        let mut value = valid.clone();
        value.temperature = 2.01;
        invalid.push(value);
        let mut value = valid.clone();
        value.top_p = 0.0;
        invalid.push(value);
        let mut value = valid.clone();
        value.top_p = 1.01;
        invalid.push(value);
        let mut value = valid.clone();
        value.top_k = 0;
        invalid.push(value);
        let mut value = valid.clone();
        value.top_k = 65;
        invalid.push(value);
        let mut value = valid.clone();
        value.min_p = -0.01;
        invalid.push(value);
        let mut value = valid.clone();
        value.min_p = 1.01;
        invalid.push(value);
        let mut value = valid.clone();
        value.repetition_penalty = 0.99;
        invalid.push(value);
        let mut value = valid.clone();
        value.repetition_penalty = 2.01;
        invalid.push(value);
        let mut value = valid.clone();
        value.max_new_tokens = 0;
        invalid.push(value);
        let mut value = valid.clone();
        value.max_new_tokens = 32769;
        invalid.push(value);
        let mut value = valid.clone();
        value.seed = Some("1e3".into());
        invalid.push(value);
        let mut value = valid;
        value.seed = Some("18446744073709551616".into());
        invalid.push(value);
        for settings in invalid {
            assert!(
                validate_sampling(&settings, 64, 32768).is_err(),
                "{settings:?}"
            );
        }
    }
}
