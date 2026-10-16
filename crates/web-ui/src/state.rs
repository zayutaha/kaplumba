use kaplumba_chat_protocol::{ChatRecord, ModelState, ModelStatus};

pub fn can_send(model: Option<&ModelStatus>, busy: bool, text: &str) -> bool {
    !busy && model.is_some_and(|model| model.state == ModelState::Ready) && !text.trim().is_empty()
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

#[cfg(test)]
mod tests {
    use super::{can_send, next_sequence, should_submit_enter};
    use kaplumba_chat_protocol::{ModelState, ModelStatus};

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
        assert_eq!(next_sequence(2, 2, 1), None);
    }
}
