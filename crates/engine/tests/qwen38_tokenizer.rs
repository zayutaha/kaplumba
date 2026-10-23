use kaplumba_engine::qwen38::tokenizer::{QwenTokenizerError, render_instruct_prompt};

#[test]
fn renders_the_non_thinking_user_turn_and_generation_prefix() {
    assert_eq!(
        render_instruct_prompt("Explain why the sky is blue.").unwrap(),
        "<|im_start|>user\nExplain why the sky is blue.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn preserves_internal_unicode_and_newlines_while_matching_template_trim() {
    assert_eq!(
        render_instruct_prompt("  नमस्ते 🌍\nsecond line  ").unwrap(),
        "<|im_start|>user\nनमस्ते 🌍\nsecond line<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

#[test]
fn rejects_empty_or_whitespace_only_messages() {
    assert_eq!(
        render_instruct_prompt(""),
        Err(QwenTokenizerError::EmptyPrompt)
    );
    assert_eq!(
        render_instruct_prompt(" \n\t "),
        Err(QwenTokenizerError::EmptyPrompt)
    );
}

#[test]
fn rejects_text_only_cli_media_markers() {
    for marker in [
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio|>",
        "<|audio_text|>",
        "<|text_audio|>",
        "<|audio_pad|>",
        "<|audio_bos|>",
        "<|audio_eos|>",
        "<|audio_perception|>",
        "<|soft_audio|>",
        "<|soft_audio_text|>",
        "<|audio_future3|>",
        "<|image|>",
        "<|video|>",
    ] {
        assert_eq!(
            render_instruct_prompt(&format!("describe {marker}")),
            Err(QwenTokenizerError::MediaToken),
            "accepted {marker}"
        );
    }
}
