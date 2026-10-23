//! Text-only Qwen prompt rendering, independent of checkpoint token IDs.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum QwenTokenizerError {
    #[error("prompt is empty")]
    EmptyPrompt,
    #[error("prompt contains unsupported media tokens")]
    MediaToken,
}

const MEDIA_MARKERS: &[&str] = &[
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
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
    "<|video_pad|>",
    "<|image|>",
    "<|video|>",
];

/// Render one text-only user turn using the checkpoint's Instruct template
/// with `enable_thinking=false`. The tokenizer and special-token IDs are
/// deliberately handled by the later checkpoint-backed tokenizer layer.
pub fn render_instruct_prompt(prompt: &str) -> Result<String, QwenTokenizerError> {
    let prompt = prompt.trim();
    if prompt.is_empty() {
        return Err(QwenTokenizerError::EmptyPrompt);
    }
    if MEDIA_MARKERS.iter().any(|marker| prompt.contains(marker)) {
        return Err(QwenTokenizerError::MediaToken);
    }

    Ok(format!(
        "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ))
}
