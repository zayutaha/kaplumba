//! Qwen text-only prompt rendering and checkpoint tokenizer boundary.

use std::fs;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;
use tokenizers::Tokenizer;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum QwenTokenizerError {
    #[error("prompt is empty")]
    EmptyPrompt,
    #[error("prompt contains unsupported media tokens")]
    MediaToken,
}

#[derive(Debug, Error)]
pub enum QwenTokenizerRuntimeError {
    #[error("failed to read tokenizer file {path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("failed to parse tokenizer config: {0}")]
    Config(#[from] serde_json::Error),
    #[error("failed to load tokenizer: {0}")]
    Load(String),
    #[error("tokenizer operation failed: {0}")]
    Operation(String),
    #[error(transparent)]
    Prompt(#[from] QwenTokenizerError),
    #[error("prompt or output contains unsupported media tokens")]
    MediaToken,
    #[error("generated token id is outside the tokenizer vocabulary")]
    InvalidToken,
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

#[derive(Deserialize, Default)]
struct TokenizerConfig {
    image_token_id: Option<u32>,
    audio_token_id: Option<u32>,
    video_token_id: Option<u32>,
}

pub struct QwenTokenizer {
    inner: Tokenizer,
    media_ids: Vec<u32>,
    special_ids: Vec<u32>,
}

impl QwenTokenizer {
    pub fn from_model_dir(model_dir: &Path) -> Result<Self, QwenTokenizerRuntimeError> {
        let tokenizer_path = model_dir.join("tokenizer.json");
        let inner = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            QwenTokenizerRuntimeError::Load(format!("{}: {error}", tokenizer_path.display()))
        })?;

        let config_path = model_dir.join("tokenizer_config.json");
        let config = if config_path.exists() {
            let bytes = fs::read(&config_path).map_err(|source| QwenTokenizerRuntimeError::Io {
                path: config_path.display().to_string(),
                source,
            })?;
            serde_json::from_slice::<TokenizerConfig>(&bytes)?
        } else {
            TokenizerConfig::default()
        };
        let mut media_ids = Vec::new();
        let configured_media_ids = [
            config.image_token_id,
            config.audio_token_id,
            config.video_token_id,
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
        media_ids.extend(configured_media_ids);
        for marker in MEDIA_MARKERS {
            if let Some(id) = inner.token_to_id(marker)
                && !media_ids.contains(&id)
            {
                media_ids.push(id);
            }
        }
        let mut special_ids: Vec<_> = inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect();
        special_ids.sort_unstable();
        media_ids.sort_unstable();
        media_ids.dedup();
        Ok(Self {
            inner,
            media_ids,
            special_ids,
        })
    }

    #[cfg(test)]
    fn from_inner(inner: Tokenizer, mut media_ids: Vec<u32>) -> Self {
        for marker in MEDIA_MARKERS {
            if let Some(id) = inner.token_to_id(marker)
                && !media_ids.contains(&id)
            {
                media_ids.push(id);
            }
        }
        let mut special_ids: Vec<_> = inner
            .get_added_tokens_decoder()
            .into_iter()
            .filter_map(|(id, token)| token.special.then_some(id))
            .collect();
        special_ids.sort_unstable();
        media_ids.sort_unstable();
        media_ids.dedup();
        Self {
            inner,
            media_ids,
            special_ids,
        }
    }

    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.inner.token_to_id(piece)
    }

    pub fn encode_user_prompt(&self, prompt: &str) -> Result<Vec<u32>, QwenTokenizerRuntimeError> {
        let rendered = render_instruct_prompt(prompt)?;
        let ids = self
            .inner
            .encode(rendered, false)
            .map_err(|error| QwenTokenizerRuntimeError::Operation(error.to_string()))?
            .get_ids()
            .to_vec();
        if ids.iter().any(|id| self.media_ids.contains(id)) {
            return Err(QwenTokenizerRuntimeError::MediaToken);
        }
        Ok(ids)
    }

    pub fn is_media_id(&self, id: u32) -> bool {
        self.media_ids.contains(&id)
    }

    pub fn is_special_id(&self, id: u32) -> bool {
        self.special_ids.binary_search(&id).is_ok()
    }

    pub fn sampling_excluded_ids(&self) -> Vec<u32> {
        let mut ids = self.special_ids.clone();
        ids.extend(self.media_ids.iter().copied());
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn decode_all(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, QwenTokenizerRuntimeError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|error| QwenTokenizerRuntimeError::Operation(error.to_string()))
    }
}

pub type QwenDecodeStream<'tok> = tokenizers::tokenizer::DecodeStream<
    'tok,
    tokenizers::models::ModelWrapper,
    tokenizers::normalizers::NormalizerWrapper,
    tokenizers::pre_tokenizers::PreTokenizerWrapper,
    tokenizers::processors::PostProcessorWrapper,
    tokenizers::decoders::DecoderWrapper,
>;

pub struct QwenDetokenizer<'a> {
    tokenizer: &'a QwenTokenizer,
    stream: QwenDecodeStream<'a>,
    ids: Vec<u32>,
    emitted: String,
}

impl<'a> QwenDetokenizer<'a> {
    pub fn new(tokenizer: &'a QwenTokenizer) -> Self {
        Self {
            tokenizer,
            stream: tokenizer.inner.decode_stream(true),
            ids: Vec::new(),
            emitted: String::new(),
        }
    }

    pub fn push(&mut self, id: u32) -> Result<Option<String>, QwenTokenizerRuntimeError> {
        if self.tokenizer.is_media_id(id) {
            return Err(QwenTokenizerRuntimeError::MediaToken);
        }
        if self.tokenizer.inner.id_to_token(id).is_none() {
            return Err(QwenTokenizerRuntimeError::InvalidToken);
        }
        self.ids.push(id);
        let chunk = self
            .stream
            .step(id)
            .map_err(|error| QwenTokenizerRuntimeError::Operation(error.to_string()))?;
        if let Some(ref text) = chunk {
            self.emitted.push_str(text);
        }
        Ok(chunk)
    }

    pub fn finish(&mut self) -> Result<Option<String>, QwenTokenizerRuntimeError> {
        let decoded = self.tokenizer.decode_all(&self.ids, true)?;
        if decoded == self.emitted {
            return Ok(None);
        }
        let common = self
            .emitted
            .chars()
            .zip(decoded.chars())
            .take_while(|(left, right)| left == right)
            .count();
        let suffix = decoded.chars().skip(common).collect::<String>();
        self.emitted = decoded;
        if suffix.is_empty() {
            Ok(None)
        } else {
            Ok(Some(suffix))
        }
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::models::bpe::BPE;
    use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
    use tokenizers::{AddedToken, Tokenizer};

    use super::{QwenDetokenizer, QwenTokenizer, QwenTokenizerRuntimeError};

    fn synthetic_inner() -> Tokenizer {
        let model = BPE::builder()
            .vocab_and_merges(
                [
                    ("[UNK]".to_owned(), 0),
                    ("नमस्ते".to_owned(), 1),
                    ("question".to_owned(), 2),
                ],
                Vec::<(String, String)>::new(),
            )
            .unk_token("[UNK]".to_owned())
            .build()
            .unwrap();
        let mut inner = Tokenizer::new(model);
        inner.with_pre_tokenizer(Some(WhitespaceSplit));
        inner.add_special_tokens(
            &[
                "<|im_start|>",
                "<|im_end|>",
                "<think>",
                "</think>",
                "<|image_pad|>",
            ]
            .into_iter()
            .map(|token| AddedToken::from(token, true))
            .collect::<Vec<_>>(),
        );
        inner
    }

    fn tokenizer() -> QwenTokenizer {
        let inner = synthetic_inner();
        let image_id = inner.token_to_id("<|image_pad|>").unwrap();
        QwenTokenizer::from_inner(inner, vec![image_id])
    }

    #[test]
    fn loads_tokenizer_file_and_media_ids_from_config() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("kaplumba-qwen-tokenizer-{unique}"));
        fs::create_dir_all(&dir).unwrap();
        let inner = synthetic_inner();
        let image_id = inner.token_to_id("question").unwrap();
        inner.save(dir.join("tokenizer.json"), false).unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            format!(r#"{{"image_token_id":{image_id}}}"#),
        )
        .unwrap();

        let loaded = QwenTokenizer::from_model_dir(&dir).unwrap();
        assert!(loaded.is_media_id(image_id));
        assert!(loaded.encode_user_prompt("question").is_ok());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn synthetic_tokenizer_encodes_template_and_exposes_special_ids() {
        let tokenizer = tokenizer();
        let ids = tokenizer.encode_user_prompt("question").unwrap();
        assert_eq!(ids[0], tokenizer.token_id("<|im_start|>").unwrap());
        assert!(ids.contains(&tokenizer.token_id("<|im_end|>").unwrap()));
        assert!(ids.contains(&tokenizer.token_id("<think>").unwrap()));
        assert!(tokenizer.is_special_id(tokenizer.token_id("<think>").unwrap()));
        assert!(
            tokenizer
                .sampling_excluded_ids()
                .contains(&tokenizer.token_id("<|image_pad|>").unwrap())
        );
    }

    #[test]
    fn media_ids_are_rejected_during_prompt_encoding_and_output() {
        let tokenizer = tokenizer();
        let image_id = tokenizer.token_id("<|image_pad|>").unwrap();
        assert!(matches!(
            tokenizer.encode_user_prompt("question <|image_pad|>"),
            Err(QwenTokenizerRuntimeError::Prompt(_))
        ));
        assert!(matches!(
            QwenDetokenizer::new(&tokenizer).push(image_id),
            Err(QwenTokenizerRuntimeError::MediaToken)
        ));
    }

    #[test]
    fn detokenizer_streams_unicode_and_rejects_unknown_ids() {
        let tokenizer = tokenizer();
        let hello_id = tokenizer.token_id("नमस्ते").unwrap();
        let mut stream = QwenDetokenizer::new(&tokenizer);
        assert_eq!(stream.push(hello_id).unwrap().as_deref(), Some("नमस्ते"));
        assert_eq!(stream.finish().unwrap(), None);
        assert!(matches!(
            QwenDetokenizer::new(&tokenizer).push(u32::MAX),
            Err(QwenTokenizerRuntimeError::InvalidToken)
        ));
    }
}
