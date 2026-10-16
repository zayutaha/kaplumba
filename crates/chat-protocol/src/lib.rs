//! Target-neutral wire and persistence types for Kaplumba's local chat UI.
//!
//! Keep this crate independent of Metal, Tokio, filesystem APIs, and browser
//! bindings so native server code and the Yew WebAssembly client share the same
//! validation and serialization contracts.

use serde::{Deserialize, Serialize};
use std::fmt;

pub const CHAT_SCHEMA_VERSION: u32 = 1;
pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_TOP_K: u32 = 64;
pub const DEFAULT_MIN_P: f32 = 0.0;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.0;
pub const DEFAULT_MAX_NEW_TOKENS: u32 = 4096;
pub const MAX_TEMPERATURE: f32 = 2.0;

/// User-editable generation settings. Seed is decimal text so JavaScript's
/// limited integer precision cannot alter a Rust `u64` during JSON transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingSettings {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub max_new_tokens: u32,
    /// `None` chooses a fresh random seed for each accepted turn.
    #[serde(default)]
    pub seed: Option<String>,
}

impl Default for SamplingSettings {
    fn default() -> Self {
        Self {
            temperature: DEFAULT_TEMPERATURE,
            top_p: DEFAULT_TOP_P,
            top_k: DEFAULT_TOP_K,
            min_p: DEFAULT_MIN_P,
            repetition_penalty: DEFAULT_REPETITION_PENALTY,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            seed: None,
        }
    }
}

impl SamplingSettings {
    /// Validate against model-dependent staging geometry and runtime context.
    pub fn validate(&self, top_k_limit: u32, context_limit: u32) -> Result<(), ValidationError> {
        if !self.temperature.is_finite() || !(0.0..=MAX_TEMPERATURE).contains(&self.temperature) {
            return Err(ValidationError::Temperature);
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(ValidationError::TopP);
        }
        if self.top_k == 0 || self.top_k > top_k_limit {
            return Err(ValidationError::TopK { limit: top_k_limit });
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(ValidationError::MinP);
        }
        if !self.repetition_penalty.is_finite() || !(1.0..=2.0).contains(&self.repetition_penalty) {
            return Err(ValidationError::RepetitionPenalty);
        }
        if self.max_new_tokens == 0 || self.max_new_tokens > context_limit {
            return Err(ValidationError::MaxNewTokens {
                limit: context_limit,
            });
        }
        self.seed_u64()?;
        Ok(())
    }

    pub fn seed_u64(&self) -> Result<Option<u64>, ValidationError> {
        self.seed
            .as_deref()
            .map(|seed| {
                if seed.is_empty() || !seed.bytes().all(|byte| byte.is_ascii_digit()) {
                    return Err(ValidationError::Seed);
                }
                seed.parse::<u64>().map_err(|_| ValidationError::Seed)
            })
            .transpose()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    Temperature,
    TopP,
    TopK { limit: u32 },
    MinP,
    RepetitionPenalty,
    MaxNewTokens { limit: u32 },
    Seed,
    EmptyMessage,
    MessageTooLong { limit: usize },
    EmptyTitle,
    TitleTooLong { limit: usize },
    InvalidRevision,
    InvalidRequestId,
    InvalidRunAction,
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Temperature => write!(f, "temperature must be finite and in [0, 2]"),
            Self::TopP => write!(f, "top-p must be finite and in (0, 1]"),
            Self::TopK { limit } => write!(f, "top-k must be in [1, {limit}]"),
            Self::MinP => write!(f, "min-p must be finite and in [0, 1]"),
            Self::RepetitionPenalty => {
                write!(f, "repetition penalty must be finite and in [1, 2]")
            }
            Self::MaxNewTokens { limit } => {
                write!(f, "max-new-tokens must be in [1, {limit}]")
            }
            Self::Seed => write!(f, "seed must be a decimal unsigned 64-bit integer"),
            Self::EmptyMessage => write!(f, "message must not be empty"),
            Self::MessageTooLong { limit } => write!(f, "message exceeds {limit} bytes"),
            Self::EmptyTitle => write!(f, "title must not be empty"),
            Self::TitleTooLong { limit } => write!(f, "title exceeds {limit} characters"),
            Self::InvalidRevision => write!(f, "revision must be greater than zero"),
            Self::InvalidRequestId => {
                write!(f, "request and chat IDs must be between 1 and 128 bytes")
            }
            Self::InvalidRunAction => {
                write!(f, "run action has a missing or incompatible target/text")
            }
        }
    }
}

impl std::error::Error for ValidationError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnStatus {
    Pending,
    Running,
    Completed,
    Stopped,
    Interrupted,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MessageRecord {
    pub id: String,
    pub role: Role,
    pub content: String,
    /// Exact token IDs are required to replay model output without re-encoding
    /// visible text and changing the model context.
    #[serde(default)]
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnRecord {
    pub request_id: String,
    /// Canonical serialized request, used to reject request-ID reuse with a
    /// different payload while allowing retries to resolve to this turn.
    #[serde(default)]
    pub request_payload: String,
    pub run_id: String,
    pub user_message_id: String,
    pub assistant_message_id: String,
    pub settings: SamplingSettings,
    pub resolved_seed: String,
    pub status: TurnStatus,
    pub end_reason: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    pub last_stream_sequence: u64,
    pub ttft_ms: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatSummary {
    pub id: String,
    pub revision: u64,
    pub title: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatRecord {
    pub schema_version: u32,
    pub id: String,
    pub revision: u64,
    pub title: String,
    pub title_is_user_set: bool,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub model_fingerprint: String,
    pub tokenizer_fingerprint: String,
    pub system_prompt: String,
    pub system_prompt_locked: bool,
    pub settings: SamplingSettings,
    pub messages: Vec<MessageRecord>,
    pub turns: Vec<TurnRecord>,
}

impl ChatRecord {
    pub fn validate(&self, top_k_limit: u32, context_limit: u32) -> Result<(), ValidationError> {
        if self.schema_version != CHAT_SCHEMA_VERSION || self.revision == 0 {
            return Err(ValidationError::InvalidRevision);
        }
        validate_title(&self.title)?;
        self.settings.validate(top_k_limit, context_limit)
    }
}

pub fn validate_title(title: &str) -> Result<(), ValidationError> {
    let chars = title.chars().count();
    if chars == 0 || title.trim().is_empty() {
        return Err(ValidationError::EmptyTitle);
    }
    if chars > 120 {
        return Err(ValidationError::TitleTooLong { limit: 120 });
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelStatus {
    pub model_name: String,
    pub model_fingerprint: String,
    pub state: ModelState,
    pub context_limit: u32,
    pub top_k_limit: u32,
    pub active_run_id: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelState {
    Loading,
    Ready,
    Busy,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiError {
    pub code: String,
    pub message: String,
    pub request_id: Option<String>,
    #[serde(default)]
    pub details: Option<serde_json::Value>,
}

/// One WebSocket generation request. `request_id` is stable across retries;
/// `expected_revision` prevents silently applying a request to edited history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunRequest {
    pub request_id: String,
    pub chat_id: String,
    pub expected_revision: u64,
    pub action: RunAction,
    #[serde(default)]
    pub target_message_id: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunAction {
    Send,
    EditAndResend,
    Regenerate,
}

impl RunRequest {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.request_id.is_empty() || self.request_id.len() > 128 {
            return Err(ValidationError::InvalidRequestId);
        }
        if self.chat_id.is_empty() || self.chat_id.len() > 128 {
            return Err(ValidationError::InvalidRequestId);
        }
        if self.expected_revision == 0 {
            return Err(ValidationError::InvalidRevision);
        }
        match self.action {
            RunAction::Send => {
                if self.target_message_id.is_some() {
                    return Err(ValidationError::InvalidRunAction);
                }
                validate_run_text(self.text.as_deref())?;
            }
            RunAction::EditAndResend => {
                validate_target(self.target_message_id.as_deref())?;
                validate_run_text(self.text.as_deref())?;
            }
            RunAction::Regenerate => {
                validate_target(self.target_message_id.as_deref())?;
                if self.text.is_some() {
                    return Err(ValidationError::InvalidRunAction);
                }
            }
        }
        Ok(())
    }
}

fn validate_target(target: Option<&str>) -> Result<(), ValidationError> {
    match target {
        Some(target) if !target.is_empty() && target.len() <= 128 => Ok(()),
        _ => Err(ValidationError::InvalidRunAction),
    }
}

fn validate_run_text(text: Option<&str>) -> Result<(), ValidationError> {
    let Some(text) = text else {
        return Err(ValidationError::EmptyMessage);
    };
    if text.trim().is_empty() {
        return Err(ValidationError::EmptyMessage);
    }
    if text.len() > 64 * 1024 {
        return Err(ValidationError::MessageTooLong { limit: 64 * 1024 });
    }
    Ok(())
}

/// Commands after WebSocket upgrade. The connection accepts exactly one Start
/// request; subsequent frames are cancellation or heartbeat messages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StreamCommand {
    Start { request: RunRequest },
    Cancel { run_id: String },
    Heartbeat { nonce: u64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerEvent {
    Delta {
        sequence: u64,
        text: String,
    },
    Stats {
        ttft_ms: Option<f64>,
        decode_tokens_per_second: Option<f64>,
    },
    FinalTokens {
        user_token_ids: Vec<u32>,
        assistant_token_ids: Vec<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum StreamEvent {
    Heartbeat {
        nonce: u64,
    },
    Accepted {
        request_id: String,
        run_id: String,
        revision: u64,
    },
    Delta {
        run_id: String,
        sequence_start: u64,
        sequence_end: u64,
        text: String,
    },
    Stats {
        run_id: String,
        ttft_ms: Option<f64>,
        decode_tokens_per_second: Option<f64>,
    },
    /// Server-internal event. The WebSocket handler persists it and never
    /// forwards it to the browser.
    TokenCheckpoint {
        run_id: String,
        user_token_ids: Vec<u32>,
        assistant_token_ids: Vec<u32>,
    },
    Terminal {
        run_id: String,
        revision: u64,
        status: TurnStatus,
        end_reason: Option<String>,
        error: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunSummary {
    pub revision: u64,
    pub status: TurnStatus,
    pub end_reason: Option<String>,
    pub error: Option<String>,
    pub ttft_ms: Option<f64>,
    pub decode_tokens_per_second: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> SamplingSettings {
        SamplingSettings::default()
    }

    #[test]
    fn defaults_match_existing_cli_and_new_neutral_controls() {
        let settings = valid();
        assert_eq!(settings.temperature, 1.0);
        assert_eq!(settings.top_p, 0.95);
        assert_eq!(settings.top_k, 64);
        assert_eq!(settings.min_p, 0.0);
        assert_eq!(settings.repetition_penalty, 1.0);
        assert_eq!(settings.max_new_tokens, 4096);
        assert_eq!(settings.seed, None);
    }

    #[test]
    fn validates_every_numeric_boundary_and_rejects_non_finite_values() {
        let cases: Vec<(fn(&mut SamplingSettings), bool)> = vec![
            (|s| s.temperature = 0.0, true),
            (|s| s.temperature = 2.0, true),
            (|s| s.temperature = -f32::EPSILON, false),
            (|s| s.temperature = 2.0001, false),
            (|s| s.temperature = f32::NAN, false),
            (|s| s.temperature = f32::INFINITY, false),
            (|s| s.top_p = f32::MIN_POSITIVE, true),
            (|s| s.top_p = 1.0, true),
            (|s| s.top_p = 0.0, false),
            (|s| s.top_p = f32::NAN, false),
            (|s| s.min_p = 0.0, true),
            (|s| s.min_p = 1.0, true),
            (|s| s.min_p = f32::INFINITY, false),
            (|s| s.repetition_penalty = 1.0, true),
            (|s| s.repetition_penalty = 2.0, true),
            (|s| s.repetition_penalty = 0.99, false),
            (|s| s.repetition_penalty = f32::NAN, false),
            (|s| s.top_k = 1, true),
            (|s| s.top_k = 1024, true),
            (|s| s.top_k = 0, false),
            (|s| s.top_k = 1025, false),
            (|s| s.max_new_tokens = 1, true),
            (|s| s.max_new_tokens = 32768, true),
            (|s| s.max_new_tokens = 0, false),
            (|s| s.max_new_tokens = 32769, false),
        ];
        for (mutate, accepted) in cases {
            let mut settings = valid();
            mutate(&mut settings);
            assert_eq!(
                settings.validate(1024, 32768).is_ok(),
                accepted,
                "{settings:?}"
            );
        }
    }

    #[test]
    fn top_k_uses_runtime_model_limit() {
        let mut settings = valid();
        settings.top_k = 65;
        assert_eq!(
            settings.validate(64, 32768),
            Err(ValidationError::TopK { limit: 64 })
        );
        settings.top_k = 64;
        assert!(settings.validate(64, 32768).is_ok());
    }

    #[test]
    fn seed_round_trips_full_u64_without_json_number_conversion() {
        for seed in ["0", "9007199254740993", "18446744073709551615"] {
            let mut settings = valid();
            settings.seed = Some(seed.into());
            let json = serde_json::to_string(&settings).unwrap();
            let decoded: SamplingSettings = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded.seed.as_deref(), Some(seed));
            assert_eq!(decoded.seed_u64().unwrap().unwrap().to_string(), seed);
        }
        for seed in ["", "-1", "+1", "1.0", "18446744073709551616"] {
            let mut settings = valid();
            settings.seed = Some(seed.into());
            assert_eq!(settings.seed_u64(), Err(ValidationError::Seed), "{seed:?}");
        }
        let json = r#"{"temperature":1,"top_p":0.95,"top_k":64,"min_p":0,"repetition_penalty":1,"max_new_tokens":4096,"seed":18446744073709551615}"#;
        assert!(serde_json::from_str::<SamplingSettings>(json).is_err());
    }

    #[test]
    fn required_and_unknown_fields_are_rejected() {
        let full = serde_json::to_value(valid()).unwrap();
        let mut missing = full.clone();
        missing.as_object_mut().unwrap().remove("top_k");
        assert!(serde_json::from_value::<SamplingSettings>(missing).is_err());
        let mut unknown = full;
        unknown["model_download_url"] = serde_json::json!("https://example.invalid");
        assert!(serde_json::from_value::<SamplingSettings>(unknown).is_err());
    }

    #[test]
    fn title_limits_count_unicode_scalars_and_reject_blank() {
        assert!(validate_title(" a ").is_ok());
        assert_eq!(validate_title(" \n "), Err(ValidationError::EmptyTitle));
        assert!(validate_title(&"界".repeat(120)).is_ok());
        assert_eq!(
            validate_title(&"界".repeat(121)),
            Err(ValidationError::TitleTooLong { limit: 120 })
        );
    }

    #[test]
    fn run_request_validates_action_payload_and_round_trips_unicode() {
        let mut request = RunRequest {
            request_id: "request-1".into(),
            chat_id: "chat-1".into(),
            expected_revision: 3,
            action: RunAction::Send,
            target_message_id: None,
            text: Some("hello\n世界".into()),
        };
        assert_eq!(request.validate(), Ok(()));
        let json = serde_json::to_string(&request).unwrap();
        assert_eq!(serde_json::from_str::<RunRequest>(&json).unwrap(), request);

        request.text = Some(" \n".into());
        assert_eq!(request.validate(), Err(ValidationError::EmptyMessage));
        request.text = Some("x".repeat(64 * 1024 + 1));
        assert_eq!(
            request.validate(),
            Err(ValidationError::MessageTooLong { limit: 64 * 1024 })
        );
    }

    #[test]
    fn edit_and_regenerate_require_targets_and_exclusive_fields() {
        let mut request = RunRequest {
            request_id: "r".into(),
            chat_id: "c".into(),
            expected_revision: 1,
            action: RunAction::EditAndResend,
            target_message_id: Some("message".into()),
            text: Some("edited".into()),
        };
        assert_eq!(request.validate(), Ok(()));
        request.target_message_id = None;
        assert_eq!(request.validate(), Err(ValidationError::InvalidRunAction));
        request.target_message_id = Some("message".into());
        request.action = RunAction::Regenerate;
        request.text = None;
        assert_eq!(request.validate(), Ok(()));
        request.text = Some("unexpected".into());
        assert_eq!(request.validate(), Err(ValidationError::InvalidRunAction));
        request.action = RunAction::Send;
        request.target_message_id = Some("unexpected".into());
        assert_eq!(request.validate(), Err(ValidationError::InvalidRunAction));
    }
}
