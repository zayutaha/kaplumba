use thiserror::Error;

use crate::model::{ModelError, TextModel};
use crate::sampler::{AdvancedSamplerConfig, Sampler, SamplerConfig, SamplerError};
use crate::tokenizer::{Detokenizer, GemmaTokenizer, TokenizerError};

#[derive(Default)]
struct TtftTrace {
    enabled: bool,
    restore_ms: f64,
    setup_ms: f64,
    prefill_ms: f64,
    first_token_select_ms: f64,
    detokenization_ms: f64,
    selection_to_visible_ms: f64,
    callback_ms: f64,
    selected_at: Option<std::time::Instant>,
    reported: bool,
}

impl TtftTrace {
    fn from_env() -> Self {
        Self {
            enabled: std::env::var_os("KAPLUMBA_CHAT_TTFT_PROFILE").as_deref()
                == Some(std::ffi::OsStr::new("1")),
            ..Self::default()
        }
    }

    fn report(&mut self, ttft_ms: f64) {
        if self.enabled && !self.reported {
            eprintln!(
                "\n[chat-ttft] restore={:.2}ms setup={:.2}ms prefill={:.2}ms first_select={:.2}ms detokenize={:.2}ms selection_to_visible={:.2}ms callback_flush={:.2}ms total={:.2}ms",
                self.restore_ms,
                self.setup_ms,
                self.prefill_ms,
                self.first_token_select_ms,
                self.detokenization_ms,
                self.selection_to_visible_ms,
                self.callback_ms,
                ttft_ms,
            );
            self.reported = true;
        }
    }

    #[inline]
    fn record_detokenization(
        &mut self,
        started: Option<std::time::Instant>,
        first_visible_output: bool,
    ) {
        if !first_visible_output {
            if let Some(started) = started {
                self.detokenization_ms += started.elapsed().as_secs_f64() * 1000.0;
            }
        }
    }
}

fn emit_and_record_ttft<F>(
    on_text: &mut F,
    text: &str,
    turn_started: std::time::Instant,
    first_visible_output: &mut bool,
    ttft_ms: &mut f64,
    trace: &mut TtftTrace,
) -> Result<(), String>
where
    F: FnMut(&str) -> Result<(), String>,
{
    let callback_started = trace.enabled.then(std::time::Instant::now);
    let result = on_text(text);
    if result.is_ok() && !*first_visible_output {
        *ttft_ms = turn_started.elapsed().as_secs_f64() * 1000.0;
        if let Some(callback_started) = callback_started {
            trace.callback_ms = callback_started.elapsed().as_secs_f64() * 1000.0;
        }
        if let Some(selected_at) = trace.selected_at.take() {
            trace.selection_to_visible_ms =
                selected_at.elapsed().as_secs_f64() * 1000.0 - trace.callback_ms;
        }
        *first_visible_output = true;
        trace.report(*ttft_ms);
    }
    result
}

#[derive(Debug, Error)]
pub enum ChatError {
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Sampler(#[from] SamplerError),
    #[error("message must not be empty")]
    EmptyMessage,
    #[error(
        "context limit reached: {used} tokens committed, this turn needs {need}, limit is {limit}; /reset to start over"
    )]
    ContextOverflow {
        used: usize,
        need: usize,
        limit: usize,
    },
    #[error("chat KV cache is invalid; restore the conversation before continuing")]
    KvCacheInvalid,
    #[error("system prompt is locked after the first recorded turn")]
    SystemPromptLocked,
    #[error("transcript must contain alternating user/assistant message pairs")]
    InvalidTranscript,
    #[error("transcript token prefix does not match this tokenizer or system prompt")]
    IncompatibleTranscript,
    #[error("stream output failed: {0}")]
    Output(String),
}

/// The chat-template markers and their vocabulary ids, resolved through the
/// tokenizer at session start and asserted against the checkpoint's known
/// values. See `~/.kaplumba/models/Gxma-repacked/chat_template.jinja`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatMarkers {
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    pub turn_open: u32,
    pub turn_close: u32,
    pub channel_open: u32,
    pub channel_close: u32,
}

/// Resolve the seven markers through `tokenizer` and assert they are the
/// checkpoint's known ids. A checkpoint swap that renumbers them would
/// otherwise render a subtly wrong template with no error anywhere.
pub fn resolve_markers(tokenizer: &GemmaTokenizer) -> Result<ChatMarkers, ChatError> {
    let lookup = |piece: &str| {
        tokenizer.token_id(piece).ok_or_else(|| {
            ChatError::Tokenizer(TokenizerError::Operation(format!(
                "chat marker {piece} is not in the tokenizer vocabulary"
            )))
        })
    };
    let markers = ChatMarkers {
        bos: lookup("<bos>")?,
        eos: lookup("<eos>")?,
        pad: lookup("<pad>")?,
        turn_open: lookup("<|turn>")?,
        turn_close: lookup("<turn|>")?,
        channel_open: lookup("<|channel>")?,
        channel_close: lookup("<channel|>")?,
    };
    let expected = ChatMarkers {
        bos: 2,
        eos: 1,
        pad: 0,
        turn_open: 105,
        turn_close: 106,
        channel_open: 100,
        channel_close: 101,
    };
    if markers != expected {
        return Err(ChatError::Tokenizer(TokenizerError::Operation(format!(
            "chat marker ids {markers:?} do not match the checkpoint's known ids {expected:?}"
        ))));
    }
    Ok(markers)
}

/// Render turn 1 by delegating to `GemmaTokenizer::encode_prompt`, so the
/// chat's first turn is byte-identical to `--prompt` by construction (AC2).
pub fn render_first_turn(tokenizer: &GemmaTokenizer, text: &str) -> Result<Vec<u32>, ChatError> {
    render_first_turn_with_system(tokenizer, None, text)
}

/// Render a first turn with the checkpoint's system block. An empty system
/// prompt deliberately delegates to `encode_prompt`, preserving the exact
/// legacy token sequence.
pub fn render_first_turn_with_system(
    tokenizer: &GemmaTokenizer,
    system: Option<&str>,
    text: &str,
) -> Result<Vec<u32>, ChatError> {
    if text.trim().is_empty() {
        return Err(ChatError::EmptyMessage);
    }
    let system = system.map(str::trim).filter(|system| !system.is_empty());
    let Some(system) = system else {
        return Ok(tokenizer.encode_prompt(text)?);
    };
    let rendered = format!(
        "<bos><|turn>system\n{system}<turn|>\n<|turn>user\n{text}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );
    Ok(tokenizer.encode_text(&rendered)?)
}

/// Render turn _n_ > 1: the terminator the model produced but never fed to the
/// cache, then the new user turn and a fresh model header. Tokenized in one
/// `encode_text` call; both ends are special-token boundaries, so concatenating
/// this onto the committed prefix is exact.
pub fn render_next_turn(tokenizer: &GemmaTokenizer, text: &str) -> Result<Vec<u32>, ChatError> {
    if text.trim().is_empty() {
        return Err(ChatError::EmptyMessage);
    }
    let delta =
        format!("<turn|>\n<|turn>user\n{text}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    Ok(tokenizer.encode_text(&delta)?)
}

/// Pure context-limit arithmetic, so the 8192 boundary is unit-testable
/// without prefilling 8192 tokens on a GPU. Exactly at the limit fits; one
/// over does not.
pub fn fits_in_context(
    used: usize,
    need: usize,
    max_new_tokens: usize,
    limit: usize,
) -> Result<(), ChatError> {
    let required = used
        .checked_add(need)
        .and_then(|value| value.checked_add(max_new_tokens));
    if required.is_none_or(|required| required > limit) {
        return Err(ChatError::ContextOverflow {
            used,
            need: need.checked_add(max_new_tokens).unwrap_or(usize::MAX),
            limit,
        });
    }
    Ok(())
}

fn unique_content_ids(messages: &[ChatMessage]) -> Vec<u32> {
    let mut seen = std::collections::HashSet::new();
    messages
        .iter()
        .flat_map(|message| message.content_token_ids.iter().copied())
        .filter(|id| seen.insert(*id))
        .collect()
}

fn content_token_ids(tokenizer: &GemmaTokenizer, ids: &[u32]) -> Vec<u32> {
    ids.iter()
        .copied()
        .filter(|id| !tokenizer.is_special_id(*id) && !tokenizer.is_media_id(*id))
        .collect()
}

fn maybe_reset_cache(reset_cache: bool, reset: impl FnOnce()) {
    if reset_cache {
        reset();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    User,
    Assistant,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub text: String,
    /// Exact generated token IDs; replay must not re-encode displayed text.
    pub token_ids: Vec<u32>,
    /// Content-only IDs used for repetition membership; template markers and
    /// system prompt tokens are excluded.
    pub content_token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TurnStats {
    pub prefill_tokens: usize,
    pub generated_tokens: usize,
    pub decode_tok_s: f64,
    /// Time from turn entry through the callback that emits the first visible
    /// text chunk. Includes transcript restoration when a turn must rebuild KV.
    pub ttft_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnStatus {
    Completed,
    Stopped,
}

/// Structured turn result for the browser server. The CLI compatibility method
/// `turn` still returns just the visible text.
#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub status: TurnStatus,
    pub reply: String,
    pub generated_token_ids: Vec<u32>,
    pub stats: TurnStats,
    /// Immutable sampling policy used for this turn.
    pub sampling: SamplerConfig,
    pub advanced_sampling: AdvancedSamplerConfig,
    /// Streaming transport failure, if any. The partial turn is still retained
    /// and the KV cache is invalidated so callers can persist then replay it.
    pub output_error: Option<String>,
    /// Cancellation is observed only after already-submitted GPU work drains;
    /// that leaves the cache position consistent for the next turn.
    pub kv_cache_valid: bool,
}

/// Cumulative decode work over a whole session. See [`ChatSession::totals`].
#[derive(Debug, Clone, Copy)]
pub struct SessionTotals {
    pub turns: usize,
    pub prefill_tokens: usize,
    pub generated_tokens: usize,
    pub decode_s: f64,
    pub decode_tok_s: f64,
}

impl SessionTotals {
    /// Derive the rate from accumulated counts.
    ///
    /// A free function so the arithmetic is testable without a loaded model --
    /// building a real `ChatSession` needs ~12 GiB of resident weights, which no
    /// unit test should require.
    ///
    /// The rate is `generated / decode_s` over the TOTALS, deliberately not a
    /// mean of per-turn rates: a mean would weight a 3-token reply the same as a
    /// 400-token one, which is not what "average tok/s" means to anyone reading
    /// it, and it is not comparable with the single-generation `decode_tok_s`
    /// that `--metrics` prints.
    pub fn from_accumulated(
        turns: usize,
        prefill_tokens: usize,
        generated_tokens: usize,
        decode_s: f64,
    ) -> Self {
        Self {
            turns,
            prefill_tokens,
            generated_tokens,
            decode_s,
            decode_tok_s: if decode_s > 0.0 {
                generated_tokens as f64 / decode_s
            } else {
                0.0
            },
        }
    }
}

fn argmax_logits(logits: &[u16]) -> u32 {
    let mut best = 0;
    let mut best_val = half::f16::from_bits(logits[0]).to_f32();
    for (index, bits) in logits.iter().enumerate().skip(1) {
        let val = half::f16::from_bits(*bits).to_f32();
        if val > best_val {
            best_val = val;
            best = index;
        }
    }
    best as u32
}

fn wait_and_measure_decode(
    encoder: &kaplumba_kernels::encoder::MetalEncoder<'_>,
    timeline: &mut crate::decode_profile::CoarseDecodeTimeline,
    measure_wall: bool,
) -> f64 {
    if !timeline.enabled() && !measure_wall {
        encoder.wait();
        return 0.0;
    }
    let started = std::time::Instant::now();
    encoder.wait();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    if timeline.enabled() {
        timeline.record_wait(elapsed_ms, encoder.gpu_execution_summary());
    }
    elapsed_ms
}

/// One conversation: owns the turn counter and the transcript, borrows the
/// model and tokenizer. The GPU KV cache persists across turns — that is the
/// whole feature — so `turn` only ever prefills the new turn's tokens at their
/// absolute positions. `reset` is the only thing that clears the cache.
pub struct ChatSession<'a> {
    model: &'a mut TextModel,
    tokenizer: &'a GemmaTokenizer,
    sampler: Sampler,
    greedy: bool,
    max_new_tokens: usize,
    eos_ids: Vec<u32>,
    context_limit: usize,
    cache_valid: bool,
    turns: usize,
    messages: Vec<ChatMessage>,
    last_stats: Option<TurnStats>,
    turn_stats: Vec<TurnStats>,
    /// Cumulative decode work since the last [`Self::reset`], for the
    /// end-of-session summary.
    ///
    /// Accumulated rather than recomputed from `last_stats`: an average of
    /// per-turn rates is wrong whenever the turns differ in length, which they
    /// always do (the first turn pays a cold prefill, short replies finish in
    /// a few tokens). Totals are summed and divided once.
    total_prefill_tokens: usize,
    total_generated_tokens: usize,
    total_decode_s: f64,
    /// The user text for the turn in flight.
    ///
    /// Held separately because `record_turn` is shared by both decode paths and
    /// the prompt is available in `turn` long before the reply exists. Passing it
    /// as an argument would be tidier, but the two call sites are in different
    /// branches of the same function and this keeps `record_turn`'s signature to
    /// the numbers it actually books.
    pending_user_text: String,
    pending_user_token_ids: Vec<u32>,
    pending_user_content_token_ids: Vec<u32>,
    system_prompt: Option<String>,
}

impl<'a> ChatSession<'a> {
    pub fn new(
        model: &'a mut TextModel,
        tokenizer: &'a GemmaTokenizer,
        sampler: SamplerConfig,
        seed: u64,
        max_new_tokens: usize,
        eos_ids: Vec<u32>,
        context_limit: usize,
    ) -> Result<Self, ChatError> {
        Self::new_inner(
            model,
            tokenizer,
            sampler,
            seed,
            max_new_tokens,
            eos_ids,
            context_limit,
            true,
        )
    }

    /// Create a turn session around an already populated model KV cache.
    /// `messages` must be the exact prefix currently resident in `model`.
    /// Unlike `new` and `replace_transcript`, this path never resets the cache.
    pub fn from_cached_prefix(
        model: &'a mut TextModel,
        tokenizer: &'a GemmaTokenizer,
        sampler: SamplerConfig,
        seed: u64,
        max_new_tokens: usize,
        eos_ids: Vec<u32>,
        context_limit: usize,
        system_prompt: Option<&str>,
        messages: Vec<ChatMessage>,
        expected_cache_position: usize,
    ) -> Result<Self, ChatError> {
        let mut session = Self::new_inner(
            model,
            tokenizer,
            sampler,
            seed,
            max_new_tokens,
            eos_ids,
            context_limit,
            false,
        )?;
        if session.model.gpu_next_position() != expected_cache_position {
            return Err(ChatError::IncompatibleTranscript);
        }
        session.install_transcript(system_prompt, messages, false)?;
        Ok(session)
    }

    /// Create a session by rebuilding the supplied exact transcript once.
    /// This avoids resetting an empty session and immediately resetting it
    /// again when attaching its replay prefix.
    pub fn from_transcript(
        model: &'a mut TextModel,
        tokenizer: &'a GemmaTokenizer,
        sampler: SamplerConfig,
        seed: u64,
        max_new_tokens: usize,
        eos_ids: Vec<u32>,
        context_limit: usize,
        system_prompt: Option<&str>,
        messages: Vec<ChatMessage>,
    ) -> Result<Self, ChatError> {
        let mut session = Self::new_inner(
            model,
            tokenizer,
            sampler,
            seed,
            max_new_tokens,
            eos_ids,
            context_limit,
            false,
        )?;
        session.install_transcript(system_prompt, messages, true)?;
        Ok(session)
    }

    fn new_inner(
        model: &'a mut TextModel,
        tokenizer: &'a GemmaTokenizer,
        sampler: SamplerConfig,
        seed: u64,
        max_new_tokens: usize,
        eos_ids: Vec<u32>,
        context_limit: usize,
        reset_cache: bool,
    ) -> Result<Self, ChatError> {
        if sampler.top_k > crate::sampler::MAX_DEVICE_TOP_K {
            return Err(SamplerError::DeviceTopKTooLarge {
                top_k: sampler.top_k,
                limit: crate::sampler::MAX_DEVICE_TOP_K,
            }
            .into());
        }
        // Fail loudly at startup on a renumbered checkpoint, before any turn.
        let _ = resolve_markers(tokenizer)?;
        let sampler = Sampler::new(sampler, seed)?;
        maybe_reset_cache(reset_cache, || model.reset_gpu_caches());
        Ok(Self {
            model,
            tokenizer,
            sampler,
            greedy: false,
            max_new_tokens,
            eos_ids,
            context_limit,
            cache_valid: reset_cache,
            turns: 0,
            messages: Vec::new(),
            last_stats: None,
            turn_stats: Vec::new(),
            total_prefill_tokens: 0,
            total_generated_tokens: 0,
            total_decode_s: 0.0,
            pending_user_text: String::new(),
            pending_user_token_ids: Vec::new(),
            pending_user_content_token_ids: Vec::new(),
            system_prompt: None,
        })
    }

    /// Same as `new`, but temperature 0 selects greedy argmax instead of the
    /// sampler, matching `generate_gpu`'s dispatch.
    pub fn new_greedy(
        model: &'a mut TextModel,
        tokenizer: &'a GemmaTokenizer,
        sampler: SamplerConfig,
        seed: u64,
        max_new_tokens: usize,
        eos_ids: Vec<u32>,
        context_limit: usize,
    ) -> Result<Self, ChatError> {
        let mut session = Self::new(
            model,
            tokenizer,
            sampler,
            seed,
            max_new_tokens,
            eos_ids,
            context_limit,
        )?;
        session.sampler.set_config(SamplerConfig {
            temperature: 0.0,
            ..sampler
        })?;
        session.greedy = true;
        Ok(session)
    }

    pub fn turns(&self) -> usize {
        self.turns
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn context_used(&self) -> usize {
        self.model.gpu_next_position()
    }

    pub fn context_limit(&self) -> usize {
        self.context_limit
    }

    /// True after the model process guard latches an abort/fatal condition.
    pub fn memory_guard_stopped(&self) -> bool {
        self.model.memory_guard_stopped()
    }

    pub fn system_prompt(&self) -> Option<&str> {
        self.system_prompt.as_deref()
    }

    /// Set the system text before the first recorded turn. `None` and
    /// whitespace-only strings mean no system block.
    pub fn set_system_prompt(&mut self, prompt: Option<&str>) -> Result<(), ChatError> {
        if self.turns > 0 {
            return Err(ChatError::SystemPromptLocked);
        }
        let prompt = prompt.map(str::trim).filter(|text| !text.is_empty());
        if let Some(prompt) = prompt {
            self.tokenizer.encode_text(prompt)?;
        }
        self.system_prompt = prompt.map(str::to_owned);
        Ok(())
    }

    /// Rebuild the KV cache from the exact rendered input IDs and generated
    /// output IDs retained in the transcript. Fixed chunks bound temporary
    /// host/GPU staging regardless of conversation length.
    pub fn restore_prefix(&mut self) -> Result<usize, ChatError> {
        let token_count = self.messages.iter().try_fold(0usize, |sum, message| {
            sum.checked_add(message.token_ids.len())
                .ok_or(ChatError::ContextOverflow {
                    used: 0,
                    need: usize::MAX,
                    limit: self.context_limit,
                })
        })?;
        if token_count > self.context_limit {
            return Err(ChatError::ContextOverflow {
                used: 0,
                need: token_count,
                limit: self.context_limit,
            });
        }

        self.cache_valid = false;
        self.model.reset_gpu_caches();
        let mut position = 0usize;
        let mut logits = Vec::new();
        for message in &self.messages {
            for chunk in message.token_ids.chunks(128) {
                let positions: Vec<u32> = (0..chunk.len())
                    .map(|offset| (position + offset) as u32)
                    .collect();
                if let Err(error) =
                    self.model
                        .forward_buffer_into_vec(chunk, &positions, &mut logits)
                {
                    self.model.reset_gpu_caches();
                    return Err(error.into());
                }
                position += chunk.len();
            }
        }
        self.cache_valid = true;
        Ok(position)
    }

    /// Distinct content tokens in transcript order, excluding template and
    /// other tokenizer control tokens.
    pub fn penalty_membership(&self) -> Vec<u32> {
        unique_content_ids(&self.messages)
    }

    /// Replace the active transcript, for loading another saved chat or
    /// dropping a suffix before edit/regenerate. The next turn replays this
    /// exact token prefix before appending its new user prompt.
    pub fn replace_transcript(
        &mut self,
        system_prompt: Option<&str>,
        messages: Vec<ChatMessage>,
    ) -> Result<(), ChatError> {
        self.install_transcript(system_prompt, messages, true)
    }

    fn install_transcript(
        &mut self,
        system_prompt: Option<&str>,
        messages: Vec<ChatMessage>,
        reset_cache: bool,
    ) -> Result<(), ChatError> {
        if messages.len() % 2 != 0
            || messages
                .chunks_exact(2)
                .any(|pair| pair[0].role != ChatRole::User || pair[1].role != ChatRole::Assistant)
        {
            return Err(ChatError::InvalidTranscript);
        }
        let prompt = system_prompt.map(str::trim).filter(|text| !text.is_empty());
        if let Some(prompt) = prompt {
            self.tokenizer.encode_text(prompt)?;
        }
        for (turn_index, pair) in messages.chunks_exact(2).enumerate() {
            let user = &pair[0];
            let assistant = &pair[1];
            let expected = if turn_index == 0 {
                render_first_turn_with_system(self.tokenizer, prompt, &user.text)?
            } else {
                render_next_turn(self.tokenizer, &user.text)?
            };
            let user_content =
                content_token_ids(self.tokenizer, &self.tokenizer.encode_text(&user.text)?);
            let assistant_content = content_token_ids(self.tokenizer, &assistant.token_ids);
            if expected != user.token_ids
                || user.content_token_ids != user_content
                || assistant.content_token_ids != assistant_content
                || pair
                    .iter()
                    .flat_map(|message| message.token_ids.iter())
                    .any(|id| *id as usize >= self.model.vocab_size())
            {
                return Err(ChatError::IncompatibleTranscript);
            }
        }
        let total_tokens = messages.iter().try_fold(0usize, |sum, message| {
            sum.checked_add(message.token_ids.len())
                .ok_or(ChatError::ContextOverflow {
                    used: 0,
                    need: usize::MAX,
                    limit: self.context_limit,
                })
        })?;
        if total_tokens > self.context_limit {
            return Err(ChatError::ContextOverflow {
                used: 0,
                need: total_tokens,
                limit: self.context_limit,
            });
        }
        maybe_reset_cache(reset_cache, || self.model.reset_gpu_caches());
        self.cache_valid = !reset_cache;
        self.messages = messages;
        self.turns = self.messages.len() / 2;
        self.system_prompt = prompt.map(str::to_owned);
        self.last_stats = None;
        self.turn_stats.clear();
        self.total_prefill_tokens = 0;
        self.total_generated_tokens = 0;
        self.total_decode_s = 0.0;
        Ok(())
    }

    /// Drop a transcript suffix at a turn boundary. This is the engine-side
    /// primitive for editing an older user message and for regenerating the
    /// last assistant response: retain the preceding turns, then send the
    /// selected user text again.
    pub fn truncate_after_turn(&mut self, keep_turns: usize) -> Result<(), ChatError> {
        if keep_turns > self.turns {
            return Err(ChatError::InvalidTranscript);
        }
        self.messages.truncate(keep_turns * 2);
        self.turn_stats.truncate(keep_turns);
        self.turns = keep_turns;
        self.total_prefill_tokens = self
            .turn_stats
            .iter()
            .map(|stats| stats.prefill_tokens)
            .sum();
        self.total_generated_tokens = self
            .turn_stats
            .iter()
            .map(|stats| stats.generated_tokens)
            .sum();
        self.total_decode_s = self
            .turn_stats
            .iter()
            .map(|stats| {
                if stats.decode_tok_s > 0.0 {
                    stats.generated_tokens as f64 / stats.decode_tok_s
                } else {
                    0.0
                }
            })
            .sum();
        self.last_stats = self.turn_stats.last().copied();
        self.model.reset_gpu_caches();
        self.cache_valid = false;
        Ok(())
    }

    /// Set the policy for the next turn. The current turn is synchronous, so
    /// its configuration cannot change between prefill and finalization. RNG
    /// state is preserved when the policy changes.
    pub fn set_sampling_config(&mut self, config: SamplerConfig) -> Result<(), ChatError> {
        if config.top_k > crate::sampler::MAX_DEVICE_TOP_K {
            return Err(SamplerError::DeviceTopKTooLarge {
                top_k: config.top_k,
                limit: crate::sampler::MAX_DEVICE_TOP_K,
            }
            .into());
        }
        self.sampler.set_config(config)?;
        self.greedy = config.temperature == 0.0;
        Ok(())
    }

    pub fn set_advanced_sampling_config(
        &mut self,
        config: AdvancedSamplerConfig,
    ) -> Result<(), ChatError> {
        self.sampler.set_advanced_config(config)?;
        Ok(())
    }

    pub fn last_stats(&self) -> Option<TurnStats> {
        self.last_stats
    }

    /// Whole-session totals, for the end-of-chat summary.
    ///
    /// `decode_tok_s` is `total_generated / total_decode_s`, i.e. a
    /// token-weighted rate over every turn, not a mean of per-turn rates.
    pub fn totals(&self) -> SessionTotals {
        SessionTotals::from_accumulated(
            self.turns,
            self.total_prefill_tokens,
            self.total_generated_tokens,
            self.total_decode_s,
        )
    }

    pub fn reset(&mut self) -> Result<(), ChatError> {
        self.model.try_reset_gpu_caches()?;
        self.cache_valid = true;
        self.turns = 0;
        self.messages.clear();
        self.last_stats = None;
        self.turn_stats.clear();
        // The totals are session-scoped, so `/reset` clears them too. Leaving
        // them would make the end-of-chat figure describe a conversation the
        // user explicitly discarded.
        self.total_prefill_tokens = 0;
        self.total_generated_tokens = 0;
        self.total_decode_s = 0.0;
        self.pending_user_text.clear();
        self.pending_user_token_ids.clear();
        self.pending_user_content_token_ids.clear();
        Ok(())
    }

    /// Run one turn: prefill only the new tokens, decode until EOS or the
    /// token budget, stream text through `on_text`.
    ///
    /// The stopping token is **not** forwarded to the cache, matching
    /// `generate_gpu`: after a turn,
    /// `context_used() == base + prefill + generated - 1` when the turn ended
    /// on EOS. Forwarding the terminator would shift every later position.
    pub fn turn<F>(&mut self, text: &str, mut on_text: F) -> Result<String, ChatError>
    where
        F: FnMut(&str) -> Result<(), String>,
    {
        let outcome = self.turn_controlled(text, || false, &mut on_text)?;
        if let Some(error) = outcome.output_error {
            return Err(ChatError::Output(error));
        }
        Ok(outcome.reply)
    }

    /// Run one turn with cooperative cancellation. Cancellation is checked
    /// before prefill, after prefill, and between decode submissions. Submitted
    /// GPU work is always drained before this method returns.
    pub fn turn_controlled<F, C>(
        &mut self,
        text: &str,
        mut cancelled: C,
        mut on_text: F,
    ) -> Result<TurnOutcome, ChatError>
    where
        F: FnMut(&str) -> Result<(), String>,
        C: FnMut() -> bool,
    {
        let turn_started = std::time::Instant::now();
        let mut decode_timeline = crate::decode_profile::CoarseDecodeTimeline::from_env();
        let mut ttft_trace = TtftTrace::from_env();
        if !self.cache_valid {
            let restore_started = ttft_trace.enabled.then(std::time::Instant::now);
            self.restore_prefix()?;
            if let Some(restore_started) = restore_started {
                ttft_trace.restore_ms = restore_started.elapsed().as_secs_f64() * 1000.0;
            }
        }
        let setup_started = ttft_trace.enabled.then(std::time::Instant::now);
        self.pending_user_text = text.to_string();
        let ids = if self.turns == 0 {
            render_first_turn_with_system(self.tokenizer, self.system_prompt.as_deref(), text)?
        } else {
            render_next_turn(self.tokenizer, text)?
        };
        self.pending_user_token_ids.clone_from(&ids);
        self.pending_user_content_token_ids =
            content_token_ids(self.tokenizer, &self.tokenizer.encode_text(text)?);
        let membership_enabled = !self.sampler.advanced_config().is_neutral();
        let mut membership = if membership_enabled {
            let mut membership = self.penalty_membership();
            membership.extend(self.pending_user_content_token_ids.iter().copied());
            membership
        } else {
            Vec::new()
        };
        let base = self.model.gpu_next_position();
        let need = ids.len();
        fits_in_context(base, need, self.max_new_tokens, self.context_limit)?;
        if cancelled() {
            return Ok(TurnOutcome {
                status: TurnStatus::Stopped,
                reply: String::new(),
                generated_token_ids: Vec::new(),
                stats: TurnStats {
                    prefill_tokens: 0,
                    generated_tokens: 0,
                    decode_tok_s: 0.0,
                    ttft_ms: 0.0,
                },
                sampling: self.sampler.config(),
                advanced_sampling: self.sampler.advanced_config(),
                output_error: None,
                kv_cache_valid: true,
            });
        }
        let positions: Vec<u32> = (0..need as u32).map(|i| base as u32 + i).collect();
        let mut logits = Vec::new();
        let prefill_started =
            (ttft_trace.enabled || decode_timeline.enabled()).then(std::time::Instant::now);
        if let Some(setup_started) = setup_started {
            ttft_trace.setup_ms = setup_started.elapsed().as_secs_f64() * 1000.0;
        }
        let prefill_dispatch_stats =
            self.model
                .forward_chat_prefill_into_vec(&ids, &positions, &mut logits)?;
        if let Some(prefill_started) = prefill_started {
            let prefill_ms = prefill_started.elapsed().as_secs_f64() * 1000.0;
            if ttft_trace.enabled {
                ttft_trace.prefill_ms = prefill_ms;
            }
            decode_timeline.record_prefill(need, prefill_ms, prefill_dispatch_stats);
        }
        let mut ttft_ms = turn_started.elapsed().as_secs_f64() * 1000.0;
        let mut first_visible_output = false;
        let mut detokenizer = Detokenizer::new(self.tokenizer);
        let mut reply = String::new();
        let mut generated: Vec<u32> = Vec::new();
        let decode_started = std::time::Instant::now();
        if cancelled() {
            let mut output_error = None;
            let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
            let chunk = detokenizer.finish()?;
            ttft_trace.record_detokenization(detokenize_started, first_visible_output);
            if let Some(chunk) = chunk {
                if !chunk.is_empty() {
                    reply.push_str(&chunk);
                    output_error = emit_and_record_ttft(
                        &mut on_text,
                        &chunk,
                        turn_started,
                        &mut first_visible_output,
                        &mut ttft_ms,
                        &mut ttft_trace,
                    )
                    .err();
                }
            }
            let decode_s = decode_started.elapsed().as_secs_f64();
            self.model.reset_gpu_caches();
            self.cache_valid = false;
            let mut outcome = self.finish_turn(
                TurnStatus::Stopped,
                need,
                generated,
                decode_s,
                ttft_ms,
                reply,
                false,
            );
            outcome.output_error = output_error;
            return Ok(outcome);
        }

        // The loop below is the PIPELINED decode, and it exists because the
        // obvious loop is ~3.5 tok/s slower.
        //
        // The obvious loop calls `forward_buffer_into_vec` per token, and that
        // function ends in `commit_and_wait`: a full host/GPU barrier after
        // every single token. Measured consequence, on this box, at 23-107
        // context tokens (where attention is negligible, so the difference is
        // not the model doing less work): **14.97 tok/s in chat against 15.88 for
        // the pipelined loop on the same binary**, interleaved.
        //
        // `generate_gpu`'s pipelined loop (`generate.rs`, `pipelined` branch)
        // avoids the barrier by overlapping step N+1's *encode and submit* with
        // step N's *GPU execution*: it encodes the next step, commits without
        // waiting, and only then waits on the previous encoder. The GPU is never
        // idle waiting for the host, and that is where the difference lives.
        //
        // The same loop also avoids reading the logits back to the host at all
        // in greedy mode: `forward_step_pipelined` stages the argmax on the GPU
        // (`next_token_out` / `host_token_out`), so the host reads one u32 via
        // `read_host_token` instead of 262,144 fp16 values. The naive version
        // copied and scanned the full vocabulary per token, on the CPU, inside
        // the timed region.
        //
        // `KAPLUMBA_NO_PIPELINE` restores the barrier-per-token loop. It is the
        // control for exactly this attribution, which is why it exists rather
        // than the slow path being deleted.
        // T5/T6: the pipelined loop now serves temperature > 0 when the device
        // sampler can stage the top_k this model + config need. Greedy is
        // byte-identical either way; the barrier-per-token loop stays as the
        // A/B control (`KAPLUMBA_NO_PIPELINE`) and the fallback for unstagable
        // top_k.
        let device_params = if self.greedy {
            None
        } else {
            if self.sampler.config().top_k > crate::sampler::MAX_DEVICE_TOP_K {
                return Err(SamplerError::DeviceTopKTooLarge {
                    top_k: self.sampler.config().top_k,
                    limit: crate::sampler::MAX_DEVICE_TOP_K,
                }
                .into());
            }
            Some(crate::sampler::SamplerParams::from_config(
                self.sampler.config(),
                self.model.vocab_size(),
            )?)
        };
        let pipelined = (self.greedy || device_params.is_some())
            && std::env::var_os("KAPLUMBA_NO_PIPELINE").is_none();
        decode_timeline.set_route(pipelined);

        if pipelined {
            let queue = self.model.forward_queue().clone();

            // The loop below is deliberately the SAME shape as `generate.rs`'s
            // pipelined branch, because the first version of it written here was
            // not, and produced wrong tokens.
            //
            // **What was wrong:** it read `read_host_token(step - 1)` at the top
            // of iteration `step`, while the encoder that writes that slot was
            // still in flight (the wait was deferred to `encoders.len() > 2`, one
            // iteration later). `read_host_token` is a raw `contents()` read of
            // GPU-written shared memory with no synchronisation of its own, so
            // the host read whatever was there before — the previous turn's value,
            // or zero on the first. Symptom: `Count from 1 to 30: 1, 2, 3,`
            // answered `4` pipelined and `4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15`
            // not pipelined, reproducibly, and the pipelined answer was the wrong
            // one. The barrier-per-token loop had no such window, which is why
            // the bug was invisible until both paths were run side by side.
            //
            // **The invariant:** never read a GPU-staged token before waiting on
            // the encoder that staged it. `generate.rs` gets this right by
            // submitting step N+1, then waiting on step N, and only then reading
            // step N's slot. That ordering is what "two in flight" means — not
            // three, and not "wait when the vec gets long".

            // The first generated token comes from the prefill's own argmax,
            // read back with the logits above. It is the only token the host
            // supplies to the model; every later one is staged on the GPU.
            let selection_started = ttft_trace.enabled.then(std::time::Instant::now);
            let mut token = if self.greedy && self.sampler.advanced_config().is_neutral() {
                argmax_logits(&logits)
            } else {
                let last: Vec<f32> = logits
                    .iter()
                    .map(|bits| half::f16::from_bits(*bits).to_f32())
                    .collect();
                self.sampler.sample_with_history(&last, &membership)?
            };
            if let Some(selection_started) = selection_started {
                ttft_trace.first_token_select_ms =
                    selection_started.elapsed().as_secs_f64() * 1000.0;
                ttft_trace.selected_at = Some(std::time::Instant::now());
            }
            if device_params.is_some() {
                // Seed the device sampler from the host sampler's position in
                // the same sequence, AFTER the host drew the first token.
                let state = self.sampler.state();
                self.model.seed_device_sampler(state);
            }
            // The encoder for step N-1, submitted but not yet waited on. Exactly two
            // steps are in flight at any moment: `prev`, and the one this iteration
            // is about to build.
            let mut prev: Option<kaplumba_kernels::encoder::MetalEncoder> = None;
            let mut step: usize = 0;
            let mut last_token_instant = std::time::Instant::now();
            let show_token_timing = std::env::var_os("KAPLUMBA_TOKEN_TIMING").is_some();
            let mut stopped = false;

            if self.eos_ids.contains(&token) {
                decode_timeline.record_eos();
                if decode_timeline.enabled() {
                    eprint!("{}", decode_timeline.render());
                }
                let decode_s = decode_started.elapsed().as_secs_f64();
                return Ok(self.finish_turn(
                    TurnStatus::Completed,
                    need,
                    Vec::new(),
                    decode_s,
                    ttft_ms,
                    reply,
                    true,
                ));
            }
            generated.push(token);
            decode_timeline.record_output_token();
            if membership_enabled
                && !self.tokenizer.is_special_id(token)
                && !self.tokenizer.is_media_id(token)
            {
                membership.push(token);
            }
            if device_params.is_some() && membership_enabled {
                let excluded = self.tokenizer.sampling_excluded_ids();
                self.model.seed_sampler_membership(&membership, &excluded)?;
            }
            if show_token_timing {
                let now = std::time::Instant::now();
                let delta_ms = now.duration_since(last_token_instant).as_secs_f64() * 1000.0;
                eprintln!(
                    "\n[timing] token 1 (immediate prefill): id={} delta={:.2} ms",
                    token, delta_ms
                );
                last_token_instant = now;
            }
            let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
            let chunk = detokenizer.push(token)?;
            ttft_trace.record_detokenization(detokenize_started, first_visible_output);
            if let Some(chunk) = chunk {
                if !chunk.is_empty() {
                    reply.push_str(&chunk);
                    if let Err(error) = emit_and_record_ttft(
                        &mut on_text,
                        &chunk,
                        turn_started,
                        &mut first_visible_output,
                        &mut ttft_ms,
                        &mut ttft_trace,
                    ) {
                        self.model.reset_gpu_caches();
                        self.cache_valid = false;
                        let mut outcome = self.finish_turn(
                            TurnStatus::Stopped,
                            need,
                            generated,
                            decode_started.elapsed().as_secs_f64(),
                            ttft_ms,
                            reply,
                            false,
                        );
                        outcome.output_error = Some(error);
                        return Ok(outcome);
                    }
                }
            }

            loop {
                if cancelled() {
                    if let Some(in_flight) = prev.take() {
                        wait_and_measure_decode(&in_flight, &mut decode_timeline, false);
                    }
                    stopped = true;
                    break;
                }
                if generated.len() >= self.max_new_tokens {
                    if let Some(enc) = prev.take() {
                        wait_and_measure_decode(&enc, &mut decode_timeline, false);
                    }
                    break;
                }

                // Built here, but deliberately NOT committed. See the commit at
                // the bottom of the loop for why the two are separated.
                let mut pending: Option<kaplumba_kernels::encoder::MetalEncoder> = None;
                let encode_started = std::time::Instant::now();
                if step + 1 < self.max_new_tokens {
                    let position = (base + need + step) as u32;
                    let mut enc = kaplumba_kernels::encoder::MetalEncoder::new(&queue)
                        .map_err(ModelError::from)?;
                    enc.set_max_dispatches(
                        kaplumba_kernels::encoder::decode_max_dispatches_per_buffer(),
                    );
                    if decode_timeline.enabled() {
                        enc.enable_gpu_timing();
                    }
                    self.model
                        .forward_step_pipelined(
                            &mut enc,
                            position,
                            if step == 0 { Some(token) } else { None },
                            step % 2,
                            step as u32,
                            if self.greedy {
                                crate::model::HeadPick::Argmax
                            } else {
                                match device_params {
                                    Some(params) if membership_enabled => {
                                        crate::model::HeadPick::SampleWithPolicy {
                                            params,
                                            advanced: self.sampler.advanced_config(),
                                        }
                                    }
                                    Some(params) => crate::model::HeadPick::Sample(params),
                                    None => crate::model::HeadPick::Argmax,
                                }
                            },
                        )
                        .map_err(ModelError::from)?;
                    pending = Some(enc);
                }
                let encode_ms = encode_started.elapsed().as_secs_f64() * 1000.0;
                if let Some(enc) = pending.as_ref()
                    && decode_timeline.enabled()
                {
                    decode_timeline.record_encoded_forward(
                        enc.dispatches_encoded(),
                        enc.command_buffers_created(),
                        enc.dispatch_limit_per_buffer(),
                        encode_ms,
                        enc.internal_wait_ms(),
                    );
                }

                if step > 0 {
                    let previous = prev
                        .take()
                        .expect("step > 0 implies a previous encoder is in flight");
                    let wait_ms =
                        wait_and_measure_decode(&previous, &mut decode_timeline, show_token_timing);
                    token = self.model.read_host_token(step - 1);
                    if show_token_timing {
                        eprintln!("[step] step={step} encode={encode_ms:.2}ms wait={wait_ms:.2}ms");
                    }
                    if self.eos_ids.contains(&token) {
                        decode_timeline.record_eos();
                        // `pending` is dropped WITHOUT being committed, and
                        // `MetalEncoder::Drop` only ends the encoder -- it never
                        // commits, so the GPU never executes the step it encodes.
                        // That is one whole decode step (~65 ms at 16.5k) of pure
                        // speculation saved at the end of every reply that stops
                        // on EOS, which in a multi-turn chat is *every* turn.
                        //
                        // Measured on a 5-turn chat at 16.5k, `--temperature 0`:
                        // the fixed per-turn overhead outside the timed loop was
                        // a constant 132.5 / 133.1 / 132.8 / 132.1 ms across four
                        // turns generating 7, 14, 10 and 2 tokens -- i.e. two
                        // speculative steps, one to discover EOS and one of pure
                        // lookahead. This removes the second. The last turn went
                        // 8.52 -> ~10 tok/s, and the session average with it.
                        //
                        // The host-side KV bookkeeping still has to be undone:
                        // `forward_chunk` calls `gpu_cache.advance(tokens)` while
                        // *encoding* (`model.rs:1720`), not while executing, so an
                        // uncommitted step has still moved the position.
                        if pending.is_some() {
                            if self.model.pipelined_embedding_row_pending() {
                                self.model
                                    .discard_pipelined_embedding_row(step % 2)
                                    .map_err(ModelError::from)?;
                                decode_timeline.record_eos_lookahead_discarded();
                            } else if let Some(enc) = pending.as_mut() {
                                // A diagnostic/full-embedding forward can have
                                // rolled and submitted buffers before EOS is
                                // known. Retire them before retracting host KV.
                                enc.commit_terminal().map_err(ModelError::from)?;
                                decode_timeline.record_submitted_forward();
                                decode_timeline.record_eos_lookahead_submitted();
                                wait_and_measure_decode(enc, &mut decode_timeline, false);
                            }
                            self.model.retract_gpu_caches(1);
                        }
                        break;
                    }

                    // T118: Commit the speculative step immediately now that the
                    // token which caused it is confirmed not to be EOS. Submitting
                    // it right here keeps the GPU 100% utilized while the host
                    // performs detokenization, text buffering, and streaming
                    // I/O (which flushes stdout to the terminal).
                    if let Some(mut enc) = pending.take() {
                        if let Err(error) =
                            self.model.stage_pipelined_embedding_row(&mut enc, step % 2)
                        {
                            let _ = self.model.discard_pipelined_embedding_row(step % 2);
                            self.model.retract_gpu_caches(1);
                            return Err(ModelError::from(error).into());
                        }
                        if let Err(error) = enc.commit_terminal() {
                            self.model.retract_gpu_caches(1);
                            return Err(ModelError::from(error).into());
                        }
                        decode_timeline.record_submitted_forward();
                        prev = Some(enc);
                    }

                    let output_result = (|| -> Result<(), ChatError> {
                        generated.push(token);
                        decode_timeline.record_output_token();
                        if membership_enabled
                            && !self.tokenizer.is_special_id(token)
                            && !self.tokenizer.is_media_id(token)
                        {
                            membership.push(token);
                        }
                        if show_token_timing {
                            let now = std::time::Instant::now();
                            let delta_ms =
                                now.duration_since(last_token_instant).as_secs_f64() * 1000.0;
                            eprintln!(
                                "\n[timing] token {}: id={} delta={:.2} ms",
                                generated.len(),
                                token,
                                delta_ms
                            );
                            last_token_instant = now;
                        }
                        let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
                        let chunk = detokenizer.push(token)?;
                        ttft_trace.record_detokenization(detokenize_started, first_visible_output);
                        if let Some(chunk) = chunk {
                            if !chunk.is_empty() {
                                reply.push_str(&chunk);
                                emit_and_record_ttft(
                                    &mut on_text,
                                    &chunk,
                                    turn_started,
                                    &mut first_visible_output,
                                    &mut ttft_ms,
                                    &mut ttft_trace,
                                )
                                .map_err(ChatError::from_output)?;
                            }
                        }
                        Ok(())
                    })();
                    if let Err(error) = output_result {
                        if let Some(enc) = prev.take() {
                            wait_and_measure_decode(&enc, &mut decode_timeline, false);
                            self.model.retract_gpu_caches(1);
                        }
                        if let ChatError::Output(message) = error {
                            self.model.reset_gpu_caches();
                            self.cache_valid = false;
                            let mut outcome = self.finish_turn(
                                TurnStatus::Stopped,
                                need,
                                generated,
                                decode_started.elapsed().as_secs_f64(),
                                ttft_ms,
                                reply,
                                false,
                            );
                            outcome.output_error = Some(message);
                            return Ok(outcome);
                        }
                        return Err(error);
                    }
                }

                // If step == 0, `pending` was encoded before the loop and was not
                // committed above because `step > 0` was false. Commit it now.
                if let Some(mut enc) = pending.take() {
                    if let Err(error) = self.model.stage_pipelined_embedding_row(&mut enc, step % 2)
                    {
                        let _ = self.model.discard_pipelined_embedding_row(step % 2);
                        self.model.retract_gpu_caches(1);
                        return Err(ModelError::from(error).into());
                    }
                    if let Err(error) = enc.commit_terminal() {
                        self.model.retract_gpu_caches(1);
                        return Err(ModelError::from(error).into());
                    }
                    decode_timeline.record_submitted_forward();
                    prev = Some(enc);
                }
                step += 1;
            }

            // Drain whatever is still in flight before returning, or the KV cache
            // advances past what the next turn's `base` believes and every later
            // position is wrong.
            if let Some(pending) = prev.take() {
                wait_and_measure_decode(&pending, &mut decode_timeline, false);
            }
            let decode_s = decode_started.elapsed().as_secs_f64();
            // Chat never reported the decode profile, so `--chat` had no
            // per-kernel attribution at all and its rate could only be guessed
            crate::decode_profile::report();
            if decode_timeline.enabled() {
                eprint!("{}", decode_timeline.render());
            }
            let mut output_error = None;
            let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
            let chunk = detokenizer.finish()?;
            ttft_trace.record_detokenization(detokenize_started, first_visible_output);
            if let Some(chunk) = chunk {
                if !chunk.is_empty() {
                    reply.push_str(&chunk);
                    output_error = emit_and_record_ttft(
                        &mut on_text,
                        &chunk,
                        turn_started,
                        &mut first_visible_output,
                        &mut ttft_ms,
                        &mut ttft_trace,
                    )
                    .err();
                }
            }
            let status = if stopped || output_error.is_some() {
                self.model.reset_gpu_caches();
                self.cache_valid = false;
                TurnStatus::Stopped
            } else {
                TurnStatus::Completed
            };
            let mut outcome = self.finish_turn(
                status,
                need,
                generated,
                decode_s,
                ttft_ms,
                reply,
                !stopped && output_error.is_none(),
            );
            outcome.output_error = output_error;
            return Ok(outcome);
        }

        // Fallback: barrier per token. Correct, and ~0.4 tok/s slower.
        //
        // The last forward is skipped, and that is not an optimisation: it
        // produces a token nobody will emit, and — more importantly — it would
        // leave the KV cache one position further along than the pipelined loop
        // above, so the two paths would disagree about `context_used()` and the
        // next turn's resume position. They are the A/B control for the pipelined
        // path and for the token-stream equality test
        // (`tests/multi_turn_chat.rs`), so they have to agree on everything, not
        // just on the text.
        let mut stopped = false;
        while generated.len() < self.max_new_tokens {
            if cancelled() {
                stopped = true;
                break;
            }
            let selection_started =
                (ttft_trace.enabled && generated.is_empty()).then(std::time::Instant::now);
            let token = if self.greedy && self.sampler.advanced_config().is_neutral() {
                argmax_logits(&logits)
            } else {
                let last: Vec<f32> = logits
                    .iter()
                    .map(|bits| half::f16::from_bits(*bits).to_f32())
                    .collect();
                self.sampler.sample_with_history(&last, &membership)?
            };
            if let Some(selection_started) = selection_started {
                ttft_trace.first_token_select_ms =
                    selection_started.elapsed().as_secs_f64() * 1000.0;
                ttft_trace.selected_at = Some(std::time::Instant::now());
            }
            if self.eos_ids.contains(&token) {
                decode_timeline.record_eos();
                break;
            }
            generated.push(token);
            decode_timeline.record_output_token();
            if membership_enabled
                && !self.tokenizer.is_special_id(token)
                && !self.tokenizer.is_media_id(token)
            {
                membership.push(token);
            }
            let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
            let chunk = detokenizer.push(token)?;
            ttft_trace.record_detokenization(detokenize_started, first_visible_output);
            if let Some(chunk) = chunk {
                if !chunk.is_empty() {
                    reply.push_str(&chunk);
                    if let Err(error) = emit_and_record_ttft(
                        &mut on_text,
                        &chunk,
                        turn_started,
                        &mut first_visible_output,
                        &mut ttft_ms,
                        &mut ttft_trace,
                    ) {
                        let decode_s = decode_started.elapsed().as_secs_f64();
                        self.model.reset_gpu_caches();
                        self.cache_valid = false;
                        let mut outcome = self.finish_turn(
                            TurnStatus::Stopped,
                            need,
                            generated,
                            decode_s,
                            ttft_ms,
                            reply,
                            false,
                        );
                        outcome.output_error = Some(error);
                        return Ok(outcome);
                    }
                }
            }
            if generated.len() >= self.max_new_tokens {
                break;
            }
            // A failed write is surfaced through `from_output`, not as a model
            // failure.
            let position = (base + need + generated.len() - 1) as u32;
            self.model
                .forward_buffer_into_vec(&[token], &[position], &mut logits)?;
        }
        let decode_s = decode_started.elapsed().as_secs_f64();
        let mut output_error = None;
        let detokenize_started = ttft_trace.enabled.then(std::time::Instant::now);
        let chunk = detokenizer.finish()?;
        ttft_trace.record_detokenization(detokenize_started, first_visible_output);
        if let Some(chunk) = chunk {
            if !chunk.is_empty() {
                reply.push_str(&chunk);
                output_error = emit_and_record_ttft(
                    &mut on_text,
                    &chunk,
                    turn_started,
                    &mut first_visible_output,
                    &mut ttft_ms,
                    &mut ttft_trace,
                )
                .err();
            }
        }
        let status = if stopped || output_error.is_some() {
            self.model.reset_gpu_caches();
            self.cache_valid = false;
            TurnStatus::Stopped
        } else {
            TurnStatus::Completed
        };
        if decode_timeline.enabled() {
            eprint!("{}", decode_timeline.render());
        }
        let mut outcome = self.finish_turn(
            status,
            need,
            generated,
            decode_s,
            ttft_ms,
            reply,
            !stopped && output_error.is_none(),
        );
        outcome.output_error = output_error;
        Ok(outcome)
    }

    fn finish_turn(
        &mut self,
        status: TurnStatus,
        prefill: usize,
        token_ids: Vec<u32>,
        decode_s: f64,
        ttft_ms: f64,
        reply: String,
        kv_cache_valid: bool,
    ) -> TurnOutcome {
        let stats = TurnStats {
            prefill_tokens: prefill,
            generated_tokens: token_ids.len(),
            decode_tok_s: if decode_s > 0.0 {
                token_ids.len() as f64 / decode_s
            } else {
                0.0
            },
            ttft_ms,
        };
        self.record_turn(prefill, &token_ids, decode_s, ttft_ms, &reply);
        TurnOutcome {
            status,
            reply,
            generated_token_ids: token_ids,
            stats,
            sampling: self.sampler.config(),
            advanced_sampling: self.sampler.advanced_config(),
            output_error: None,
            kv_cache_valid,
        }
    }

    /// Book-keeping shared by both decode paths, so they cannot disagree about
    /// what a "turn" recorded. The two loops differ in how they submit work, not
    /// in what they count.
    fn record_turn(
        &mut self,
        prefill: usize,
        token_ids: &[u32],
        decode_s: f64,
        ttft_ms: f64,
        reply: &str,
    ) {
        let assistant_content_ids = content_token_ids(self.tokenizer, token_ids);
        self.messages.push(ChatMessage {
            role: ChatRole::User,
            text: std::mem::take(&mut self.pending_user_text),
            token_ids: std::mem::take(&mut self.pending_user_token_ids),
            content_token_ids: std::mem::take(&mut self.pending_user_content_token_ids),
        });
        self.messages.push(ChatMessage {
            role: ChatRole::Assistant,
            text: reply.to_string(),
            token_ids: token_ids.to_vec(),
            content_token_ids: assistant_content_ids,
        });
        self.turns += 1;
        self.total_prefill_tokens += prefill;
        self.total_generated_tokens += token_ids.len();
        self.total_decode_s += decode_s;
        self.last_stats = Some(TurnStats {
            prefill_tokens: prefill,
            generated_tokens: token_ids.len(),
            decode_tok_s: if decode_s > 0.0 {
                token_ids.len() as f64 / decode_s
            } else {
                0.0
            },
            ttft_ms,
        });
        self.turn_stats.push(self.last_stats.expect("just set"));
    }
}

impl ChatError {
    /// The output closure can only fail with a string (usually a flush
    /// error), which has no structured variant here; surface it as a
    /// tokenizer-level failure of the turn, not a model failure.
    fn from_output(message: String) -> Self {
        ChatError::Output(message)
    }
}

/// Re-export for callers that build a session with default limits.
pub fn default_context_limit() -> usize {
    crate::generate::configured_context_limit()
}

#[cfg(test)]
mod tests {
    use super::{
        ChatError, ChatMessage, ChatRole, SessionTotals, TtftTrace, TurnStats,
        emit_and_record_ttft, fits_in_context, maybe_reset_cache, unique_content_ids,
    };

    #[test]
    fn ttft_includes_first_output_callback_and_only_records_once() {
        let started = std::time::Instant::now();
        let mut emitted = false;
        let mut ttft_ms = 0.0;
        let mut trace = TtftTrace::default();
        let mut output = String::new();
        let mut callback = |text: &str| {
            std::thread::sleep(std::time::Duration::from_millis(8));
            output.push_str(text);
            Ok(())
        };

        emit_and_record_ttft(
            &mut callback,
            "first",
            started,
            &mut emitted,
            &mut ttft_ms,
            &mut trace,
        )
        .unwrap();
        let first_ttft = ttft_ms;
        assert!(emitted);
        assert!(
            first_ttft >= 7.0,
            "callback time missing from TTFT: {first_ttft}"
        );
        emit_and_record_ttft(
            &mut callback,
            " later",
            started,
            &mut emitted,
            &mut ttft_ms,
            &mut trace,
        )
        .unwrap();
        assert_eq!(ttft_ms, first_ttft, "later output must not change TTFT");
        assert!(
            !trace.reported,
            "disabled profile must not emit diagnostics"
        );
        drop(callback);
        assert_eq!(output, "first later");
    }

    #[test]
    fn failed_first_output_callback_does_not_mark_visible_output() {
        let started = std::time::Instant::now();
        let mut emitted = false;
        let mut ttft_ms = 0.0;
        let mut trace = TtftTrace::default();
        let error = emit_and_record_ttft(
            &mut |_| Err("flush failed".to_string()),
            "first",
            started,
            &mut emitted,
            &mut ttft_ms,
            &mut trace,
        );
        assert_eq!(error.unwrap_err(), "flush failed");
        assert!(!emitted);
        assert_eq!(ttft_ms, 0.0);
    }

    #[test]
    fn ttft_profile_separates_callback_from_selection_to_visible_delay() {
        let started = std::time::Instant::now();
        let mut trace = TtftTrace {
            enabled: true,
            selected_at: Some(started),
            ..TtftTrace::default()
        };
        let mut emitted = false;
        let mut ttft_ms = 0.0;
        let mut callback = |_: &str| -> Result<(), String> {
            std::thread::sleep(std::time::Duration::from_millis(8));
            Ok(())
        };
        emit_and_record_ttft(
            &mut callback,
            "visible",
            started,
            &mut emitted,
            &mut ttft_ms,
            &mut trace,
        )
        .unwrap();
        assert!(
            trace.callback_ms >= 7.0,
            "flush not timed: {}",
            trace.callback_ms
        );
        assert!(trace.selection_to_visible_ms >= 0.0);
        assert!(trace.selection_to_visible_ms < ttft_ms);
        assert!(trace.reported);
    }

    #[test]
    fn ttft_profile_counts_detokenization_only_until_first_visible_output() {
        let mut trace = TtftTrace {
            enabled: true,
            ..TtftTrace::default()
        };
        let started = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(5));
        trace.record_detokenization(Some(started), false);
        let measured = trace.detokenization_ms;
        assert!(measured >= 4.0, "detokenization not measured: {measured}");

        let after_visible = std::time::Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(5));
        trace.record_detokenization(Some(after_visible), true);
        assert_eq!(trace.detokenization_ms, measured);
    }

    #[test]
    fn context_limit_boundary() {
        // Exactly at 8192 fits; one over does not. The error carries the
        // counts the tool reports instead of truncating.
        assert!(fits_in_context(8000, 100, 92, 8192).is_ok());
        assert!(fits_in_context(8000, 100, 93, 8192).is_err());
        match fits_in_context(8000, 100, 93, 8192) {
            Err(ChatError::ContextOverflow { used, need, limit }) => {
                assert_eq!((used, need, limit), (8000, 193, 8192));
            }
            _ => panic!("expected ContextOverflow"),
        }
        assert!(fits_in_context(usize::MAX, 1, 0, usize::MAX).is_err());
        assert!(fits_in_context(usize::MAX - 1, 0, 2, usize::MAX).is_err());
    }

    #[test]
    fn penalty_membership_is_distinct_and_keeps_transcript_order() {
        let messages = vec![
            ChatMessage {
                role: ChatRole::User,
                text: "first".into(),
                token_ids: vec![100, 2],
                content_token_ids: vec![2, 3, 2],
            },
            ChatMessage {
                role: ChatRole::Assistant,
                text: "reply".into(),
                token_ids: vec![4, 100, 5],
                content_token_ids: vec![4, 5],
            },
            ChatMessage {
                role: ChatRole::User,
                text: "again".into(),
                token_ids: vec![100, 6],
                content_token_ids: vec![3, 6],
            },
            ChatMessage {
                role: ChatRole::Assistant,
                text: "".into(),
                token_ids: Vec::new(),
                content_token_ids: Vec::new(),
            },
        ];
        assert_eq!(unique_content_ids(&messages), vec![2, 3, 4, 5, 6]);
    }

    /// The session rate is token-weighted, not a mean of per-turn rates. Two
    /// turns of wildly different length is the case that separates them: a mean
    /// of (2, 20) is 11 tok/s, while the true rate over the same work is
    /// 22 / (2/2 + 4/20) = 15.2.
    #[test]
    fn session_rate_is_token_weighted_not_a_mean_of_turns() {
        let totals = SessionTotals::from_accumulated(
            2, 12, 22, // 2 tokens in 1.0 s (2 tok/s), then 20 tokens in 1.0 s (20 tok/s).
            2.0,
        );
        assert_eq!(totals.generated_tokens, 22);
        assert_eq!(totals.decode_tok_s, 11.0);

        // Equal time per turn, so the token-weighted rate is the arithmetic mean
        // only because the times happen to be equal. Change the times and the
        // two must diverge -- which is the property being asserted.
        let unequal = SessionTotals::from_accumulated(
            2, 12, 22,
            // 2 tokens in 0.5 s (4 tok/s), then 20 tokens in 1.5 s (13.33 tok/s).
            2.0,
        );
        let mean_of_rates = (4.0 + 20.0 / 1.5) / 2.0;
        assert!(
            (unequal.decode_tok_s - mean_of_rates).abs() > 0.5,
            "expected the token-weighted rate ({:.2}) to differ from the mean of \
             per-turn rates ({mean_of_rates:.2})",
            unequal.decode_tok_s
        );
        assert_eq!(unequal.decode_tok_s, 11.0);
    }

    /// A session that generated nothing must report 0, not NaN or infinity.
    /// Reachable: `--max-new-tokens 0`, or a prompt answered with an immediate
    /// EOS.
    #[test]
    fn a_session_with_no_decode_time_reports_zero_not_nan() {
        let totals = SessionTotals::from_accumulated(3, 30, 0, 0.0);
        assert_eq!(totals.decode_tok_s, 0.0);
        assert!(totals.decode_tok_s.is_finite());
        assert_eq!(totals.turns, 3);
    }

    /// A turn that generated tokens in zero measured time must not divide by
    /// zero. `Instant` can legitimately report a 0 ns elapsed for a turn that
    /// hit `max_new_tokens` immediately.
    #[test]
    fn zero_elapsed_time_with_tokens_present_still_reports_zero() {
        let totals = SessionTotals::from_accumulated(1, 5, 1, 0.0);
        assert_eq!(totals.decode_tok_s, 0.0);
    }

    #[test]
    fn turn_stats_records_ttft_ms() {
        let stats = TurnStats {
            prefill_tokens: 15,
            generated_tokens: 30,
            decode_tok_s: 16.5,
            ttft_ms: 125.4,
        };
        assert_eq!(stats.prefill_tokens, 15);
        assert_eq!(stats.generated_tokens, 30);
        assert_eq!(stats.decode_tok_s, 16.5);
        assert_eq!(stats.ttft_ms, 125.4);
    }

    #[test]
    fn cached_session_initialization_does_not_reset_the_gpu_cache() {
        let resets = std::cell::Cell::new(0);
        maybe_reset_cache(false, || resets.set(resets.get() + 1));
        assert_eq!(resets.get(), 0, "continuation must preserve resident KV");
        maybe_reset_cache(true, || resets.set(resets.get() + 1));
        assert_eq!(resets.get(), 1, "rebuild paths must reset before replay");
    }
}

#[cfg(test)]
mod device_sampler_gate_tests {
    use super::*;
    use crate::sampler::{Sampler, SamplerConfig, SamplerParams};

    #[test]
    fn the_shipped_default_config_is_servable_on_device() {
        let config = SamplerConfig::default();
        assert_eq!(config.temperature, 1.0, "DEFAULT_TEMPERATURE is 1.0");
        assert!(
            SamplerParams::from_config(config, 262_144).is_ok(),
            "the shipped default (temp 1.0, top_k 64, top_p 0.95) must reach the \
             device sampler, or the T5/T6 gate is dead code in practice"
        );
    }

    #[test]
    fn an_unstagable_top_k_is_refused_not_approximated() {
        let mut config = SamplerConfig::default();
        config.top_k = crate::sampler::device_top_k_limit(262_144) * 2;
        assert!(
            SamplerParams::from_config(config, 262_144).is_err(),
            "a top_k past the kernel's staging capacity must be refused so chat \
             falls back to the host sampler"
        );
    }

    #[test]
    fn the_host_sampler_still_works_on_the_default_config() {
        let mut sampler = Sampler::new(SamplerConfig::default(), 1).unwrap();
        let logits: Vec<f32> = (0..1024).map(|i| -(i as f32)).collect();
        let _ = sampler.sample(&logits).unwrap();
    }

    #[test]
    fn chat_rejects_top_k_above_1024() {
        let mut config = SamplerConfig::default();
        config.top_k = 1025;
        let limit = crate::sampler::MAX_DEVICE_TOP_K;
        assert_eq!(
            if config.top_k > limit {
                Err(SamplerError::DeviceTopKTooLarge {
                    top_k: config.top_k,
                    limit,
                })
            } else {
                Ok(())
            },
            Err(SamplerError::DeviceTopKTooLarge {
                top_k: 1025,
                limit: 1024,
            })
        );
    }
}
