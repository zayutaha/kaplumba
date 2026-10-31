//! Single-thread owner for non-Send Metal/model state.
//!
//! The factory runs after the dedicated thread starts. It must construct the
//! model, tokenizer, and executor there; only plain request/event/status values
//! cross the worker boundary.

use kaplumba_chat_protocol::{ChatRecord, ModelStatus, Role, RunAction, RunRequest, RunSummary};
use kaplumba_engine::chat::{
    ChatMessage, ChatRole, ChatSession, fits_in_context, render_first_turn_with_system,
    render_next_turn,
};
use kaplumba_engine::config::{load_config, load_generation_config, load_quantization_config};
use kaplumba_engine::sampler::{AdvancedSamplerConfig, SamplerConfig};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{
    self, Receiver, RecvError, RecvTimeoutError, SyncSender, TryRecvError, TrySendError,
};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use thiserror::Error;

const RUN_QUEUE_CAPACITY: usize = 1;
const EVENT_QUEUE_CAPACITY: usize = 16;

#[derive(Debug, Clone)]
pub struct EngineRunRequest {
    pub command: RunRequest,
    /// Candidate transcript after the requested edit/branch operation. It is
    /// validated before persistence and carries the exact pending user IDs.
    pub chat: ChatRecord,
    pub assistant_message_id: String,
    pub resolved_seed: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkerError {
    #[error("the model worker is busy")]
    Busy,
    #[error("the model worker has stopped")]
    Stopped,
    #[error("the model is still loading")]
    Loading,
    #[error("the run was cancelled")]
    Cancelled,
    #[error("the run's client is too slow to receive output")]
    SlowConsumer,
    #[error("model worker failed: {0}")]
    Model(String),
    #[error("run request is invalid: {0}")]
    InvalidRequest(String),
}

/// Implemented by the object created and retained on the owner thread.
/// This trait intentionally has no `Send` bound: Metal handles stay on that
/// thread. The factory itself is `Send`, and produces this object inside it.
pub trait EngineExecutor<Request, Event, Response>: 'static {
    /// Perform model-owned validation and fill any exact tokenizer-derived
    /// fields before the caller commits durable run admission.
    fn validate(&mut self, _request: &mut Request) -> Result<(), WorkerError> {
        Ok(())
    }

    /// Return true when the owner thread must drop this executor after the
    /// current run, for example after the memory guard requests model unload.
    fn stop_worker_after_current_run(&self) -> bool {
        false
    }

    fn execute(
        &mut self,
        request: Request,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(Event) -> Result<(), WorkerError>,
    ) -> Result<Response, WorkerError>;
}

struct RunMessage<Request, Event, Response> {
    request: Request,
    cancelled: Arc<AtomicBool>,
    events: SyncSender<Event>,
    done: SyncSender<Result<Response, WorkerError>>,
}

pub type ModelSwapFactory<Request, Event, Response> = Box<
    dyn FnOnce() -> Result<
            (
                Box<dyn EngineExecutor<Request, Event, Response>>,
                ModelStatus,
            ),
            String,
        > + Send,
>;

enum Message<Request, Event, Response> {
    Validate(Request, SyncSender<Result<Request, WorkerError>>),
    Run(RunMessage<Request, Event, Response>),
    Swap(
        ModelSwapFactory<Request, Event, Response>,
        SyncSender<Result<ModelStatus, WorkerError>>,
    ),
    Shutdown,
}

/// Cloneable status view. It carries DTOs only; no model/Metal object crosses
/// the worker boundary.
#[derive(Clone)]
pub struct WorkerStatus(Arc<RwLock<Result<ModelStatus, String>>>);

impl WorkerStatus {
    pub fn snapshot(&self) -> Result<ModelStatus, String> {
        self.0
            .read()
            .map_err(|_| "model status lock poisoned".to_string())?
            .clone()
    }
}

pub struct EngineWorker<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static> {
    sender: SyncSender<Message<Request, Event, Response>>,
    status: WorkerStatus,
    active: Arc<AtomicBool>,
    active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    thread: Option<JoinHandle<()>>,
}

impl<Request, Event, Response> EngineWorker<Request, Event, Response>
where
    Request: Send + 'static,
    Event: Send + 'static,
    Response: Send + 'static,
{
    /// Start a dedicated owner thread. `factory` runs on that thread, so it is
    /// the right place to load TextModel and GemmaTokenizer.
    pub fn start<F>(factory: F) -> Self
    where
        F: FnOnce() -> Result<
                (
                    Box<dyn EngineExecutor<Request, Event, Response>>,
                    ModelStatus,
                ),
                String,
            > + Send
            + 'static,
    {
        let (sender, receiver) = mpsc::sync_channel(RUN_QUEUE_CAPACITY);
        let status = WorkerStatus(Arc::new(RwLock::new(Err("model is loading".into()))));
        let status_for_thread = status.clone();
        let active = Arc::new(AtomicBool::new(false));
        let active_for_thread = active.clone();
        let active_cancel = Arc::new(Mutex::new(None));
        let cancel_for_thread = active_cancel.clone();
        let thread = thread::Builder::new()
            .name("kaplumba-model-owner".into())
            .spawn(move || {
                let created = factory();
                let mut executor = match created {
                    Ok((executor, capabilities)) => {
                        if let Ok(mut state) = status_for_thread.0.write() {
                            *state = Ok(capabilities);
                        }
                        executor
                    }
                    Err(error) => {
                        if let Ok(mut state) = status_for_thread.0.write() {
                            *state = Err(error);
                        }
                        return;
                    }
                };

                loop {
                    let message = match receiver.recv_timeout(std::time::Duration::from_millis(50))
                    {
                        Ok(message) => message,
                        Err(RecvTimeoutError::Timeout) => {
                            if executor.stop_worker_after_current_run() {
                                if let Ok(mut state) = status_for_thread.0.write() {
                                    *state = Err(
                                        "model memory guard stopped the worker; reload required"
                                            .into(),
                                    );
                                }
                                break;
                            }
                            continue;
                        }
                        Err(RecvTimeoutError::Disconnected) => break,
                    };
                    match message {
                        Message::Shutdown => break,
                        Message::Validate(mut request, reply) => {
                            let result = executor.validate(&mut request).map(|()| request);
                            let stop_worker = executor.stop_worker_after_current_run();
                            let _ = reply.send(result);
                            if stop_worker {
                                if let Ok(mut state) = status_for_thread.0.write() {
                                    *state = Err(
                                        "model memory guard stopped the worker; reload required"
                                            .into(),
                                    );
                                }
                                break;
                            }
                        }
                        Message::Run(run) => {
                            let result = if run.cancelled.load(Ordering::Acquire) {
                                Err(WorkerError::Cancelled)
                            } else {
                                let mut emit = |event| match run.events.try_send(event) {
                                    Ok(()) => Ok(()),
                                    Err(TrySendError::Full(_)) => {
                                        run.cancelled.store(true, Ordering::Release);
                                        Err(WorkerError::SlowConsumer)
                                    }
                                    Err(TrySendError::Disconnected(_)) => {
                                        run.cancelled.store(true, Ordering::Release);
                                        Err(WorkerError::Cancelled)
                                    }
                                };
                                executor.execute(run.request, &run.cancelled, &mut emit)
                            };
                            let stop_worker = executor.stop_worker_after_current_run();
                            let _ = run.done.send(result);
                            if let Ok(mut cancel) = cancel_for_thread.lock() {
                                *cancel = None;
                            }
                            active_for_thread.store(false, Ordering::Release);
                            if stop_worker {
                                if let Ok(mut state) = status_for_thread.0.write() {
                                    *state = Err(
                                        "model memory guard stopped the worker; reload required"
                                            .into(),
                                    );
                                }
                                break;
                            }
                        }
                        Message::Swap(new_factory, reply) => {
                            drop(executor);
                            if let Ok(mut state) = status_for_thread.0.write() {
                                *state = Err("model is loading".into());
                            }
                            match new_factory() {
                                Ok((new_exec, capabilities)) => {
                                    if let Ok(mut state) = status_for_thread.0.write() {
                                        *state = Ok(capabilities.clone());
                                    }
                                    executor = new_exec;
                                    let _ = reply.send(Ok(capabilities));
                                }
                                Err(error) => {
                                    if let Ok(mut state) = status_for_thread.0.write() {
                                        *state = Err(error.clone());
                                    }
                                    let _ = reply.send(Err(WorkerError::Model(error)));
                                    return;
                                }
                            }
                        }
                    }
                }
            })
            .expect("failed to spawn model owner thread");
        Self {
            sender,
            status,
            active,
            active_cancel,
            thread: Some(thread),
        }
    }

    pub fn status(&self) -> WorkerStatus {
        self.status.clone()
    }

    pub fn is_busy(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Run the executor's validation hook on the owner thread without
    /// starting a generation. Callers persist only after this succeeds.
    pub fn validate(&self, request: Request) -> Result<Request, WorkerError> {
        match self.status.snapshot() {
            Ok(status) if status.state == kaplumba_chat_protocol::ModelState::Ready => {}
            Ok(_) => return Err(WorkerError::Busy),
            Err(message) if message == "model is loading" => return Err(WorkerError::Loading),
            Err(message) => return Err(WorkerError::Model(message)),
        }
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(WorkerError::Busy);
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let result = match self.sender.try_send(Message::Validate(request, reply_tx)) {
            Ok(()) => reply_rx.recv().unwrap_or(Err(WorkerError::Stopped)),
            Err(TrySendError::Full(_)) => Err(WorkerError::Busy),
            Err(TrySendError::Disconnected(_)) => Err(WorkerError::Stopped),
        };
        self.active.store(false, Ordering::Release);
        result
    }

    /// Swap the model dynamically on the owner thread. The previous executor
    /// and its GPU memory allocations are released before the new factory runs.
    pub fn swap<F>(&self, factory: F) -> Result<ModelStatus, WorkerError>
    where
        F: FnOnce() -> Result<
                (
                    Box<dyn EngineExecutor<Request, Event, Response>>,
                    ModelStatus,
                ),
                String,
            > + Send
            + 'static,
    {
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(WorkerError::Busy);
        }
        let (done_sender, done_receiver) = mpsc::sync_channel(1);
        let send_result = self
            .sender
            .try_send(Message::Swap(Box::new(factory), done_sender));
        let result = match send_result {
            Ok(()) => done_receiver.recv().unwrap_or(Err(WorkerError::Stopped)),
            Err(TrySendError::Full(_)) => Err(WorkerError::Busy),
            Err(TrySendError::Disconnected(_)) => Err(WorkerError::Stopped),
        };
        self.active.store(false, Ordering::Release);
        result
    }

    /// Admit one run. A second tab/request gets Busy immediately; no queue is
    /// formed. The bounded event receiver cancels execution on slow consumers.
    pub fn submit(&self, request: Request) -> Result<RunHandle<Event, Response>, WorkerError> {
        match self.status.snapshot() {
            Ok(status) if status.state == kaplumba_chat_protocol::ModelState::Ready => {}
            Ok(_) => return Err(WorkerError::Busy),
            Err(message) if message == "model is loading" => return Err(WorkerError::Loading),
            Err(message) => return Err(WorkerError::Model(message)),
        }
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(WorkerError::Busy);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        if let Ok(mut active_cancel) = self.active_cancel.lock() {
            *active_cancel = Some(cancelled.clone());
        }
        let (event_tx, events) = mpsc::sync_channel(EVENT_QUEUE_CAPACITY);
        let (done_tx, done) = mpsc::sync_channel(1);
        let message = Message::Run(RunMessage {
            request,
            cancelled: cancelled.clone(),
            events: event_tx,
            done: done_tx,
        });
        match self.sender.try_send(message) {
            Ok(()) => Ok(RunHandle {
                events,
                done,
                cancelled,
                finished: false,
            }),
            Err(TrySendError::Full(_)) => {
                if let Ok(mut active_cancel) = self.active_cancel.lock() {
                    *active_cancel = None;
                }
                self.active.store(false, Ordering::Release);
                Err(WorkerError::Busy)
            }
            Err(TrySendError::Disconnected(_)) => {
                if let Ok(mut active_cancel) = self.active_cancel.lock() {
                    *active_cancel = None;
                }
                self.active.store(false, Ordering::Release);
                Err(WorkerError::Stopped)
            }
        }
    }

    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        if let Ok(cancel) = self.active_cancel.lock()
            && let Some(cancel) = cancel.as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        let _ = self.sender.send(Message::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static> Drop
    for EngineWorker<Request, Event, Response>
{
    fn drop(&mut self) {
        if let Ok(cancel) = self.active_cancel.lock()
            && let Some(cancel) = cancel.as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        // Destruction must not block behind a full queue or in-flight model
        // work. The disconnected sender makes the owner exit after draining
        // already-admitted work; explicit `shutdown` remains the join point.
        let _ = self.sender.try_send(Message::Shutdown);
        self.thread.take();
    }
}

pub struct RunHandle<Event, Response> {
    events: Receiver<Event>,
    done: Receiver<Result<Response, WorkerError>>,
    cancelled: Arc<AtomicBool>,
    finished: bool,
}

impl<Event, Response> RunHandle<Event, Response> {
    pub fn recv_event(&self) -> Result<Event, RecvError> {
        self.events.recv()
    }

    pub fn try_recv_event(&self) -> Result<Event, TryRecvError> {
        self.events.try_recv()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn control(&self) -> RunControl {
        RunControl(self.cancelled.clone())
    }

    pub fn finish(mut self) -> Result<Response, WorkerError> {
        let result = self.done.recv().unwrap_or(Err(WorkerError::Stopped));
        self.finished = true;
        result
    }
}

#[derive(Clone)]
pub struct RunControl(Arc<AtomicBool>);

impl RunControl {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
}

impl<Event, Response> Drop for RunHandle<Event, Response> {
    fn drop(&mut self) {
        if !self.finished {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// Real model bundle. It is constructed inside the owner factory and remains
/// there; future run handling borrows it locally to create `ChatSession`.
pub struct KaplumbaModelOwner {
    pub model: kaplumba_engine::model::TextModel,
    pub tokenizer: kaplumba_engine::tokenizer::GemmaTokenizer,
    pub model_path: PathBuf,
}

impl KaplumbaModelOwner {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, String> {
        let model_path = model_path.as_ref().to_path_buf();
        // Interactive server chat must make the same forced load attempt as
        // CLI chat. OS memory estimates remain diagnostic warnings; genuine
        // checkpoint, Metal, allocation, and tokenizer errors still surface.
        let model =
            kaplumba_engine::model::TextModel::load_from_dir_with_force_load(&model_path, true)
                .map_err(|error| error.to_string())?;
        let tokenizer = kaplumba_engine::tokenizer::GemmaTokenizer::from_model_dir(&model_path)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            model,
            tokenizer,
            model_path,
        })
    }

    pub fn into_executor(self) -> Result<(KaplumbaChatExecutor, ModelStatus), String> {
        let config =
            load_config(&self.model_path.join("config.json")).map_err(|error| error.to_string())?;
        let quantization =
            load_quantization_config(&self.model_path.join("quantization_config.json"))
                .map_err(|error| error.to_string())?;
        let generation = load_generation_config(&self.model_path.join("generation_config.json"))
            .map_err(|error| error.to_string())?;
        let context_limit = kaplumba_engine::generate::model_context_limit(
            quantization.bits,
            config.max_position_embeddings,
        );
        let status = ModelStatus {
            model_name: quantization.display_label(
                &self
                    .model_path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("local model")
                    .to_owned(),
            ),
            model_fingerprint: model_fingerprint(&self.model_path)?,
            state: kaplumba_chat_protocol::ModelState::Ready,
            context_limit: context_limit as u32,
            top_k_limit: kaplumba_engine::sampler::MAX_DEVICE_TOP_K as u32,
            active_run_id: None,
        };
        Ok((
            KaplumbaChatExecutor {
                model: self.model,
                tokenizer: self.tokenizer,
                eos_ids: generation.eos_token_ids,
                context_limit,
                active_chat_id: None,
                active_system_prompt: None,
                active_messages: Vec::new(),
                active_cache_position: 0,
                active_cache_valid: false,
            },
            status,
        ))
    }
}

pub struct KaplumbaChatExecutor {
    model: kaplumba_engine::model::TextModel,
    tokenizer: kaplumba_engine::tokenizer::GemmaTokenizer,
    eos_ids: Vec<u32>,
    context_limit: usize,
    active_chat_id: Option<String>,
    active_system_prompt: Option<String>,
    active_messages: Vec<ChatMessage>,
    active_cache_position: usize,
    active_cache_valid: bool,
}

fn can_reuse_chat_cache(
    action: RunAction,
    chat_id: &str,
    system_prompt: Option<&str>,
    prior_messages: &[ChatMessage],
    active_chat_id: Option<&str>,
    active_system_prompt: Option<&str>,
    active_messages: &[ChatMessage],
    active_cache_valid: bool,
    active_cache_position: usize,
    model_cache_position: usize,
) -> bool {
    action == RunAction::Send
        && active_cache_valid
        && active_chat_id == Some(chat_id)
        && active_system_prompt == system_prompt
        && active_messages == prior_messages
        && active_cache_position == model_cache_position
}

impl EngineExecutor<EngineRunRequest, kaplumba_chat_protocol::WorkerEvent, RunSummary>
    for KaplumbaChatExecutor
{
    fn stop_worker_after_current_run(&self) -> bool {
        self.model.memory_guard_stopped()
    }

    fn validate(&mut self, request: &mut EngineRunRequest) -> Result<(), WorkerError> {
        let messages = &mut request.chat.messages;
        if messages.len() < 2 || messages.len() % 2 != 0 {
            return Err(WorkerError::InvalidRequest(
                "chat transcript is not a complete turn branch".into(),
            ));
        }
        let user_index = messages.len() - 2;
        if messages[user_index].role != Role::User
            || messages[user_index + 1].role != Role::Assistant
            || messages[user_index + 1].id != request.assistant_message_id
        {
            return Err(WorkerError::InvalidRequest(
                "pending turn is not the transcript tail".into(),
            ));
        }
        request
            .chat
            .settings
            .validate(
                kaplumba_engine::sampler::MAX_DEVICE_TOP_K as u32,
                self.context_limit as u32,
            )
            .map_err(|error| WorkerError::InvalidRequest(error.to_string()))?;
        let prior_messages = &messages[..user_index];
        let used = prior_messages.iter().try_fold(0usize, |sum, message| {
            sum.checked_add(message.token_ids.len())
                .ok_or_else(|| WorkerError::InvalidRequest("context token count overflow".into()))
        })?;
        let current_text = &messages[user_index].content;
        let need = if prior_messages.is_empty() {
            render_first_turn_with_system(
                &self.tokenizer,
                (!request.chat.system_prompt.is_empty())
                    .then_some(request.chat.system_prompt.as_str()),
                current_text,
            )
        } else {
            render_next_turn(&self.tokenizer, current_text)
        }
        .map_err(|error| WorkerError::InvalidRequest(error.to_string()))?;
        fits_in_context(
            used,
            need.len(),
            request.chat.settings.max_new_tokens as usize,
            self.context_limit,
        )
        .map_err(|error| WorkerError::InvalidRequest(error.to_string()))?;
        messages[user_index].token_ids = need;
        Ok(())
    }

    fn execute(
        &mut self,
        request: EngineRunRequest,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(kaplumba_chat_protocol::WorkerEvent) -> Result<(), WorkerError>,
    ) -> Result<RunSummary, WorkerError> {
        use kaplumba_chat_protocol::{TurnStatus as WireTurnStatus, WorkerEvent};

        let chat = &request.chat;
        let user_index = chat.messages.len() - 2;
        let prior = chat.messages[..user_index]
            .iter()
            .map(|message| {
                let role = match message.role {
                    Role::User => ChatRole::User,
                    Role::Assistant => ChatRole::Assistant,
                };
                let content_token_ids = match role {
                    ChatRole::User => self
                        .tokenizer
                        .encode_text(&message.content)
                        .map_err(|error| WorkerError::Model(error.to_string()))?,
                    ChatRole::Assistant => message.token_ids.clone(),
                }
                .into_iter()
                .filter(|id| !self.tokenizer.is_special_id(*id) && !self.tokenizer.is_media_id(*id))
                .collect();
                Ok(ChatMessage {
                    role,
                    text: message.content.clone(),
                    token_ids: message.token_ids.clone(),
                    content_token_ids,
                })
            })
            .collect::<Result<Vec<_>, WorkerError>>()?;
        let settings = &chat.settings;
        let sampler = SamplerConfig {
            temperature: settings.temperature,
            top_k: settings.top_k as usize,
            top_p: settings.top_p,
        };
        let system_prompt = (!chat.system_prompt.is_empty()).then_some(chat.system_prompt.as_str());
        let reuse_cache = can_reuse_chat_cache(
            request.command.action,
            &chat.id,
            system_prompt,
            &prior,
            self.active_chat_id.as_deref(),
            self.active_system_prompt.as_deref(),
            &self.active_messages,
            self.active_cache_valid,
            self.active_cache_position,
            self.model.gpu_next_position(),
        );
        // Any failure below must force a replay on the next request. A cache is
        // made reusable again only after a completed turn and all final events
        // have been emitted successfully.
        self.active_cache_valid = false;
        let mut session = if reuse_cache {
            match ChatSession::from_cached_prefix(
                &mut self.model,
                &self.tokenizer,
                sampler,
                request.resolved_seed,
                settings.max_new_tokens as usize,
                self.eos_ids.clone(),
                self.context_limit,
                system_prompt,
                prior.clone(),
                self.active_cache_position,
            ) {
                Ok(session) => session,
                Err(_) => ChatSession::from_transcript(
                    &mut self.model,
                    &self.tokenizer,
                    sampler,
                    request.resolved_seed,
                    settings.max_new_tokens as usize,
                    self.eos_ids.clone(),
                    self.context_limit,
                    system_prompt,
                    prior,
                )
                .map_err(|error| WorkerError::Model(error.to_string()))?,
            }
        } else {
            ChatSession::from_transcript(
                &mut self.model,
                &self.tokenizer,
                sampler,
                request.resolved_seed,
                settings.max_new_tokens as usize,
                self.eos_ids.clone(),
                self.context_limit,
                system_prompt,
                prior,
            )
            .map_err(|error| WorkerError::Model(error.to_string()))?
        };
        session
            .set_advanced_sampling_config(AdvancedSamplerConfig {
                min_p: settings.min_p,
                repetition_penalty: settings.repetition_penalty,
            })
            .map_err(|error| WorkerError::Model(error.to_string()))?;
        let mut sequence = 0u64;
        let mut emit_error = None;
        let outcome = session
            .turn_controlled(
                &chat.messages[user_index].content,
                || cancelled.load(Ordering::Acquire),
                |text| {
                    let event = WorkerEvent::Delta {
                        sequence,
                        text: text.to_owned(),
                    };
                    sequence = sequence.saturating_add(1);
                    match emit(event) {
                        Ok(()) => Ok(()),
                        Err(error) => {
                            emit_error = Some(error.clone());
                            Err(error.to_string())
                        }
                    }
                },
            )
            .map_err(|error| WorkerError::Model(error.to_string()))?;
        let cache_valid_after = outcome.kv_cache_valid
            && outcome.status == kaplumba_engine::chat::TurnStatus::Completed
            && outcome.output_error.is_none();
        let cached_messages = session.messages().to_vec();
        let cached_position = session.context_used();
        if let Some(error) = emit_error {
            return Err(error);
        }
        let turn_messages = session.messages();
        let current_user = turn_messages
            .get(turn_messages.len().saturating_sub(2))
            .ok_or_else(|| WorkerError::Model("engine did not retain the user turn".into()))?;
        let current_assistant = turn_messages
            .last()
            .ok_or_else(|| WorkerError::Model("engine did not retain the assistant turn".into()))?;
        emit(WorkerEvent::FinalTokens {
            user_token_ids: current_user.token_ids.clone(),
            assistant_token_ids: current_assistant.token_ids.clone(),
        })?;
        if let Some(error) = outcome.output_error {
            return Err(WorkerError::Model(error));
        }
        let status = match outcome.status {
            kaplumba_engine::chat::TurnStatus::Completed => WireTurnStatus::Completed,
            kaplumba_engine::chat::TurnStatus::Stopped => WireTurnStatus::Stopped,
        };
        emit(WorkerEvent::Stats {
            ttft_ms: Some(outcome.stats.ttft_ms),
            decode_tokens_per_second: Some(outcome.stats.decode_tok_s),
        })?;
        self.active_chat_id = Some(chat.id.clone());
        self.active_system_prompt = system_prompt.map(str::to_owned);
        self.active_messages = cached_messages;
        self.active_cache_position = cached_position;
        self.active_cache_valid = cache_valid_after;
        Ok(RunSummary {
            revision: chat.revision,
            status,
            end_reason: Some(if status == WireTurnStatus::Stopped {
                "stopped".into()
            } else if outcome.generated_token_ids.len() >= settings.max_new_tokens as usize {
                "length".into()
            } else {
                "eos".into()
            }),
            error: None,
            ttft_ms: Some(outcome.stats.ttft_ms),
            decode_tokens_per_second: Some(outcome.stats.decode_tok_s),
        })
    }
}

pub fn model_fingerprint(model_path: &Path) -> Result<String, String> {
    let mut hash = 0xcbf29ce484222325u64;
    hash_file(&mut hash, &model_path.join("config.json"))?;
    hash_file(&mut hash, &model_path.join("generation_config.json"))?;
    let index = model_path.join("model.safetensors.index.json");
    if index.exists() {
        hash_file(&mut hash, &index)?;
    }
    let mut shards = std::fs::read_dir(model_path)
        .map_err(|error| error.to_string())?
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .path()
                .extension()
                .is_some_and(|extension| extension == "safetensors")
        })
        .collect::<Vec<_>>();
    shards.sort_by_key(|entry| entry.file_name());
    for shard in shards {
        hash_bytes(&mut hash, shard.file_name().to_string_lossy().as_bytes());
        let metadata = shard.metadata().map_err(|error| error.to_string())?;
        hash_bytes(&mut hash, &metadata.len().to_le_bytes());
    }
    Ok(format!("fnv1a64-{hash:016x}"))
}

pub fn tokenizer_fingerprint(model_path: &Path) -> Result<String, String> {
    let mut hash = 0xcbf29ce484222325u64;
    hash_file(&mut hash, &model_path.join("tokenizer.json"))?;
    let config = model_path.join("tokenizer_config.json");
    if config.exists() {
        hash_file(&mut hash, &config)?;
    }
    Ok(format!("fnv1a64-{hash:016x}"))
}

fn hash_file(hash: &mut u64, path: &Path) -> Result<(), String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|error| error.to_string())?;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if count == 0 {
            break;
        }
        hash_bytes(hash, &buffer[..count]);
    }
    Ok(())
}

fn hash_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaplumba_chat_protocol::ModelState;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn interactive_server_model_load_forces_past_memory_admission() {
        let source = include_str!("worker.rs");
        let load = source
            .split("pub fn load(model_path: impl AsRef<Path>)")
            .nth(1)
            .and_then(|tail| tail.split("pub fn into_executor").next())
            .expect("KaplumbaModelOwner::load implementation");
        let force_call = load
            .find("TextModel::load_from_dir_with_force_load")
            .map(|start| &load[start..])
            .expect("forced model-loader call");
        let call = force_call.split(".map_err").next().unwrap_or(force_call);
        let compact_call: String = call.chars().filter(|char| !char.is_whitespace()).collect();
        assert!(
            compact_call.contains("(&model_path,true)"),
            "interactive server loading must force the engine's warning-and-continue path"
        );
        assert!(
            load.contains(".map_err(|error| error.to_string())?"),
            "force mode must still propagate actual model-load failures"
        );
    }

    fn model_status(state: ModelState) -> ModelStatus {
        ModelStatus {
            model_name: "test-model".into(),
            model_fingerprint: "model-fingerprint".into(),
            state,
            context_limit: 8192,
            top_k_limit: 64,
            active_run_id: None,
        }
    }

    fn cached_prefix() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: ChatRole::User,
                text: "first".into(),
                token_ids: vec![1, 2],
                content_token_ids: vec![1],
            },
            ChatMessage {
                role: ChatRole::Assistant,
                text: "answer".into(),
                token_ids: vec![3, 4],
                content_token_ids: vec![3, 4],
            },
        ]
    }

    #[test]
    fn same_chat_send_reuses_only_the_identical_valid_owner_cache() {
        let prefix = cached_prefix();
        let reusable = || {
            can_reuse_chat_cache(
                RunAction::Send,
                "chat-a",
                Some("system"),
                &prefix,
                Some("chat-a"),
                Some("system"),
                &prefix,
                true,
                42,
                42,
            )
        };
        assert!(reusable(), "ordinary second turn must continue in-place");

        assert!(!can_reuse_chat_cache(
            RunAction::EditAndResend,
            "chat-a",
            Some("system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            42,
        ));
        assert!(!can_reuse_chat_cache(
            RunAction::Regenerate,
            "chat-a",
            Some("system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            42,
        ));
        assert!(!can_reuse_chat_cache(
            RunAction::Send,
            "chat-b",
            Some("system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            42,
        ));
        assert!(!can_reuse_chat_cache(
            RunAction::Send,
            "chat-a",
            Some("changed system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            42,
        ));
        let mut changed_prefix = prefix.clone();
        changed_prefix[0].token_ids[1] = 99;
        assert!(!can_reuse_chat_cache(
            RunAction::Send,
            "chat-a",
            Some("system"),
            &changed_prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            42,
        ));
        assert!(!can_reuse_chat_cache(
            RunAction::Send,
            "chat-a",
            Some("system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            false,
            42,
            42,
        ));
        assert!(!can_reuse_chat_cache(
            RunAction::Send,
            "chat-a",
            Some("system"),
            &prefix,
            Some("chat-a"),
            Some("system"),
            &prefix,
            true,
            42,
            41,
        ));
    }

    struct ThreadCheckingExecutor {
        owner_thread: thread::ThreadId,
    }

    impl EngineExecutor<(), u32, thread::ThreadId> for ThreadCheckingExecutor {
        fn execute(
            &mut self,
            (): (),
            cancelled: &AtomicBool,
            emit: &mut dyn FnMut(u32) -> Result<(), WorkerError>,
        ) -> Result<thread::ThreadId, WorkerError> {
            if cancelled.load(Ordering::Acquire) {
                return Err(WorkerError::Cancelled);
            }
            emit(7)?;
            assert_eq!(thread::current().id(), self.owner_thread);
            Ok(self.owner_thread)
        }
    }

    fn ready_worker() -> EngineWorker<(), u32, thread::ThreadId> {
        EngineWorker::start(|| {
            let owner_thread = thread::current().id();
            Ok((
                Box::new(ThreadCheckingExecutor { owner_thread }),
                model_status(ModelState::Ready),
            ))
        })
    }

    struct GuardStopExecutor {
        stop: Arc<AtomicBool>,
        dropped: Arc<AtomicBool>,
    }

    impl Drop for GuardStopExecutor {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl EngineExecutor<(), (), ()> for GuardStopExecutor {
        fn stop_worker_after_current_run(&self) -> bool {
            self.stop.load(Ordering::Acquire)
        }

        fn execute(
            &mut self,
            (): (),
            _cancelled: &AtomicBool,
            _emit: &mut dyn FnMut(()) -> Result<(), WorkerError>,
        ) -> Result<(), WorkerError> {
            Ok(())
        }
    }

    fn wait_for_status<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static>(
        worker: &EngineWorker<Request, Event, Response>,
    ) {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            if worker.status().snapshot().is_ok() || std::time::Instant::now() >= deadline {
                return;
            }
            thread::yield_now();
        }
    }

    #[test]
    fn factory_and_executor_run_on_the_dedicated_owner_thread() {
        let caller = thread::current().id();
        let worker = ready_worker();
        wait_for_status(&worker);
        let status = worker.status().snapshot().unwrap();
        assert_eq!(status.state, ModelState::Ready);
        let run = worker.submit(()).unwrap();
        assert_eq!(run.recv_event().unwrap(), 7);
        assert_ne!(run.finish().unwrap(), caller);
        worker.shutdown();
    }

    #[test]
    fn idle_guard_trip_drops_executor_and_marks_worker_unavailable() {
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicBool::new(false));
        let stop_for_factory = stop.clone();
        let dropped_for_factory = dropped.clone();
        let worker = EngineWorker::<(), (), ()>::start(move || {
            Ok((
                Box::new(GuardStopExecutor {
                    stop: stop_for_factory,
                    dropped: dropped_for_factory,
                }),
                model_status(ModelState::Ready),
            ))
        });
        wait_for_status(&worker);
        stop.store(true, Ordering::Release);

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            if dropped.load(Ordering::Acquire) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "executor was not unloaded"
            );
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(
            worker.status().snapshot().unwrap_err(),
            "model memory guard stopped the worker; reload required"
        );
        assert!(matches!(worker.submit(()), Err(WorkerError::Model(_))));
        worker.shutdown();
    }

    #[test]
    fn worker_swap_updates_executor_and_status() {
        let worker = ready_worker();
        wait_for_status(&worker);
        let status = worker.status().snapshot().unwrap();
        assert_eq!(status.state, ModelState::Ready);

        let swapped = worker
            .swap(|| {
                let owner_thread = thread::current().id();
                let mut status = model_status(ModelState::Ready);
                status.model_name = "swapped-model".into();
                Ok((Box::new(ThreadCheckingExecutor { owner_thread }), status))
            })
            .unwrap();

        assert_eq!(swapped.model_name, "swapped-model");
        let status_now = worker.status().snapshot().unwrap();
        assert_eq!(status_now.model_name, "swapped-model");

        let run = worker.submit(()).unwrap();
        assert_eq!(run.recv_event().unwrap(), 7);
        assert_ne!(run.finish().unwrap(), thread::current().id());
        worker.shutdown();
    }

    struct BlockingExecutor {
        release: Receiver<()>,
        entered: SyncSender<()>,
    }

    impl EngineExecutor<(), (), ()> for BlockingExecutor {
        fn execute(
            &mut self,
            (): (),
            cancelled: &AtomicBool,
            _: &mut dyn FnMut(()) -> Result<(), WorkerError>,
        ) -> Result<(), WorkerError> {
            let _ = self.entered.send(());
            let _ = self.release.recv();
            if cancelled.load(Ordering::Acquire) {
                Err(WorkerError::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn only_one_run_is_admitted_and_cancel_is_visible_to_the_owner() {
        let (release_tx, release_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let worker = EngineWorker::start(move || {
            Ok((
                Box::new(BlockingExecutor {
                    release: release_rx,
                    entered: entered_tx,
                }),
                model_status(ModelState::Ready),
            ))
        });
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(worker.submit(()), Err(WorkerError::Busy)));
        run.cancel();
        release_tx.send(()).unwrap();
        assert_eq!(run.finish(), Err(WorkerError::Cancelled));
        worker.shutdown();
    }

    struct FloodExecutor;

    impl EngineExecutor<(), usize, usize> for FloodExecutor {
        fn execute(
            &mut self,
            (): (),
            _: &AtomicBool,
            emit: &mut dyn FnMut(usize) -> Result<(), WorkerError>,
        ) -> Result<usize, WorkerError> {
            for index in 0..EVENT_QUEUE_CAPACITY + 2 {
                emit(index)?;
            }
            Ok(EVENT_QUEUE_CAPACITY + 2)
        }
    }

    #[test]
    fn bounded_output_cancels_a_slow_consumer_without_dropping_silently() {
        let worker =
            EngineWorker::start(|| Ok((Box::new(FloodExecutor), model_status(ModelState::Ready))));
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        assert_eq!(run.finish(), Err(WorkerError::SlowConsumer));
        worker.shutdown();
    }

    #[test]
    fn startup_failure_is_reported_and_future_submits_are_rejected() {
        let worker: EngineWorker<(), (), ()> = EngineWorker::start(|| Err("bad model".into()));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while worker.status().snapshot() == Err("model is loading".into())
            && std::time::Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert_eq!(worker.status().snapshot(), Err("bad model".into()));
        assert!(matches!(
            worker.submit(()),
            Err(WorkerError::Model(message)) if message == "bad model"
        ));
        worker.shutdown();
    }

    #[test]
    fn loading_model_rejects_run_admission_until_factory_is_ready() {
        let (release_tx, release_rx) = mpsc::channel();
        let worker = EngineWorker::start(move || {
            release_rx.recv().unwrap();
            Ok((
                Box::new(ThreadCheckingExecutor {
                    owner_thread: thread::current().id(),
                }),
                model_status(ModelState::Ready),
            ))
        });
        assert_eq!(worker.submit(()).err(), Some(WorkerError::Loading));
        release_tx.send(()).unwrap();
        wait_for_status(&worker);
        assert!(worker.submit(()).is_ok());
        worker.shutdown();
    }

    #[test]
    fn dropping_a_run_requests_cancellation() {
        let (release_tx, release_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let worker = EngineWorker::start(move || {
            Ok((
                Box::new(BlockingExecutor {
                    release: release_rx,
                    entered: entered_tx,
                }),
                model_status(ModelState::Ready),
            ))
        });
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(run);
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while worker.active.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(!worker.active.load(Ordering::Acquire));
        let second = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        assert_eq!(second.finish(), Ok(()));
        worker.shutdown();
    }
}
