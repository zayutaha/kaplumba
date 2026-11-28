//! Loopback-only, revisioned HTTP API for local saved chats.

use crate::store::{ChatStore, StoreError, append_message};
use crate::worker::{EngineRunRequest, EngineWorker, RunControl, RunHandle, WorkerError};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{Sink, SinkExt, StreamExt};
use kaplumba_chat_protocol::{
    ApiError, ChatRecord, ChatSummary, MessageRecord, ModelStatus, Role, RunAction, RunRequest,
    RunSummary, SamplingSettings, StreamCommand, StreamEvent, TurnRecord, TurnStatus, WorkerEvent,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, RwLock};
use uuid::Uuid;

const SESSION_COOKIE: &str = "kaplumba_session";
const MAX_REQUEST_BYTES: usize = 64 * 1024;
const MAX_DELTA_BYTES: usize = 8 * 1024;
const STREAM_QUEUE_CAPACITY: usize = 16;
const MAX_STREAM_BUFFER_BYTES: usize = 256 * 1024;
const STREAM_BATCH_INTERVAL: std::time::Duration = std::time::Duration::from_millis(16);
const HEARTBEAT_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5);
const HEARTBEAT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

pub type RunWorker = EngineWorker<EngineRunRequest, WorkerEvent, RunSummary>;

#[derive(Clone)]
pub struct ApiState {
    store: Arc<Mutex<ChatStore>>,
    model: Arc<RwLock<ModelStatus>>,
    tokenizer_fingerprint: Arc<RwLock<String>>,
    port: u16,
    session_token: Arc<String>,
    run_worker: Option<Arc<RunWorker>>,
    external_backend: bool,
}

impl ApiState {
    pub fn new(
        store: ChatStore,
        model: ModelStatus,
        tokenizer_fingerprint: String,
        port: u16,
    ) -> Self {
        Self {
            store: Arc::new(Mutex::new(store)),
            model: Arc::new(RwLock::new(model)),
            tokenizer_fingerprint: Arc::new(RwLock::new(tokenizer_fingerprint)),
            port,
            session_token: Arc::new(Uuid::new_v4().simple().to_string()),
            run_worker: None,
            external_backend: false,
        }
    }

    pub fn with_run_worker(mut self, worker: Arc<RunWorker>) -> Self {
        self.run_worker = Some(worker);
        self
    }

    pub fn with_external_backend(mut self) -> Self {
        self.external_backend = true;
        self
    }

    pub fn model_status(&self) -> Result<ModelStatus, ApiFailure> {
        let mut model = self
            .model
            .read()
            .map(|model| model.clone())
            .map_err(|_| ApiFailure::internal("model status lock poisoned"))?;
        if let Some(worker) = &self.run_worker {
            match worker.status().snapshot() {
                Ok(ready) => {
                    model.model_name = ready.model_name;
                    model.model_fingerprint = ready.model_fingerprint;
                    model.context_limit = ready.context_limit;
                    model.top_k_limit = ready.top_k_limit;
                    model.state = if worker.is_busy() {
                        kaplumba_chat_protocol::ModelState::Busy
                    } else {
                        kaplumba_chat_protocol::ModelState::Ready
                    };
                }
                Err(message) if message == "model is loading" => {
                    model.state = kaplumba_chat_protocol::ModelState::Loading;
                }
                Err(_) => model.state = kaplumba_chat_protocol::ModelState::Failed,
            }
        }
        Ok(model)
    }
}

pub fn router(state: ApiState) -> Router {
    let router = Router::new()
        .route("/api/v1/session", get(session))
        .route("/api/v1/status", get(status))
        .route("/api/v1/models", get(list_models_v1))
        .route("/api/v1/models/load", post(load_model_v1))
        .route("/api/models", get(list_models_v1))
        .route("/api/models/load", post(load_model_v1))
        .route("/api/inference/load", post(load_model_v1))
        .route("/api/inference/unload", post(unload_model_stub))
        .route("/api/v1/stream", get(stream))
        .route("/api/v1/chats", get(list_chats).post(create_chat))
        .route("/api/v1/chat-summaries", get(list_chat_summaries))
        .route(
            "/api/v1/chats/{id}",
            get(get_chat).patch(patch_chat).delete(delete_chat),
        )
        .route(
            "/openapi.json",
            axum::routing::any(|| async {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/json")],
                    "{}",
                )
            }),
        )
        .route("/api/{*path}", axum::routing::any(api_fallback))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BYTES));
    #[cfg(feature = "embedded-assets")]
    let router = router.fallback(get(crate::assets::serve));
    router.with_state(state)
}

#[derive(Debug)]
pub struct ApiFailure {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl ApiFailure {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    fn forbidden(message: impl Into<String>) -> Self {
        Self::new(StatusCode::FORBIDDEN, "origin_rejected", message)
    }

    fn unauthorized() -> Self {
        Self::new(
            StatusCode::UNAUTHORIZED,
            "session_required",
            "open the local Kaplumba page to establish its session",
        )
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", message)
    }
}

impl IntoResponse for ApiFailure {
    fn into_response(self) -> Response<Body> {
        let body = ApiError {
            code: self.code.into(),
            message: self.message,
            request_id: None,
            details: None,
        };
        (self.status, Json(body)).into_response()
    }
}

fn host_and_origin(
    headers: &HeaderMap,
    port: u16,
    require_origin: bool,
) -> Result<String, ApiFailure> {
    let host = headers
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| ApiFailure::forbidden("Host header is required"))?;
    let expected_ip = format!("127.0.0.1:{port}");
    let expected_localhost = format!("localhost:{port}");
    if host != expected_ip && host != expected_localhost {
        return Err(ApiFailure::forbidden(
            "request Host is not a local Kaplumba origin",
        ));
    }
    let origin = headers
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok());
    if require_origin && origin.is_none() {
        return Err(ApiFailure::forbidden(
            "same-origin request Origin is required",
        ));
    }
    if let Some(origin) = origin {
        let expected = format!("http://{host}");
        if origin.trim_end_matches('/') != expected {
            return Err(ApiFailure::forbidden(
                "cross-origin requests are not allowed",
            ));
        }
    }
    Ok(host.to_owned())
}

fn has_session(headers: &HeaderMap, token: &str) -> bool {
    headers
        .get(header::COOKIE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|cookies| {
            cookies.split(';').any(|cookie| {
                cookie.trim().strip_prefix(&format!("{SESSION_COOKIE}=")) == Some(token)
            })
        })
}

fn authorize(headers: &HeaderMap, state: &ApiState, mutation: bool) -> Result<(), ApiFailure> {
    host_and_origin(headers, state.port, mutation)?;
    if mutation && !has_session(headers, &state.session_token) {
        return Err(ApiFailure::unauthorized());
    }
    Ok(())
}

async fn session(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Response, ApiFailure> {
    // Initial same-origin GETs may omit Origin in some browsers. Host is still
    // checked; every mutation requires both Origin and the session cookie.
    host_and_origin(&headers, state.port, false)?;
    let mut response = Json(serde_json::json!({ "ready": true })).into_response();
    let cookie = format!(
        "{SESSION_COOKIE}={}; Path=/; HttpOnly; SameSite=Strict",
        state.session_token
    );
    let value =
        HeaderValue::from_str(&cookie).map_err(|error| ApiFailure::internal(error.to_string()))?;
    response.headers_mut().insert(header::SET_COOKIE, value);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    Ok(response)
}

async fn status(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<ModelStatus>, ApiFailure> {
    authorize(&headers, &state, false)?;
    Ok(Json(state.model_status()?))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCatalogItem {
    pub id: String,
    pub name: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelCatalogResponse {
    pub models: Vec<ModelCatalogItem>,
    pub active_model: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LoadModelPayload {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub model_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelLoadResponse {
    pub model_name: String,
    pub model_fingerprint: String,
    pub state: kaplumba_chat_protocol::ModelState,
    pub context_limit: u32,
    pub top_k_limit: u32,
    pub active_run_id: Option<String>,
    pub status: String,
    pub model: String,
    pub display_name: String,
    pub is_vision: bool,
    pub is_lora: bool,
    pub is_local_model: bool,
}

pub fn models_directory() -> Result<PathBuf, ApiFailure> {
    if let Some(dir) = std::env::var_os("KAPLUMBA_MODELS_DIR") {
        return Ok(PathBuf::from(dir));
    }
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| ApiFailure::internal("HOME is not set; cannot locate ~/.kaplumba/models"))?;
    Ok(home.join(".kaplumba").join("models"))
}

fn model_display_name(path: &std::path::Path, fallback: &str) -> String {
    kaplumba_engine::config::load_quantization_config(&path.join("quantization_config.json"))
        .map(|quantization| quantization.display_label(fallback))
        .unwrap_or_else(|_| fallback.to_owned())
}

async fn list_models_v1(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<ModelCatalogResponse>, ApiFailure> {
    authorize(&headers, &state, false)?;
    let dir = models_directory()?;
    let mut models = Vec::new();
    if dir.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_dir() {
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if !name.starts_with('.') {
                            models.push(ModelCatalogItem {
                                id: name.to_string(),
                                name: model_display_name(&path, name),
                            });
                        }
                    }
                }
            }
        }
    }
    models.sort_by(|a, b| a.name.cmp(&b.name));
    let active_model = state.model_status().ok().map(|s| s.model_name);
    Ok(Json(ModelCatalogResponse {
        models,
        active_model,
    }))
}

async fn load_model_v1(
    State(state): State<ApiState>,
    headers: HeaderMap,
    Json(payload): Json<LoadModelPayload>,
) -> Result<Json<ModelLoadResponse>, ApiFailure> {
    authorize(&headers, &state, true)?;
    if state.external_backend {
        return Err(ApiFailure::new(
            StatusCode::CONFLICT,
            "external_model_fixed",
            "model switching is unavailable while using the configured external backend",
        ));
    }
    let raw_name = if !payload.model.trim().is_empty() {
        payload.model.trim()
    } else {
        payload.model_path.trim()
    };
    let model_name = raw_name;
    if model_name.is_empty()
        || model_name.contains('/')
        || model_name.contains('\\')
        || model_name.contains("..")
    {
        return Err(ApiFailure::new(
            StatusCode::BAD_REQUEST,
            "invalid_model_name",
            "invalid model name",
        ));
    }
    let dir = models_directory()?;
    let target_path = dir.join(model_name);
    if !target_path.is_dir() {
        return Err(ApiFailure::new(
            StatusCode::NOT_FOUND,
            "model_not_found",
            format!("model directory '{model_name}' does not exist"),
        ));
    }

    let Some(worker) = &state.run_worker else {
        return Err(ApiFailure::internal("model worker is not configured"));
    };

    let target_path_for_worker = target_path.clone();
    let swap_result = worker.swap(move || {
        let owner = crate::worker::KaplumbaModelOwner::load(&target_path_for_worker)?;
        let (executor, status) = owner.into_executor()?;
        Ok((Box::new(executor), status))
    });

    match swap_result {
        Ok(new_status) => {
            if let Ok(new_fp) = crate::worker::tokenizer_fingerprint(&target_path) {
                if let Ok(mut fp_guard) = state.tokenizer_fingerprint.write() {
                    *fp_guard = new_fp;
                }
            }
            if let Ok(mut model_guard) = state.model.write() {
                *model_guard = new_status.clone();
            }
            Ok(Json(ModelLoadResponse {
                model_name: new_status.model_name.clone(),
                model_fingerprint: new_status.model_fingerprint.clone(),
                state: new_status.state,
                context_limit: new_status.context_limit,
                top_k_limit: new_status.top_k_limit,
                active_run_id: new_status.active_run_id.clone(),
                status: "ready".to_string(),
                model: new_status.model_name.clone(),
                display_name: new_status.model_name.clone(),
                is_vision: false,
                is_lora: false,
                is_local_model: true,
            }))
        }
        Err(WorkerError::Busy) => Err(ApiFailure::new(
            StatusCode::CONFLICT,
            "model_busy",
            "model is busy with active generation",
        )),
        Err(WorkerError::Model(err)) => Err(ApiFailure::new(
            StatusCode::BAD_REQUEST,
            "load_failed",
            format!("failed to load model: {err}"),
        )),
        Err(err) => Err(ApiFailure::internal(format!("model swap failed: {err}"))),
    }
}

async fn unload_model_stub(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, ApiFailure> {
    authorize(&headers, &state, true)?;
    if state.external_backend {
        return Err(ApiFailure::new(
            StatusCode::CONFLICT,
            "external_model_fixed",
            "unloading is unavailable while using the configured external backend",
        ));
    }
    Ok(Json(serde_json::json!({ "status": "ok" })))
}

async fn api_fallback(axum::extract::Path(path): axum::extract::Path<String>) -> impl IntoResponse {
    if path.starts_with("chat/threads/") || path.starts_with("inference/chat-runs") {
        return (
            StatusCode::NOT_FOUND,
            [(header::CONTENT_TYPE, "application/json")],
            serde_json::json!({ "error": "not found" }).to_string(),
        );
    }
    let json = match path.as_str() {
        "chat/projects" => serde_json::json!({ "projects": [] }),
        "chat/agents-md" => serde_json::json!({ "text": "" }),
        "settings/pinned-models" => serde_json::json!({ "models": [], "pinned_models": [] }),
        "models" => serde_json::json!({ "models": [] }),
        "models/loras" => serde_json::json!({ "outputs_dir": "", "loras": [] }),
        "health" => serde_json::json!({ "status": "ok" }),
        "inference/chat/count_tokens" => serde_json::json!({ "input_tokens": 0 }),
        _ => serde_json::json!({}),
    };
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        json.to_string(),
    )
}

async fn list_chats(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<Vec<ChatRecord>>, ApiFailure> {
    authorize(&headers, &state, false)?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    store.list().map(Json).map_err(map_store_error)
}

async fn list_chat_summaries(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<Json<Vec<ChatSummary>>, ApiFailure> {
    authorize(&headers, &state, false)?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    store.list_summaries().map(Json).map_err(map_store_error)
}

async fn create_chat(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<ChatRecord>), ApiFailure> {
    authorize(&headers, &state, true)?;
    let model = state.model_status()?;
    if model.state != kaplumba_chat_protocol::ModelState::Ready {
        return Err(ApiFailure::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "wait for the model to finish loading before creating a chat",
        ));
    }
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let tokenizer_fingerprint = state
        .tokenizer_fingerprint
        .read()
        .map(|fp| fp.clone())
        .unwrap_or_default();
    let record = store
        .create(now_ms(), model.model_fingerprint, tokenizer_fingerprint)
        .map_err(map_store_error)?;
    Ok((StatusCode::CREATED, Json(record)))
}

async fn get_chat(
    State(state): State<ApiState>,
    Path(id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<ChatRecord>, ApiFailure> {
    authorize(&headers, &state, false)?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    store.get(&id).map(Json).map_err(map_store_error)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatPatch {
    expected_revision: u64,
    title: Option<String>,
    settings: Option<SamplingSettings>,
    system_prompt: Option<String>,
}

async fn patch_chat(
    State(state): State<ApiState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Result<Json<ChatPatch>, JsonRejection>,
) -> Result<Json<ChatRecord>, ApiFailure> {
    authorize(&headers, &state, true)?;
    let Json(patch) = payload.map_err(map_json_error)?;
    let model = state.model_status()?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let mut record = store.get(&id).map_err(map_store_error)?;
    if record.revision != patch.expected_revision {
        return Err(map_store_error(StoreError::Conflict {
            expected: patch.expected_revision,
            actual: record.revision,
        }));
    }
    if let Some(title) = patch.title {
        kaplumba_chat_protocol::validate_title(&title).map_err(|error| {
            ApiFailure::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_title",
                error.to_string(),
            )
        })?;
        record.title = title;
        record.title_is_user_set = true;
    }
    if let Some(settings) = patch.settings {
        settings
            .validate(model.top_k_limit, model.context_limit)
            .map_err(|error| {
                ApiFailure::new(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "invalid_settings",
                    error.to_string(),
                )
            })?;
        record.settings = settings;
    }
    if let Some(system_prompt) = patch.system_prompt {
        if record.system_prompt_locked {
            return Err(ApiFailure::new(
                StatusCode::CONFLICT,
                "system_prompt_locked",
                "system prompt is locked after the first message",
            ));
        }
        if system_prompt.len() > 16 * 1024 {
            return Err(ApiFailure::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "system_prompt_too_long",
                "system prompt exceeds 16384 bytes",
            ));
        }
        record.system_prompt = system_prompt;
    }
    store
        .update(
            record,
            patch.expected_revision,
            now_ms(),
            model.top_k_limit,
            model.context_limit,
        )
        .map(Json)
        .map_err(map_store_error)
}

async fn delete_chat(
    State(state): State<ApiState>,
    Path(id): Path<String>,
    headers: HeaderMap,
    payload: Result<Json<RevisionRequest>, JsonRejection>,
) -> Result<StatusCode, ApiFailure> {
    authorize(&headers, &state, true)?;
    let Json(request) = payload.map_err(map_json_error)?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let record = store.get(&id).map_err(map_store_error)?;
    if record
        .turns
        .iter()
        .any(|turn| matches!(turn.status, TurnStatus::Pending | TurnStatus::Running))
    {
        return Err(ApiFailure::new(
            StatusCode::CONFLICT,
            "run_active",
            "chat cannot be deleted while a run is active",
        ));
    }
    store
        .delete(&id, request.expected_revision)
        .map_err(map_store_error)?;
    Ok(StatusCode::NO_CONTENT)
}

enum Admission {
    New {
        revision: u64,
        assistant_message_id: String,
    },
    Existing {
        run_id: String,
        revision: u64,
        status: TurnStatus,
        end_reason: Option<String>,
        error: Option<String>,
    },
}

/// Persist the complete pending turn before the worker can observe it. The
/// store mutex serializes competing tabs across validation, commit and submit.
fn admit_and_submit(
    state: &ApiState,
    worker: &RunWorker,
    request: &RunRequest,
    run_id: &str,
) -> Result<
    (
        Option<crate::worker::RunHandle<WorkerEvent, RunSummary>>,
        Admission,
    ),
    ApiFailure,
> {
    let model = state.model_status()?;
    let payload =
        serde_json::to_string(request).map_err(|error| ApiFailure::internal(error.to_string()))?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let mut record = store.get(&request.chat_id).map_err(map_store_error)?;
    if let Some(turn) = record
        .turns
        .iter()
        .find(|turn| turn.request_id == request.request_id)
    {
        if turn.request_payload != payload {
            return Err(ApiFailure::new(
                StatusCode::CONFLICT,
                "request_id_conflict",
                "request ID was already used with a different payload",
            ));
        }
        return Ok((
            None,
            Admission::Existing {
                run_id: turn.run_id.clone(),
                revision: record.revision,
                status: turn.status,
                end_reason: turn.end_reason.clone(),
                error: None,
            },
        ));
    }
    if worker.is_busy() {
        return Err(worker_failure(WorkerError::Busy));
    }
    if record.revision != request.expected_revision {
        return Err(map_store_error(StoreError::Conflict {
            expected: request.expected_revision,
            actual: record.revision,
        }));
    }
    let active_tokenizer_fp = state
        .tokenizer_fingerprint
        .read()
        .map(|fp| fp.clone())
        .unwrap_or_default();
    if record.model_fingerprint != model.model_fingerprint
        || record.tokenizer_fingerprint != active_tokenizer_fp
    {
        return Err(ApiFailure::new(
            StatusCode::CONFLICT,
            "model_mismatch",
            "this chat was created with a different model or tokenizer; create a new chat to continue",
        ));
    }
    record
        .settings
        .validate(model.top_k_limit, model.context_limit)
        .map_err(|error| {
            ApiFailure::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "invalid_settings",
                error.to_string(),
            )
        })?;

    let previous = record.clone();
    let assistant_message_id = apply_run_action(&mut record, request)?;
    let resolved_seed = record
        .settings
        .seed
        .as_ref()
        .map(|seed| seed.to_string())
        .unwrap_or_else(|| {
            u64::from_le_bytes(Uuid::new_v4().as_bytes()[..8].try_into().unwrap()).to_string()
        });
    let user_message_id = record
        .turns
        .iter()
        .find(|turn| turn.assistant_message_id == assistant_message_id)
        .map(|turn| turn.user_message_id.clone())
        .ok_or_else(|| ApiFailure::internal("admitted turn has no user message"))?;
    let settings_snapshot = record.settings.clone();
    let turn = record
        .turns
        .iter_mut()
        .find(|turn| turn.assistant_message_id == assistant_message_id)
        .ok_or_else(|| ApiFailure::internal("admitted turn is missing"))?;
    turn.request_id = request.request_id.clone();
    turn.request_payload = payload;
    turn.run_id = run_id.to_owned();
    turn.user_message_id = user_message_id;
    turn.settings = settings_snapshot;
    turn.resolved_seed = resolved_seed.clone();
    turn.status = TurnStatus::Running;
    turn.error = None;
    let revision = record.revision.saturating_add(1);
    record.revision = revision;
    record.updated_at_ms = now_ms();
    record.system_prompt_locked = true;
    let work_request = EngineRunRequest {
        command: request.clone(),
        chat: record,
        assistant_message_id: assistant_message_id.clone(),
        resolved_seed: resolved_seed
            .parse()
            .map_err(|_| ApiFailure::internal("resolved seed is invalid"))?,
    };
    let work_request = worker.validate(work_request).map_err(|error| match error {
        WorkerError::InvalidRequest(message) => {
            ApiFailure::new(StatusCode::UNPROCESSABLE_ENTITY, "invalid_context", message)
        }
        other => worker_failure(other),
    })?;
    let record = work_request.chat.clone();
    store.checkpoint(&record).map_err(map_store_error)?;

    match worker.submit(work_request) {
        Ok(run) => Ok((
            Some(run),
            Admission::New {
                revision,
                assistant_message_id,
            },
        )),
        Err(error) => {
            store.checkpoint(&previous).map_err(map_store_error)?;
            Err(worker_failure(error))
        }
    }
}

fn apply_run_action(record: &mut ChatRecord, request: &RunRequest) -> Result<String, ApiFailure> {
    let find_message = |id: &str| record.messages.iter().position(|message| message.id == id);
    let (user_message_id, user_content, truncate_at, turn_truncate_at) = match request.action {
        RunAction::Send => {
            let user_id = Uuid::new_v4().to_string();
            let user_content = request.text.clone().unwrap_or_default();
            append_message(
                record,
                MessageRecord {
                    id: user_id.clone(),
                    role: Role::User,
                    content: user_content.clone(),
                    token_ids: Vec::new(),
                },
            );
            (
                user_id,
                user_content,
                record.messages.len() - 1,
                record.turns.len(),
            )
        }
        RunAction::EditAndResend => {
            let target = request.target_message_id.as_deref().unwrap_or_default();
            let index = find_message(target)
                .filter(|index| record.messages[*index].role == Role::User)
                .ok_or_else(|| {
                    ApiFailure::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_target",
                        "edit target must be a user message in this chat",
                    )
                })?;
            let turn_index = record
                .turns
                .iter()
                .position(|turn| turn.user_message_id == target)
                .ok_or_else(|| {
                    ApiFailure::new(
                        StatusCode::CONFLICT,
                        "turn_not_found",
                        "edit target has no saved turn",
                    )
                })?;
            if record
                .turns
                .iter()
                .any(|turn| matches!(turn.status, TurnStatus::Pending | TurnStatus::Running))
            {
                return Err(ApiFailure::new(
                    StatusCode::CONFLICT,
                    "run_active",
                    "chat has an active run",
                ));
            }
            let content = request.text.clone().unwrap_or_default();
            record.messages.truncate(index);
            record.turns.truncate(turn_index);
            if index == 0 && !record.title_is_user_set {
                record.title = "New chat".into();
            }
            let user_id = Uuid::new_v4().to_string();
            append_message(
                record,
                MessageRecord {
                    id: user_id.clone(),
                    role: Role::User,
                    content: content.clone(),
                    token_ids: Vec::new(),
                },
            );
            (user_id, content, index, turn_index)
        }
        RunAction::Regenerate => {
            let target = request.target_message_id.as_deref().unwrap_or_default();
            let assistant_index = find_message(target)
                .filter(|index| record.messages[*index].role == Role::Assistant)
                .ok_or_else(|| {
                    ApiFailure::new(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "invalid_target",
                        "regenerate target must be an assistant message in this chat",
                    )
                })?;
            let turn_index = record
                .turns
                .iter()
                .position(|turn| turn.assistant_message_id == target)
                .ok_or_else(|| {
                    ApiFailure::new(
                        StatusCode::CONFLICT,
                        "turn_not_found",
                        "assistant message has no saved turn",
                    )
                })?;
            if record
                .turns
                .iter()
                .any(|turn| matches!(turn.status, TurnStatus::Pending | TurnStatus::Running))
            {
                return Err(ApiFailure::new(
                    StatusCode::CONFLICT,
                    "run_active",
                    "chat has an active run",
                ));
            }
            let user_id = record.turns[turn_index].user_message_id.clone();
            let content = record
                .messages
                .iter()
                .find(|message| message.id == user_id)
                .map(|message| message.content.clone())
                .ok_or_else(|| ApiFailure::internal("turn user message is missing"))?;
            record.messages.truncate(assistant_index);
            record.turns.truncate(turn_index);
            (user_id, content, assistant_index, turn_index)
        }
    };
    let assistant_id = Uuid::new_v4().to_string();
    record.messages.push(MessageRecord {
        id: assistant_id.clone(),
        role: Role::Assistant,
        content: String::new(),
        token_ids: Vec::new(),
    });
    let turn = TurnRecord {
        request_id: String::new(),
        request_payload: String::new(),
        run_id: String::new(),
        user_message_id,
        assistant_message_id: assistant_id.clone(),
        settings: record.settings.clone(),
        resolved_seed: String::new(),
        status: TurnStatus::Pending,
        end_reason: None,
        error: None,
        last_stream_sequence: 0,
        ttft_ms: None,
        decode_tokens_per_second: None,
    };
    let _ = (user_content, truncate_at, turn_truncate_at);
    record.turns.push(turn);
    Ok(assistant_id)
}

fn worker_failure(error: WorkerError) -> ApiFailure {
    let status = match error {
        WorkerError::Busy | WorkerError::Loading => StatusCode::CONFLICT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    };
    ApiFailure::new(status, "run_rejected", error.to_string())
}

async fn stream(
    State(state): State<ApiState>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Result<Response, ApiFailure> {
    authorize(&headers, &state, true)?;
    let worker = state.run_worker.clone().ok_or_else(|| {
        ApiFailure::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "model_unavailable",
            "model worker is not ready",
        )
    })?;
    Ok(upgrade
        .max_message_size(MAX_REQUEST_BYTES)
        .max_frame_size(MAX_REQUEST_BYTES)
        .on_upgrade(move |socket| websocket_session(socket, worker, state)))
}

async fn websocket_session(mut socket: WebSocket, worker: Arc<RunWorker>, state: ApiState) {
    let first = tokio::time::timeout(HEARTBEAT_TIMEOUT, socket.recv()).await;
    let request = match first {
        Ok(Some(Ok(Message::Text(text)))) => match serde_json::from_str::<StreamCommand>(&text) {
            Ok(StreamCommand::Start { request }) => request,
            Ok(_) => {
                send_stream_error(
                    &mut socket,
                    StatusCode::BAD_REQUEST,
                    "start_required",
                    "first message must start a run",
                )
                .await;
                return;
            }
            Err(error) => {
                send_stream_error(
                    &mut socket,
                    StatusCode::BAD_REQUEST,
                    "invalid_command",
                    &error.to_string(),
                )
                .await;
                return;
            }
        },
        Ok(Some(Ok(Message::Close(_)))) | Ok(None) => return,
        Ok(Some(Ok(_))) => {
            send_stream_error(
                &mut socket,
                StatusCode::BAD_REQUEST,
                "start_required",
                "first message must be JSON text",
            )
            .await;
            return;
        }
        Ok(Some(Err(_))) | Err(_) => return,
    };
    if let Err(error) = request.validate() {
        send_stream_error(
            &mut socket,
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_run",
            &error.to_string(),
        )
        .await;
        return;
    }
    let run_id = Uuid::new_v4().to_string();
    let (run, admission) = match admit_and_submit(&state, &worker, &request, &run_id) {
        Ok(result) => result,
        Err(error) => {
            send_stream_error(&mut socket, error.status, error.code, &error.message).await;
            return;
        }
    };
    if let Admission::Existing {
        run_id: existing_run_id,
        status,
        end_reason,
        error,
        revision,
    } = admission
    {
        if matches!(status, TurnStatus::Pending | TurnStatus::Running) {
            send_stream_error(
                &mut socket,
                StatusCode::CONFLICT,
                "run_in_progress",
                "this request is already running; reload the saved chat for its latest checkpoint",
            )
            .await;
            return;
        }
        let accepted = StreamEvent::Accepted {
            request_id: request.request_id,
            run_id: existing_run_id.clone(),
            revision,
        };
        let _ = send_event(&mut socket, &accepted).await;
        let terminal = StreamEvent::Terminal {
            run_id: existing_run_id,
            revision,
            status,
            end_reason,
            error,
        };
        let _ = send_event(&mut socket, &terminal).await;
        return;
    }
    let Admission::New {
        revision,
        assistant_message_id,
    } = admission
    else {
        unreachable!();
    };
    let run = run.expect("new admission submits a worker run");
    let control = run.control();
    let run_handle = run;
    let (events_tx, mut events_rx) = tokio::sync::mpsc::channel(STREAM_QUEUE_CAPACITY);
    let run_id_for_bridge = run_id.clone();
    let bridge_control = control.clone();
    let bridge = tokio::task::spawn_blocking(move || {
        bridge_worker_run(
            run_handle,
            run_id_for_bridge,
            revision,
            events_tx,
            bridge_control,
        )
    });
    let accepted = StreamEvent::Accepted {
        request_id: request.request_id.clone(),
        run_id: run_id.clone(),
        revision,
    };
    if send_event(&mut socket, &accepted).await.is_err() {
        control.cancel();
        let mut checkpoint_text = String::new();
        drain_cancelled_run(
            &mut events_rx,
            &state,
            &request.chat_id,
            &request.request_id,
            &assistant_message_id,
            &mut checkpoint_text,
        )
        .await;
        let _ = bridge.await;
        return;
    }

    let (mut sink, mut source) = socket.split();
    let mut last_pong = tokio::time::Instant::now();
    let mut heartbeat = tokio::time::interval(HEARTBEAT_INTERVAL);
    heartbeat.tick().await;
    let flush = tokio::time::sleep(STREAM_BATCH_INTERVAL);
    tokio::pin!(flush);
    let mut pending_text = String::new();
    let mut pending_first_sequence = None;
    let mut pending_last_sequence = 0u64;
    let mut pending_bytes = 0usize;
    let mut expected_sequence = 0u64;
    let mut checkpoint_text = String::new();
    let mut checkpoint_sequence = 0u64;
    let mut checkpoint_error = None;
    let mut ttft_ms = None;
    let mut decode_tokens_per_second = None;
    let mut checkpoint_tick = tokio::time::interval(std::time::Duration::from_millis(500));
    checkpoint_tick.tick().await;
    let mut terminal_persisted = false;

    loop {
        tokio::select! {
            Some(event) = events_rx.recv() => {
                match event {
                    StreamEvent::Delta { sequence_start, sequence_end, text, .. } => {
                        if sequence_start != expected_sequence || sequence_end < sequence_start {
                            control.cancel();
                            continue;
                        }
                        expected_sequence = sequence_end.saturating_add(1);
                        checkpoint_sequence = sequence_end;
                        checkpoint_text.push_str(&text);
                        pending_first_sequence.get_or_insert(sequence_start);
                        pending_last_sequence = sequence_end;
                        pending_bytes = pending_bytes.saturating_add(text.len());
                        if pending_bytes > MAX_STREAM_BUFFER_BYTES {
                            control.cancel();
                            pending_text.clear();
                            pending_first_sequence = None;
                            pending_bytes = 0;
                            continue;
                        }
                        pending_text.push_str(&text);
                        if pending_text.len() >= MAX_DELTA_BYTES {
                            let message = batched_delta(&run_id, &mut pending_text, &mut pending_first_sequence, &mut pending_last_sequence);
                            pending_bytes = 0;
                            if !send_ws_message(&mut sink, Message::Text(serde_json::to_string(&message).unwrap_or_default().into())).await {
                                control.cancel();
                                break;
                            }
                            flush.as_mut().reset(tokio::time::Instant::now() + STREAM_BATCH_INTERVAL);
                        }
                    }
                    StreamEvent::Terminal { run_id: terminal_run_id, revision: _, status, end_reason, error } => {
                        if !pending_text.is_empty() {
                            let message = batched_delta(&run_id, &mut pending_text, &mut pending_first_sequence, &mut pending_last_sequence);
                            let _ = send_ws_message(&mut sink, Message::Text(serde_json::to_string(&message).unwrap_or_default().into())).await;
                        }
                        let (status, end_reason, error) = if let Some(message) = checkpoint_error.take() {
                            (TurnStatus::Failed, Some("persistence_error".into()), Some(message))
                        } else { (status, end_reason, error) };
                        let (status, end_reason, error, terminal_revision) = match persist_run_update(
                            &state, &request.chat_id, &request.request_id, &assistant_message_id,
                            &mut checkpoint_text, checkpoint_sequence, status, end_reason.clone(),
                            error.clone(), ttft_ms, decode_tokens_per_second,
                        ) {
                            Ok(revision) => (status, end_reason, error, revision),
                            Err(persist_error) => {
                                control.cancel();
                                (TurnStatus::Failed, Some("persistence_error".into()), Some(persist_error.message), request.expected_revision)
                            }
                        };
                        let terminal = StreamEvent::Terminal {
                            run_id: terminal_run_id,
                            revision: terminal_revision,
                            status,
                            end_reason,
                            error,
                        };
                        let _ = send_ws_message(&mut sink, Message::Text(serde_json::to_string(&terminal).unwrap_or_default().into())).await;
                        terminal_persisted = true;
                        break;
                    }
                    StreamEvent::Stats { ttft_ms: current_ttft, decode_tokens_per_second: current_decode, .. } => {
                        ttft_ms = current_ttft;
                        decode_tokens_per_second = current_decode;
                        if !pending_text.is_empty() {
                            let message = batched_delta(&run_id, &mut pending_text, &mut pending_first_sequence, &mut pending_last_sequence);
                            pending_bytes = 0;
                            if !send_ws_message(&mut sink, Message::Text(serde_json::to_string(&message).unwrap_or_default().into())).await {
                                control.cancel();
                                break;
                            }
                            flush.as_mut().reset(tokio::time::Instant::now() + STREAM_BATCH_INTERVAL);
                        }
                        if !send_ws_message(&mut sink, Message::Text(serde_json::to_string(&event).unwrap_or_default().into())).await {
                            control.cancel();
                            break;
                        }
                    }
                    StreamEvent::TokenCheckpoint {
                        user_token_ids,
                        assistant_token_ids,
                        ..
                    } => {
                        if let Err(error) = persist_token_ids(
                            &state,
                            &request.chat_id,
                            &request.request_id,
                            &assistant_message_id,
                            user_token_ids,
                            assistant_token_ids,
                        ) {
                            checkpoint_error = Some(error.message);
                            control.cancel();
                        }
                    }
                    other => {
                        if !send_ws_message(
                            &mut sink,
                            Message::Text(serde_json::to_string(&other).unwrap_or_default().into()),
                        )
                        .await
                        {
                            control.cancel();
                            break;
                        }
                    }
                }
            }
            incoming = source.next() => {
                match incoming {
                    Some(Ok(Message::Pong(_))) => last_pong = tokio::time::Instant::now(),
                    Some(Ok(Message::Ping(data))) => {
                        if !send_ws_message(&mut sink, Message::Pong(data)).await {
                            control.cancel();
                            break;
                        }
                    }
                    Some(Ok(Message::Text(text))) => {
                        match serde_json::from_str::<StreamCommand>(&text) {
                            Ok(StreamCommand::Cancel { run_id: target }) if target == run_id => control.cancel(),
                            Ok(StreamCommand::Heartbeat { nonce }) => {
                                last_pong = tokio::time::Instant::now();
                                let ack = StreamEvent::Heartbeat { nonce };
                                if !send_ws_message(&mut sink, Message::Text(serde_json::to_string(&ack).unwrap_or_default().into())).await {
                                    control.cancel();
                                    break;
                                }
                            }
                            _ => {
                                control.cancel();
                                let _ = send_ws_message(&mut sink, Message::Text(serde_json::json!({"code":"invalid_stream_command","message":"only matching cancel or heartbeat is allowed after start"}).to_string().into())).await;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                        control.cancel();
                        break;
                    }
                    Some(Ok(_)) => {}
                }
            }
            _ = &mut flush, if !pending_text.is_empty() => {
                let message = batched_delta(&run_id, &mut pending_text, &mut pending_first_sequence, &mut pending_last_sequence);
                pending_bytes = 0;
                if !send_ws_message(&mut sink, Message::Text(serde_json::to_string(&message).unwrap_or_default().into())).await {
                    control.cancel();
                    break;
                }
                flush.as_mut().reset(tokio::time::Instant::now() + STREAM_BATCH_INTERVAL);
            }
            _ = checkpoint_tick.tick(), if !checkpoint_text.is_empty() && checkpoint_error.is_none() => {
                if let Err(error) = persist_run_update(
                    &state, &request.chat_id, &request.request_id, &assistant_message_id,
                    &mut checkpoint_text, checkpoint_sequence, TurnStatus::Running, None, None,
                    ttft_ms, decode_tokens_per_second,
                ) {
                    checkpoint_error = Some(error.message.clone());
                    control.cancel();
                }
            }
            _ = heartbeat.tick() => {
                if heartbeat_expired(tokio::time::Instant::now(), last_pong) {
                    control.cancel();
                    break;
                }
                if !send_ws_message(&mut sink, Message::Ping(Vec::new().into())).await {
                    control.cancel();
                    break;
                }
            }
        }
    }
    drop(sink);
    if !terminal_persisted {
        control.cancel();
        drain_cancelled_run(
            &mut events_rx,
            &state,
            &request.chat_id,
            &request.request_id,
            &assistant_message_id,
            &mut checkpoint_text,
        )
        .await;
    }
    drop(events_rx);
    let _ = bridge.await;
}

async fn drain_cancelled_run(
    events: &mut tokio::sync::mpsc::Receiver<StreamEvent>,
    state: &ApiState,
    chat_id: &str,
    request_id: &str,
    assistant_message_id: &str,
    checkpoint_text: &mut String,
) {
    let mut last_sequence = 0;
    let mut ttft_ms = None;
    let mut decode_tokens_per_second = None;
    while let Some(event) = events.recv().await {
        match event {
            StreamEvent::Delta {
                sequence_end, text, ..
            } => {
                last_sequence = sequence_end;
                checkpoint_text.push_str(&text);
            }
            StreamEvent::Stats {
                ttft_ms: current_ttft,
                decode_tokens_per_second: current_decode,
                ..
            } => {
                ttft_ms = current_ttft;
                decode_tokens_per_second = current_decode;
            }
            StreamEvent::TokenCheckpoint {
                user_token_ids,
                assistant_token_ids,
                ..
            } => {
                let _ = persist_token_ids(
                    state,
                    chat_id,
                    request_id,
                    assistant_message_id,
                    user_token_ids,
                    assistant_token_ids,
                );
            }
            StreamEvent::Terminal {
                status,
                end_reason,
                error,
                ..
            } => {
                let _ = persist_run_update(
                    state,
                    chat_id,
                    request_id,
                    assistant_message_id,
                    checkpoint_text,
                    last_sequence,
                    status,
                    end_reason,
                    error,
                    ttft_ms,
                    decode_tokens_per_second,
                );
                return;
            }
            _ => {}
        }
    }
}

fn heartbeat_expired(now: tokio::time::Instant, last_pong: tokio::time::Instant) -> bool {
    now.saturating_duration_since(last_pong) >= HEARTBEAT_TIMEOUT
}

fn persist_run_update(
    state: &ApiState,
    chat_id: &str,
    request_id: &str,
    assistant_message_id: &str,
    text: &mut String,
    last_sequence: u64,
    status: TurnStatus,
    end_reason: Option<String>,
    error: Option<String>,
    ttft_ms: Option<f64>,
    decode_tokens_per_second: Option<f64>,
) -> Result<u64, ApiFailure> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let mut record = store.get(chat_id).map_err(map_store_error)?;
    let assistant = record
        .messages
        .iter_mut()
        .find(|message| message.id == assistant_message_id)
        .ok_or_else(|| ApiFailure::internal("persisted assistant message is missing"))?;
    assistant.content.push_str(text);
    let turn = record
        .turns
        .iter_mut()
        .find(|turn| turn.request_id == request_id)
        .ok_or_else(|| ApiFailure::internal("persisted run turn is missing"))?;
    turn.last_stream_sequence = last_sequence;
    turn.status = status;
    if end_reason.is_some() {
        turn.end_reason = end_reason;
    }
    turn.error = error;
    turn.ttft_ms = ttft_ms.or(turn.ttft_ms);
    turn.decode_tokens_per_second = decode_tokens_per_second.or(turn.decode_tokens_per_second);
    record.revision = record
        .revision
        .checked_add(1)
        .ok_or_else(|| ApiFailure::internal("chat revision exhausted"))?;
    record.updated_at_ms = now_ms();
    let revision = record.revision;
    store.checkpoint(&record).map_err(map_store_error)?;
    text.clear();
    Ok(revision)
}

fn persist_token_ids(
    state: &ApiState,
    chat_id: &str,
    request_id: &str,
    assistant_message_id: &str,
    user_token_ids: Vec<u32>,
    assistant_token_ids: Vec<u32>,
) -> Result<(), ApiFailure> {
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let mut record = store.get(chat_id).map_err(map_store_error)?;
    let user_message_id = record
        .turns
        .iter()
        .find(|turn| turn.request_id == request_id)
        .map(|turn| turn.user_message_id.clone())
        .ok_or_else(|| ApiFailure::internal("persisted run turn is missing"))?;
    let user = record
        .messages
        .iter_mut()
        .find(|message| message.id == user_message_id)
        .ok_or_else(|| ApiFailure::internal("persisted user message is missing"))?;
    user.token_ids = user_token_ids;
    let assistant = record
        .messages
        .iter_mut()
        .find(|message| message.id == assistant_message_id)
        .ok_or_else(|| ApiFailure::internal("persisted assistant message is missing"))?;
    assistant.token_ids = assistant_token_ids;
    record.revision = record
        .revision
        .checked_add(1)
        .ok_or_else(|| ApiFailure::internal("chat revision exhausted"))?;
    record.updated_at_ms = now_ms();
    store.checkpoint(&record).map_err(map_store_error)
}

fn batched_delta(
    run_id: &str,
    text: &mut String,
    first_sequence: &mut Option<u64>,
    last_sequence: &mut u64,
) -> StreamEvent {
    let event = StreamEvent::Delta {
        run_id: run_id.to_owned(),
        sequence_start: first_sequence.take().unwrap_or(*last_sequence),
        sequence_end: *last_sequence,
        text: std::mem::take(text),
    };
    *last_sequence = 0;
    event
}

fn bridge_worker_run(
    run: RunHandle<WorkerEvent, RunSummary>,
    run_id: String,
    revision: u64,
    events: tokio::sync::mpsc::Sender<StreamEvent>,
    control: RunControl,
) {
    let mut expected_sequence = 0u64;
    let mut stream_error = None;
    loop {
        match run.recv_event() {
            Ok(WorkerEvent::Delta { sequence, text }) => {
                if sequence != expected_sequence {
                    stream_error = Some(format!(
                        "expected stream sequence {expected_sequence}, got {sequence}"
                    ));
                    control.cancel();
                    break;
                }
                if text.len() > MAX_DELTA_BYTES {
                    stream_error = Some(format!("delta exceeded {MAX_DELTA_BYTES} bytes"));
                    control.cancel();
                    break;
                }
                expected_sequence = expected_sequence.saturating_add(1);
                let event = StreamEvent::Delta {
                    run_id: run_id.clone(),
                    sequence_start: sequence,
                    sequence_end: sequence,
                    text,
                };
                if events.blocking_send(event).is_err() {
                    control.cancel();
                    break;
                }
            }
            Ok(WorkerEvent::Stats {
                ttft_ms,
                decode_tokens_per_second,
            }) => {
                let event = StreamEvent::Stats {
                    run_id: run_id.clone(),
                    ttft_ms,
                    decode_tokens_per_second,
                };
                if events.blocking_send(event).is_err() {
                    control.cancel();
                    break;
                }
            }
            Ok(WorkerEvent::FinalTokens {
                user_token_ids,
                assistant_token_ids,
            }) => {
                if events
                    .blocking_send(StreamEvent::TokenCheckpoint {
                        run_id: run_id.clone(),
                        user_token_ids,
                        assistant_token_ids,
                    })
                    .is_err()
                {
                    control.cancel();
                    break;
                }
            }
            Err(_) => break,
        }
    }
    let terminal = match run.finish() {
        Ok(summary) if stream_error.is_none() => StreamEvent::Terminal {
            run_id,
            revision: summary.revision.max(revision),
            status: summary.status,
            end_reason: summary.end_reason,
            error: summary.error,
        },
        Ok(summary) => StreamEvent::Terminal {
            run_id,
            revision: summary.revision.max(revision),
            status: TurnStatus::Failed,
            end_reason: Some("stream_protocol_error".into()),
            error: stream_error,
        },
        Err(error) => {
            let (status, reason, message) = match error {
                WorkerError::Cancelled => (TurnStatus::Stopped, "stopped", None),
                WorkerError::SlowConsumer => {
                    (TurnStatus::Failed, "slow_consumer", Some(error.to_string()))
                }
                WorkerError::Model(message) => (TurnStatus::Failed, "model_error", Some(message)),
                other => (TurnStatus::Failed, "worker_error", Some(other.to_string())),
            };
            StreamEvent::Terminal {
                run_id,
                revision,
                status,
                end_reason: Some(reason.into()),
                error: stream_error.or(message),
            }
        }
    };
    let _ = events.blocking_send(terminal);
}

async fn send_event(socket: &mut WebSocket, event: &StreamEvent) -> Result<(), ()> {
    let text = serde_json::to_string(event).map_err(|_| ())?;
    if send_ws_message(socket, Message::Text(text.into())).await {
        Ok(())
    } else {
        Err(())
    }
}

async fn send_ws_message<S>(sink: &mut S, message: Message) -> bool
where
    S: Sink<Message> + Unpin,
{
    matches!(
        tokio::time::timeout(HEARTBEAT_TIMEOUT, sink.send(message)).await,
        Ok(Ok(()))
    )
}

async fn send_stream_error(socket: &mut WebSocket, status: StatusCode, code: &str, message: &str) {
    let body = ApiError {
        code: code.into(),
        message: message.into(),
        request_id: None,
        details: Some(serde_json::json!({ "status": status.as_u16() })),
    };
    if let Ok(text) = serde_json::to_string(&body) {
        let _ = send_ws_message(socket, Message::Text(text.into())).await;
    }
    let _ = send_ws_message(socket, Message::Close(None)).await;
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RevisionRequest {
    expected_revision: u64,
}

fn map_store_error(error: StoreError) -> ApiFailure {
    match error {
        StoreError::NotFound(id) => ApiFailure::new(
            StatusCode::NOT_FOUND,
            "not_found",
            format!("chat {id} was not found"),
        ),
        StoreError::Conflict { expected, actual } => ApiFailure::new(
            StatusCode::CONFLICT,
            "revision_conflict",
            format!("chat revision conflict: expected {expected}, found {actual}"),
        ),
        StoreError::AlreadyInUse => {
            ApiFailure::new(StatusCode::CONFLICT, "store_busy", error.to_string())
        }
        StoreError::Invalid(_) => ApiFailure::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_chat",
            error.to_string(),
        ),
        StoreError::Io(_) | StoreError::Json(_) => ApiFailure::internal(error.to_string()),
    }
}

fn map_json_error(error: JsonRejection) -> ApiFailure {
    let status = error.status();
    let (status, code) = if status == StatusCode::PAYLOAD_TOO_LARGE {
        (StatusCode::PAYLOAD_TOO_LARGE, "request_too_large")
    } else {
        (StatusCode::BAD_REQUEST, "invalid_json")
    };
    ApiFailure::new(status, code, error.body_text())
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|time| time.as_millis().min(u64::MAX as u128) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{EngineExecutor, WorkerError};
    use axum::body::to_bytes;
    use axum::http::{Request, header};
    use kaplumba_chat_protocol::{DEFAULT_TOP_K, ModelState};
    use kaplumba_chat_protocol::{RunAction, WorkerEvent};
    use std::sync::atomic::AtomicBool;
    use tempfile::TempDir;
    use tokio_tungstenite::tungstenite::Message as ClientMessage;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;
    use tokio_tungstenite::{connect_async, tungstenite::http::HeaderValue as WsHeaderValue};
    use tower::ServiceExt;

    fn state(root: &TempDir, port: u16) -> ApiState {
        let store = ChatStore::open(root.path()).unwrap();
        ApiState::new(
            store,
            ModelStatus {
                model_name: "fixture".into(),
                model_fingerprint: "fingerprint-model".into(),
                state: ModelState::Ready,
                context_limit: 8192,
                top_k_limit: DEFAULT_TOP_K,
                active_run_id: None,
            },
            "fingerprint-tokenizer".into(),
            port,
        )
    }

    #[test]
    fn catalog_display_name_uses_exl3_metadata_and_falls_back_for_unknown_models() {
        let root = TempDir::new().unwrap();
        let model = root.path().join("Gxma-4-bit-split");
        std::fs::create_dir(&model).unwrap();
        std::fs::write(
            model.join("quantization_config.json"),
            serde_json::json!({
                "quant_method": "exl3",
                "version": "1",
                "bits": 4,
                "head_bits": 8,
                "calibration": {"rows": 1, "cols": 1},
                "out_scales": "never",
                "codebook": "mcg"
            })
            .to_string(),
        )
        .unwrap();
        assert_eq!(
            model_display_name(&model, "Gxma-4-bit-split"),
            "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major"
        );
        let other = root.path().join("unquantized");
        std::fs::create_dir(&other).unwrap();
        assert_eq!(model_display_name(&other, "unquantized"), "unquantized");
    }

    #[test]
    fn exl3_labels_keep_existing_catalog_and_load_response_schemas() {
        let catalog = serde_json::to_value(ModelCatalogResponse {
            models: vec![ModelCatalogItem {
                id: "Gxma-4-bit-split".into(),
                name: "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major".into(),
            }],
            active_model: Some("Gxma-4-bit-split".into()),
        })
        .unwrap();
        assert_eq!(
            catalog["models"][0]["name"],
            "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major"
        );
        assert_eq!(
            catalog
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["active_model", "models"]
        );
        assert_eq!(
            catalog["models"][0]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["id", "name"]
        );

        let response = serde_json::to_value(ModelLoadResponse {
            model_name: "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major".into(),
            model_fingerprint: "fingerprint".into(),
            state: ModelState::Ready,
            context_limit: 16384,
            top_k_limit: DEFAULT_TOP_K,
            active_run_id: None,
            status: "ready".into(),
            model: "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major".into(),
            display_name: "Gxma-4-bit-split · EXL3 4/8 bpw · MCG · row-major".into(),
            is_vision: false,
            is_lora: false,
            is_local_model: true,
        })
        .unwrap();
        assert_eq!(
            response
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "active_run_id",
                "context_limit",
                "display_name",
                "is_local_model",
                "is_lora",
                "is_vision",
                "model",
                "model_fingerprint",
                "model_name",
                "state",
                "status",
                "top_k_limit"
            ]
        );
    }

    fn request(method: &str, uri: &str, port: u16) -> Request<Body> {
        Request::builder()
            .method(method)
            .uri(uri)
            .header(header::HOST, format!("127.0.0.1:{port}"))
            .body(Body::empty())
            .unwrap()
    }

    fn same_origin(mut req: Request<Body>, port: u16, cookie: Option<&str>) -> Request<Body> {
        req.headers_mut().insert(
            header::ORIGIN,
            HeaderValue::from_str(&format!("http://127.0.0.1:{port}")).unwrap(),
        );
        if let Some(cookie) = cookie {
            req.headers_mut()
                .insert(header::COOKIE, HeaderValue::from_str(cookie).unwrap());
        }
        req
    }

    async fn establish_session(app: Router, port: u16) -> (Router, String) {
        let response = app
            .clone()
            .oneshot(request("GET", "/api/v1/session", port))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let cookie = response.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .to_owned();
        (app, cookie)
    }

    #[tokio::test]
    async fn session_cookie_is_http_only_strict_and_mutations_require_it() {
        let root = TempDir::new().unwrap();
        let app = router(state(&root, 34123));
        let (app, cookie) = establish_session(app, 34123).await;
        let session = app
            .clone()
            .oneshot(request("GET", "/api/v1/session", 34123))
            .await
            .unwrap();
        let set_cookie = session.headers()[header::SET_COOKIE].to_str().unwrap();
        assert!(set_cookie.contains("HttpOnly"));
        assert!(set_cookie.contains("SameSite=Strict"));

        let create = same_origin(request("POST", "/api/v1/chats", 34123), 34123, None);
        assert_eq!(
            app.clone().oneshot(create).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
        let create = same_origin(
            request("POST", "/api/v1/chats", 34123),
            34123,
            Some(&cookie),
        );
        assert_eq!(
            app.clone().oneshot(create).await.unwrap().status(),
            StatusCode::CREATED
        );
        let wrong_cookie = same_origin(
            request("POST", "/api/v1/chats", 34123),
            34123,
            Some("kaplumba_session=wrong"),
        );
        assert_eq!(
            app.oneshot(wrong_cookie).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
    }

    #[tokio::test]
    async fn rejects_foreign_host_origin_and_missing_mutation_origin() {
        let root = TempDir::new().unwrap();
        let app = router(state(&root, 34124));
        let foreign_host = Request::builder()
            .uri("/api/v1/status")
            .header(header::HOST, "attacker.invalid:34124")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(foreign_host).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
        let foreign_origin = Request::builder()
            .uri("/api/v1/status")
            .header(header::HOST, "127.0.0.1:34124")
            .header(header::ORIGIN, "http://attacker.invalid")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(foreign_origin).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
        let missing_origin = request("POST", "/api/v1/chats", 34124);
        assert_eq!(
            app.oneshot(missing_origin).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
    }

    #[tokio::test]
    async fn crud_uses_revisions_and_rejects_invalid_settings_and_locked_prompt() {
        let root = TempDir::new().unwrap();
        let api_state = state(&root, 34125);
        let app = router(api_state.clone());
        let (app, cookie) = establish_session(app, 34125).await;
        let create = same_origin(
            request("POST", "/api/v1/chats", 34125),
            34125,
            Some(&cookie),
        );
        let response = app.clone().oneshot(create).await.unwrap();
        let record: ChatRecord =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(record.revision, 1);

        let mut req = request("PATCH", &format!("/api/v1/chats/{}", record.id), 34125);
        *req.body_mut() = Body::from(serde_json::json!({
            "expected_revision": 1,
            "title": "Revised",
            "settings": { "temperature": 1.2, "top_p": 0.8, "top_k": 64, "min_p": 0.1,
                          "repetition_penalty": 1.1, "max_new_tokens": 100, "seed": "18446744073709551615" },
            "system_prompt": "Be concise"
        }).to_string());
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let req = same_origin(req, 34125, Some(&cookie));
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let updated: ChatRecord =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(updated.revision, 2);
        assert_eq!(updated.title, "Revised");
        assert_eq!(updated.system_prompt, "Be concise");
        assert_eq!(
            updated.settings.seed.as_deref(),
            Some("18446744073709551615")
        );

        let mut stale = request("PATCH", &format!("/api/v1/chats/{}", record.id), 34125);
        *stale.body_mut() = Body::from(r#"{"expected_revision":1,"title":"Stale"}"#);
        stale.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        stale = same_origin(stale, 34125, Some(&cookie));
        assert_eq!(
            app.clone().oneshot(stale).await.unwrap().status(),
            StatusCode::CONFLICT
        );

        let mut lock = request("PATCH", &format!("/api/v1/chats/{}", record.id), 34125);
        *lock.body_mut() = Body::from(
            serde_json::json!({
                "expected_revision": 3, "system_prompt": "Change"
            })
            .to_string(),
        );
        lock.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        lock = same_origin(lock, 34125, Some(&cookie));
        // Simulate the persisted state after the first accepted user message.
        let store = api_state.store.lock().unwrap();
        let mut locked_record = store.get(&record.id).unwrap();
        locked_record.system_prompt_locked = true;
        store.update(locked_record, 2, now_ms(), 64, 8192).unwrap();
        drop(store);
        assert_eq!(
            app.clone().oneshot(lock).await.unwrap().status(),
            StatusCode::CONFLICT
        );

        let mut invalid = request("PATCH", &format!("/api/v1/chats/{}", record.id), 34125);
        *invalid.body_mut() = Body::from(
            r#"{"expected_revision":3,"settings":{"temperature":1.0,"top_p":0.9,"top_k":0,"min_p":0.0,"repetition_penalty":1.0,"max_new_tokens":100,"seed":null}}"#,
        );
        invalid.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        invalid = same_origin(invalid, 34125, Some(&cookie));
        assert_eq!(
            app.oneshot(invalid).await.unwrap().status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }

    #[tokio::test]
    async fn list_delete_and_unknown_chat_routes_preserve_store_semantics() {
        let root = TempDir::new().unwrap();
        let app = router(state(&root, 34126));
        let (app, cookie) = establish_session(app, 34126).await;
        let create = same_origin(
            request("POST", "/api/v1/chats", 34126),
            34126,
            Some(&cookie),
        );
        let response = app.clone().oneshot(create).await.unwrap();
        let chat: ChatRecord =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();

        let response = app
            .clone()
            .oneshot(request("GET", "/api/v1/chats", 34126))
            .await
            .unwrap();
        let chats: Vec<ChatRecord> =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].id, chat.id);

        let response = app
            .clone()
            .oneshot(request("GET", "/api/v1/chat-summaries", 34126))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let summaries: Vec<ChatSummary> =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].id, chat.id);

        let mut delete = request("DELETE", &format!("/api/v1/chats/{}", chat.id), 34126);
        *delete.body_mut() = Body::from(r#"{"expected_revision":1}"#);
        delete.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        delete = same_origin(delete, 34126, Some(&cookie));
        assert_eq!(
            app.clone().oneshot(delete).await.unwrap().status(),
            StatusCode::NO_CONTENT
        );
        let response = app
            .oneshot(request("GET", &format!("/api/v1/chats/{}", chat.id), 34126))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn malformed_and_oversized_json_return_the_error_envelope() {
        let root = TempDir::new().unwrap();
        let app = router(state(&root, 34127));
        let (app, cookie) = establish_session(app, 34127).await;
        let chat_id = "00000000-0000-0000-0000-000000000000";
        let mut malformed = request("PATCH", &format!("/api/v1/chats/{chat_id}"), 34127);
        *malformed.body_mut() = Body::from("{broken");
        malformed.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        malformed = same_origin(malformed, 34127, Some(&cookie));
        let response = app.clone().oneshot(malformed).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let error: ApiError =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(error.code, "invalid_json");

        let mut oversized = request("PATCH", &format!("/api/v1/chats/{chat_id}"), 34127);
        *oversized.body_mut() = Body::from(format!(
            "{{\"expected_revision\":1,\"title\":\"{}\"}}",
            "x".repeat(MAX_REQUEST_BYTES)
        ));
        oversized.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        oversized = same_origin(oversized, 34127, Some(&cookie));
        let response = app.oneshot(oversized).await.unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let error: ApiError =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(error.code, "request_too_large");
    }

    #[derive(Clone, Copy)]
    enum FakeMode {
        Normal,
        WaitForCancel,
        BadSequence,
        SlowCheckpoint,
        RejectValidation,
    }

    struct FakeRunExecutor(FakeMode);

    impl EngineExecutor<EngineRunRequest, WorkerEvent, RunSummary> for FakeRunExecutor {
        fn validate(&mut self, request: &mut EngineRunRequest) -> Result<(), WorkerError> {
            if matches!(self.0, FakeMode::RejectValidation) {
                return Err(WorkerError::InvalidRequest(
                    "prompt plus output exceeds the model context".into(),
                ));
            }
            if request.chat.messages.len() >= 2 {
                let user = request.chat.messages.len() - 2;
                request.chat.messages[user].token_ids = vec![11, 12, 13];
            }
            Ok(())
        }

        fn execute(
            &mut self,
            request: EngineRunRequest,
            cancelled: &AtomicBool,
            emit: &mut dyn FnMut(WorkerEvent) -> Result<(), WorkerError>,
        ) -> Result<RunSummary, WorkerError> {
            match self.0 {
                FakeMode::Normal => {
                    emit(WorkerEvent::Delta {
                        sequence: 0,
                        text: "hello".into(),
                    })?;
                    emit(WorkerEvent::Delta {
                        sequence: 1,
                        text: " world".into(),
                    })?;
                    emit(WorkerEvent::Stats {
                        ttft_ms: Some(12.0),
                        decode_tokens_per_second: Some(24.0),
                    })?;
                    Ok(RunSummary {
                        revision: request.command.expected_revision + 1,
                        status: TurnStatus::Completed,
                        end_reason: Some("length".into()),
                        error: None,
                        ttft_ms: Some(12.0),
                        decode_tokens_per_second: Some(24.0),
                    })
                }
                FakeMode::WaitForCancel => {
                    for _ in 0..200 {
                        if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                            return Err(WorkerError::Cancelled);
                        }
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Ok(RunSummary {
                        revision: request.command.expected_revision + 1,
                        status: TurnStatus::Completed,
                        end_reason: Some("length".into()),
                        error: None,
                        ttft_ms: None,
                        decode_tokens_per_second: None,
                    })
                }
                FakeMode::BadSequence => {
                    emit(WorkerEvent::Delta {
                        sequence: 1,
                        text: "gap".into(),
                    })?;
                    Ok(RunSummary {
                        revision: request.command.expected_revision + 1,
                        status: TurnStatus::Completed,
                        end_reason: None,
                        error: None,
                        ttft_ms: None,
                        decode_tokens_per_second: None,
                    })
                }
                FakeMode::SlowCheckpoint => {
                    emit(WorkerEvent::Delta {
                        sequence: 0,
                        text: "durable partial".into(),
                    })?;
                    std::thread::sleep(std::time::Duration::from_millis(2_000));
                    if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                        return Err(WorkerError::Cancelled);
                    }
                    Ok(RunSummary {
                        revision: request.command.expected_revision + 1,
                        status: TurnStatus::Completed,
                        end_reason: Some("length".into()),
                        error: None,
                        ttft_ms: None,
                        decode_tokens_per_second: None,
                    })
                }
                FakeMode::RejectValidation => unreachable!("rejected before execution"),
            }
        }
    }

    #[test]
    fn failed_worker_admission_restores_the_pre_run_record() {
        let root = TempDir::new().unwrap();
        let chat_store = ChatStore::open(root.path()).unwrap();
        let state = ApiState::new(
            chat_store,
            ModelStatus {
                model_name: "fixture".into(),
                model_fingerprint: "model".into(),
                state: ModelState::Ready,
                context_limit: 8192,
                top_k_limit: DEFAULT_TOP_K,
                active_run_id: None,
            },
            "tokenizer".into(),
            0,
        );
        let chat_id = state
            .store
            .lock()
            .unwrap()
            .create(0, "model".into(), "tokenizer".into())
            .unwrap()
            .id;
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let worker = RunWorker::start(move || {
            release_rx.recv().unwrap();
            Ok((
                Box::new(FakeRunExecutor(FakeMode::Normal)),
                ModelStatus {
                    model_name: "fixture".into(),
                    model_fingerprint: "model".into(),
                    state: ModelState::Ready,
                    context_limit: 8192,
                    top_k_limit: DEFAULT_TOP_K,
                    active_run_id: None,
                },
            ))
        });
        let request = sample_run_request(&chat_id);
        let result = admit_and_submit(&state, &worker, &request, "test-run");
        assert!(matches!(
            result,
            Err(ApiFailure {
                status: StatusCode::CONFLICT,
                ..
            })
        ));
        let saved = state.store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        assert!(saved.turns.is_empty());
        release_tx.send(()).unwrap();
        worker.shutdown();
    }

    async fn websocket_fixture(
        mode: FakeMode,
    ) -> (
        String,
        String,
        tokio::task::JoinHandle<()>,
        Arc<RunWorker>,
        String,
        TempDir,
        Arc<Mutex<ChatStore>>,
    ) {
        let root = TempDir::new().unwrap();
        let store = ChatStore::open(root.path()).unwrap();
        let mut state = ApiState::new(
            store,
            ModelStatus {
                model_name: "fixture".into(),
                model_fingerprint: "model".into(),
                state: ModelState::Ready,
                context_limit: 8192,
                top_k_limit: DEFAULT_TOP_K,
                active_run_id: None,
            },
            "tokenizer".into(),
            0,
        );
        let chat_id = state
            .store
            .lock()
            .unwrap()
            .create(0, "model".into(), "tokenizer".into())
            .unwrap()
            .id;
        let token = (*state.session_token).clone();
        let worker = Arc::new(RunWorker::start(move || {
            Ok((
                Box::new(FakeRunExecutor(mode)),
                ModelStatus {
                    model_name: "fixture".into(),
                    model_fingerprint: "model".into(),
                    state: ModelState::Ready,
                    context_limit: 8192,
                    top_k_limit: DEFAULT_TOP_K,
                    active_run_id: None,
                },
            ))
        }));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while worker.status().snapshot().is_err() && std::time::Instant::now() < deadline {
            tokio::task::yield_now().await;
        }
        let store_ref = state.store.clone();
        state = state.with_run_worker(worker.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        state.port = port;
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router(state)).await;
        });
        (
            format!("ws://127.0.0.1:{port}/api/v1/stream"),
            token,
            server,
            worker,
            chat_id,
            root,
            store_ref,
        )
    }

    fn websocket_start_request(
        url: &str,
        token: &str,
    ) -> tokio_tungstenite::tungstenite::http::Request<()> {
        let mut request_ws = url.into_client_request().unwrap();
        let authority = request_ws.uri().authority().unwrap().to_string();
        request_ws.headers_mut().insert(
            header::ORIGIN,
            WsHeaderValue::from_str(&format!("http://{authority}")).unwrap(),
        );
        request_ws.headers_mut().insert(
            header::COOKIE,
            WsHeaderValue::from_str(&format!("kaplumba_session={token}")).unwrap(),
        );
        request_ws
    }

    fn sample_run_request(chat_id: &str) -> RunRequest {
        RunRequest {
            request_id: Uuid::new_v4().to_string(),
            chat_id: chat_id.into(),
            expected_revision: 1,
            action: RunAction::Send,
            target_message_id: None,
            text: Some("hello".into()),
        }
    }

    async fn send_start(
        socket: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
        request: RunRequest,
    ) {
        socket
            .send(ClientMessage::Text(
                serde_json::to_string(&StreamCommand::Start { request })
                    .unwrap()
                    .into(),
            ))
            .await
            .unwrap();
    }

    async fn receive_stream_event(
        socket: &mut tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    ) -> StreamEvent {
        let message = tokio::time::timeout(std::time::Duration::from_secs(3), socket.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let ClientMessage::Text(text) = message else {
            panic!("expected text stream event, got {message:?}");
        };
        serde_json::from_str(&text).unwrap()
    }

    #[tokio::test]
    async fn websocket_stream_batches_ordered_deltas_and_sends_one_terminal() {
        let (url, token, server, worker, chat_id, _root, store) =
            websocket_fixture(FakeMode::Normal).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let accepted = receive_stream_event(&mut socket).await;
        let run_id = match accepted {
            StreamEvent::Accepted {
                run_id, revision, ..
            } => {
                assert_eq!(revision, 2);
                run_id
            }
            other => panic!("expected accepted, got {other:?}"),
        };
        let delta = receive_stream_event(&mut socket).await;
        assert_eq!(
            delta,
            StreamEvent::Delta {
                run_id: run_id.clone(),
                sequence_start: 0,
                sequence_end: 1,
                text: "hello world".into(),
            }
        );
        assert!(matches!(
            receive_stream_event(&mut socket).await,
            StreamEvent::Stats { .. }
        ));
        let terminal = receive_stream_event(&mut socket).await;
        assert!(
            matches!(terminal, StreamEvent::Terminal { run_id: id, status: TurnStatus::Completed, revision: 3, .. } if id == run_id)
        );
        let after_terminal =
            tokio::time::timeout(std::time::Duration::from_millis(200), socket.next()).await;
        if let Ok(Some(Ok(ClientMessage::Text(text)))) = after_terminal {
            let event: StreamEvent = serde_json::from_str(&text).unwrap();
            assert!(!matches!(event, StreamEvent::Terminal { .. }));
        }
        server.abort();
        let _ = server.await;
        assert!(worker.status().snapshot().is_ok());
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 3);
        assert_eq!(saved.messages.len(), 2);
        assert_eq!(saved.messages[0].content, "hello");
        assert_eq!(saved.messages[1].content, "hello world");
        assert_eq!(saved.messages[0].token_ids, vec![11, 12, 13]);
        assert_eq!(saved.turns[0].status, TurnStatus::Completed);
        assert_eq!(saved.turns[0].last_stream_sequence, 1);
        assert_eq!(saved.turns[0].ttft_ms, Some(12.0));
    }

    #[tokio::test]
    async fn websocket_retries_are_idempotent_and_request_id_payload_reuse_is_rejected() {
        let (url, token, server, _worker, chat_id, _root, store) =
            websocket_fixture(FakeMode::Normal).await;
        let original = sample_run_request(&chat_id);
        let (mut first, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut first, original.clone()).await;
        let first_run_id = match receive_stream_event(&mut first).await {
            StreamEvent::Accepted { run_id, .. } => run_id,
            other => panic!("expected accepted, got {other:?}"),
        };
        loop {
            if matches!(
                receive_stream_event(&mut first).await,
                StreamEvent::Terminal { .. }
            ) {
                break;
            }
        }

        let (mut retry, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut retry, original.clone()).await;
        assert!(matches!(
            receive_stream_event(&mut retry).await,
            StreamEvent::Accepted { run_id, .. } if run_id == first_run_id
        ));
        assert!(matches!(
            receive_stream_event(&mut retry).await,
            StreamEvent::Terminal { run_id, status: TurnStatus::Completed, .. } if run_id == first_run_id
        ));

        let mut changed = original.clone();
        changed.text = Some("different payload".into());
        let (mut conflict, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut conflict, changed).await;
        let ClientMessage::Text(body) = conflict.next().await.unwrap().unwrap() else {
            panic!("expected request ID conflict envelope");
        };
        assert_eq!(
            serde_json::from_str::<ApiError>(&body).unwrap().code,
            "request_id_conflict"
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 3);
        assert_eq!(saved.messages.len(), 2);
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn websocket_disconnect_cancels_and_persists_terminal_state() {
        let (url, token, server, _worker, chat_id, _root, store) =
            websocket_fixture(FakeMode::WaitForCancel).await;
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        assert!(matches!(
            receive_stream_event(&mut socket).await,
            StreamEvent::Accepted { .. }
        ));
        let _ = socket.close(None).await;
        tokio::time::timeout(std::time::Duration::from_secs(3), async {
            loop {
                if store.lock().unwrap().get(&chat_id).unwrap().turns[0].status
                    == TurnStatus::Stopped
                {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("disconnect should cancel and persist the run");
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.messages[0].content, "hello");
        assert_eq!(saved.messages[1].content, "");
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn websocket_checkpoints_partial_text_while_generation_is_running() {
        let (url, token, server, _worker, chat_id, _root, store) =
            websocket_fixture(FakeMode::SlowCheckpoint).await;
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let accepted = receive_stream_event(&mut socket).await;
        let run_id = match accepted {
            StreamEvent::Accepted { run_id, .. } => run_id,
            other => panic!("expected accepted, got {other:?}"),
        };
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            loop {
                let record = store.lock().unwrap().get(&chat_id).unwrap();
                if record.revision >= 3 {
                    assert_eq!(record.messages[1].content, "durable partial");
                    assert_eq!(record.turns[0].status, TurnStatus::Running);
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("partial output should be checkpointed within 500 ms");
        socket
            .send(ClientMessage::Text(
                serde_json::to_string(&StreamCommand::Cancel { run_id })
                    .unwrap()
                    .into(),
            ))
            .await
            .unwrap();
        loop {
            if matches!(
                receive_stream_event(&mut socket).await,
                StreamEvent::Terminal { .. }
            ) {
                break;
            }
        }
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.messages[1].content, "durable partial");
        assert_eq!(saved.turns[0].status, TurnStatus::Stopped);
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn websocket_model_mismatch_and_stale_revision_leave_chat_unchanged() {
        let (url, token, server, _, chat_id, _root, store) =
            websocket_fixture(FakeMode::Normal).await;
        {
            let store = store.lock().unwrap();
            let mut record = store.get(&chat_id).unwrap();
            record.model_fingerprint = "other-model".into();
            store.checkpoint(&record).unwrap();
        }
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let ClientMessage::Text(body) = socket.next().await.unwrap().unwrap() else {
            panic!("expected model mismatch envelope");
        };
        assert_eq!(
            serde_json::from_str::<ApiError>(&body).unwrap().code,
            "model_mismatch"
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        server.abort();
        let _ = server.await;

        let (url, token, server, _, chat_id, _root, store) =
            websocket_fixture(FakeMode::Normal).await;
        let mut stale = sample_run_request(&chat_id);
        stale.expected_revision = 2;
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, stale).await;
        let ClientMessage::Text(body) = socket.next().await.unwrap().unwrap() else {
            panic!("expected stale revision envelope");
        };
        assert_eq!(
            serde_json::from_str::<ApiError>(&body).unwrap().code,
            "revision_conflict"
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        server.abort();
        let _ = server.await;

        let (url, token, server, _, chat_id, _root, store) =
            websocket_fixture(FakeMode::Normal).await;
        {
            let store = store.lock().unwrap();
            let mut record = store.get(&chat_id).unwrap();
            record.settings.max_new_tokens = 9000;
            store.checkpoint(&record).unwrap();
        }
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let ClientMessage::Text(body) = socket.next().await.unwrap().unwrap() else {
            panic!("expected context-bound settings error envelope");
        };
        assert_eq!(
            serde_json::from_str::<ApiError>(&body).unwrap().code,
            "invalid_settings"
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        assert!(saved.turns.is_empty());
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn websocket_storage_failure_rolls_back_pending_admission() {
        use std::os::unix::fs::PermissionsExt;

        let (url, token, server, _worker, chat_id, root, store) =
            websocket_fixture(FakeMode::Normal).await;
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o500)).unwrap();
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let ClientMessage::Text(body) = socket.next().await.unwrap().unwrap() else {
            panic!("expected storage failure envelope");
        };
        let failure: ApiError = serde_json::from_str(&body).unwrap();
        assert_eq!(failure.code, "internal");
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        assert!(saved.turns.is_empty());
        server.abort();
        let _ = server.await;
    }

    #[tokio::test]
    async fn websocket_owner_context_preflight_rejects_before_any_chat_write() {
        let (url, token, server, _, chat_id, _root, store) =
            websocket_fixture(FakeMode::RejectValidation).await;
        let (mut socket, _) = connect_async(websocket_start_request(&url, &token))
            .await
            .unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let ClientMessage::Text(body) = socket.next().await.unwrap().unwrap() else {
            panic!("expected exact context preflight error");
        };
        assert_eq!(
            serde_json::from_str::<ApiError>(&body).unwrap().code,
            "invalid_context"
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.revision, 1);
        assert!(saved.messages.is_empty());
        assert!(saved.turns.is_empty());
        server.abort();
        let _ = server.await;
    }

    #[test]
    fn editing_and_regenerating_replace_only_the_selected_branch() {
        let dir = TempDir::new().unwrap();
        let store = ChatStore::open(dir.path()).unwrap();
        let mut record = store.create(1, "model".into(), "tokenizer".into()).unwrap();
        let mut send = sample_run_request(&record.id);
        let first_assistant = apply_run_action(&mut record, &send).unwrap();
        record.turns[0].request_id = "first".into();
        record.turns[0].status = TurnStatus::Completed;
        record.messages[1].content = "first answer".into();
        send.request_id = "second".into();
        send.text = Some("second question".into());
        let second_assistant = apply_run_action(&mut record, &send).unwrap();
        record.turns[1].request_id = "second".into();
        record.turns[1].status = TurnStatus::Completed;
        record.messages[3].content = "second answer".into();

        let edit = RunRequest {
            request_id: "edit".into(),
            chat_id: record.id.clone(),
            expected_revision: record.revision,
            action: RunAction::EditAndResend,
            target_message_id: Some(record.messages[0].id.clone()),
            text: Some("revised first question".into()),
        };
        let revised_assistant = apply_run_action(&mut record, &edit).unwrap();
        assert_eq!(record.messages.len(), 2);
        assert_eq!(record.turns.len(), 1);
        assert_eq!(record.messages[0].content, "revised first question");
        assert_eq!(record.title, "revised first question");
        assert_eq!(record.messages[1].id, revised_assistant);
        assert_ne!(revised_assistant, first_assistant);
        assert_ne!(revised_assistant, second_assistant);

        record.turns[0].status = TurnStatus::Completed;
        record.messages[1].content = "revised answer".into();
        let regenerate = RunRequest {
            request_id: "regen".into(),
            chat_id: record.id.clone(),
            expected_revision: record.revision,
            action: RunAction::Regenerate,
            target_message_id: Some(record.messages[1].id.clone()),
            text: None,
        };
        let regenerated_assistant = apply_run_action(&mut record, &regenerate).unwrap();
        assert_eq!(record.messages.len(), 2);
        assert_eq!(record.messages[0].content, "revised first question");
        assert_eq!(record.messages[1].id, regenerated_assistant);
        assert_eq!(record.turns.len(), 1);
    }

    #[tokio::test]
    async fn websocket_cancel_and_sequence_gap_produce_terminal_outcomes() {
        let (url, token, server, worker, chat_id, _root, store) =
            websocket_fixture(FakeMode::WaitForCancel).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let accepted = receive_stream_event(&mut socket).await;
        let run_id = match accepted {
            StreamEvent::Accepted { run_id, .. } => run_id,
            other => panic!("expected accepted, got {other:?}"),
        };
        let second_request = websocket_start_request(&url, &token);
        let (mut second_socket, _) = connect_async(second_request).await.unwrap();
        let mut second_run = sample_run_request(&chat_id);
        second_run.request_id = Uuid::new_v4().to_string();
        send_start(&mut second_socket, second_run).await;
        let rejected =
            tokio::time::timeout(std::time::Duration::from_secs(2), second_socket.next())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
        let ClientMessage::Text(rejected) = rejected else {
            panic!("expected run-rejected error envelope, got {rejected:?}");
        };
        let rejected: ApiError = serde_json::from_str(&rejected).unwrap();
        assert_eq!(rejected.code, "run_rejected");
        let _ = second_socket.close(None).await;
        socket
            .send(ClientMessage::Text(
                serde_json::to_string(&StreamCommand::Cancel {
                    run_id: run_id.clone(),
                })
                .unwrap()
                .into(),
            ))
            .await
            .unwrap();
        let terminal = receive_stream_event(&mut socket).await;
        assert!(
            matches!(terminal, StreamEvent::Terminal { run_id: id, status: TurnStatus::Stopped, .. } if id == run_id)
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.messages.len(), 2);
        assert_eq!(saved.turns[0].status, TurnStatus::Stopped);
        server.abort();
        let _ = server.await;
        drop(worker);

        let (url, token, server, _, chat_id, _root, store) =
            websocket_fixture(FakeMode::BadSequence).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request(&chat_id)).await;
        let _ = receive_stream_event(&mut socket).await;
        let terminal = loop {
            let event = receive_stream_event(&mut socket).await;
            if matches!(event, StreamEvent::Terminal { .. }) {
                break event;
            }
        };
        assert!(
            matches!(terminal, StreamEvent::Terminal { status: TurnStatus::Failed, end_reason: Some(reason), .. } if reason == "stream_protocol_error")
        );
        let saved = store.lock().unwrap().get(&chat_id).unwrap();
        assert_eq!(saved.messages[1].content, "");
        assert_eq!(saved.turns[0].status, TurnStatus::Failed);
        server.abort();
        let _ = server.await;
    }

    #[test]
    fn websocket_heartbeat_expires_at_ten_seconds_and_not_before() {
        let last_pong = tokio::time::Instant::now();
        assert!(!heartbeat_expired(
            last_pong + std::time::Duration::from_millis(9_999),
            last_pong,
        ));
        assert!(heartbeat_expired(last_pong + HEARTBEAT_TIMEOUT, last_pong,));
    }

    #[tokio::test]
    async fn list_models_and_load_validations() {
        let root = TempDir::new().unwrap();
        let models_root = TempDir::new().unwrap();
        std::fs::create_dir_all(models_root.path().join("zebra-model")).unwrap();
        std::fs::create_dir_all(models_root.path().join("alpha-model")).unwrap();
        std::fs::create_dir_all(models_root.path().join(".hidden-dir")).unwrap();
        std::fs::write(models_root.path().join("file-not-dir.txt"), b"ignore").unwrap();

        unsafe {
            std::env::set_var("KAPLUMBA_MODELS_DIR", models_root.path());
        }

        let api_state = state(&root, 34126);
        let app = router(api_state);
        let (app, cookie) = establish_session(app, 34126).await;

        // GET /api/v1/models
        let req = request("GET", "/api/v1/models", 34126);
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let catalog: ModelCatalogResponse =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(catalog.active_model.as_deref(), Some("fixture"));
        assert_eq!(catalog.models.len(), 2);
        assert_eq!(catalog.models[0].name, "alpha-model");
        assert_eq!(catalog.models[1].name, "zebra-model");

        // GET /api/models alias
        let req = request("GET", "/api/models", 34126);
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        // POST /api/v1/models/load with path traversal
        let mut req = request("POST", "/api/v1/models/load", 34126);
        *req.body_mut() = Body::from(serde_json::json!({ "model": "../etc/passwd" }).to_string());
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let req = same_origin(req, 34126, Some(&cookie));
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        // POST /api/v1/models/load with missing model
        let mut req = request("POST", "/api/v1/models/load", 34126);
        *req.body_mut() = Body::from(serde_json::json!({ "model": "non-existent" }).to_string());
        req.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let req = same_origin(req, 34126, Some(&cookie));
        let response = app.clone().oneshot(req).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);

        unsafe {
            std::env::remove_var("KAPLUMBA_MODELS_DIR");
        }
    }

    #[tokio::test]
    async fn external_backend_rejects_model_switch_and_unload() {
        let root = TempDir::new().unwrap();
        let app = router(state(&root, 34127).with_external_backend());
        let (app, cookie) = establish_session(app, 34127).await;

        let mut load = request("POST", "/api/v1/models/load", 34127);
        *load.body_mut() = Body::from(serde_json::json!({ "model": "some-model" }).to_string());
        load.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        );
        let load = same_origin(load, 34127, Some(&cookie));
        let response = app.clone().oneshot(load).await.unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);

        let unload = same_origin(
            request("POST", "/api/inference/unload", 34127),
            34127,
            Some(&cookie),
        );
        let response = app.oneshot(unload).await.unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT);
    }
}
