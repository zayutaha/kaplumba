//! Loopback-only, revisioned HTTP API for local saved chats.

use crate::store::{ChatStore, StoreError};
use crate::worker::{EngineWorker, RunControl, RunHandle, WorkerError};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use futures_util::{Sink, SinkExt, StreamExt};
use kaplumba_chat_protocol::{
    ApiError, ChatRecord, ModelStatus, RunRequest, RunSummary, SamplingSettings, StreamCommand,
    StreamEvent, TurnStatus, WorkerEvent,
};
use serde::Deserialize;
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

pub type RunWorker = EngineWorker<RunRequest, WorkerEvent, RunSummary>;

#[derive(Clone)]
pub struct ApiState {
    store: Arc<Mutex<ChatStore>>,
    model: Arc<RwLock<ModelStatus>>,
    tokenizer_fingerprint: Arc<String>,
    port: u16,
    session_token: Arc<String>,
    run_worker: Option<Arc<RunWorker>>,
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
            tokenizer_fingerprint: Arc::new(tokenizer_fingerprint),
            port,
            session_token: Arc::new(Uuid::new_v4().simple().to_string()),
            run_worker: None,
        }
    }

    pub fn with_run_worker(mut self, worker: Arc<RunWorker>) -> Self {
        self.run_worker = Some(worker);
        self
    }

    pub fn model_status(&self) -> Result<ModelStatus, ApiFailure> {
        self.model
            .read()
            .map(|model| model.clone())
            .map_err(|_| ApiFailure::internal("model status lock poisoned"))
    }
}

pub fn router(state: ApiState) -> Router {
    Router::new()
        .route("/api/v1/session", get(session))
        .route("/api/v1/status", get(status))
        .route("/api/v1/stream", get(stream))
        .route("/api/v1/chats", get(list_chats).post(create_chat))
        .route(
            "/api/v1/chats/{id}",
            get(get_chat).patch(patch_chat).delete(delete_chat),
        )
        .layer(axum::extract::DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(state)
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
        "{SESSION_COOKIE}={}; Path=/api/v1; HttpOnly; SameSite=Strict",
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

async fn create_chat(
    State(state): State<ApiState>,
    headers: HeaderMap,
) -> Result<(StatusCode, Json<ChatRecord>), ApiFailure> {
    authorize(&headers, &state, true)?;
    let model = state.model_status()?;
    let store = state
        .store
        .lock()
        .map_err(|_| ApiFailure::internal("chat store lock poisoned"))?;
    let record = store
        .create(
            now_ms(),
            model.model_fingerprint,
            (*state.tokenizer_fingerprint).clone(),
        )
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
    store
        .delete(&id, request.expected_revision)
        .map_err(map_store_error)?;
    Ok(StatusCode::NO_CONTENT)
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
        .on_upgrade(move |socket| websocket_session(socket, worker)))
}

async fn websocket_session(mut socket: WebSocket, worker: Arc<RunWorker>) {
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
    let run = match worker.submit(request.clone()) {
        Ok(run) => run,
        Err(error) => {
            send_worker_error(&mut socket, error).await;
            return;
        }
    };
    let control = run.control();
    let run_handle = run;
    let (events_tx, mut events_rx) = tokio::sync::mpsc::channel(STREAM_QUEUE_CAPACITY);
    let run_id_for_bridge = run_id.clone();
    let revision = request.expected_revision;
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
        request_id: request.request_id,
        run_id: run_id.clone(),
        revision,
    };
    if send_event(&mut socket, &accepted).await.is_err() {
        control.cancel();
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
                    StreamEvent::Terminal { .. } => {
                        if !pending_text.is_empty() {
                            let message = batched_delta(&run_id, &mut pending_text, &mut pending_first_sequence, &mut pending_last_sequence);
                            let _ = send_ws_message(&mut sink, Message::Text(serde_json::to_string(&message).unwrap_or_default().into())).await;
                        }
                        let _ = send_ws_message(&mut sink, Message::Text(serde_json::to_string(&event).unwrap_or_default().into())).await;
                        break;
                    }
                    StreamEvent::Stats { .. } => {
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
    drop(events_rx);
    let _ = bridge.await;
}

fn heartbeat_expired(now: tokio::time::Instant, last_pong: tokio::time::Instant) -> bool {
    now.saturating_duration_since(last_pong) >= HEARTBEAT_TIMEOUT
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

async fn send_worker_error(socket: &mut WebSocket, error: WorkerError) {
    let status = match error {
        WorkerError::Busy | WorkerError::Loading => StatusCode::CONFLICT,
        WorkerError::Stopped => StatusCode::SERVICE_UNAVAILABLE,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    send_stream_error(socket, status, "run_rejected", &error.to_string()).await;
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
    }

    struct FakeRunExecutor(FakeMode);

    impl EngineExecutor<RunRequest, WorkerEvent, RunSummary> for FakeRunExecutor {
        fn execute(
            &mut self,
            request: RunRequest,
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
                        revision: request.expected_revision + 1,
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
                        revision: request.expected_revision + 1,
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
                        revision: request.expected_revision + 1,
                        status: TurnStatus::Completed,
                        end_reason: None,
                        error: None,
                        ttft_ms: None,
                        decode_tokens_per_second: None,
                    })
                }
            }
        }
    }

    async fn websocket_fixture(
        mode: FakeMode,
    ) -> (String, String, tokio::task::JoinHandle<()>, Arc<RunWorker>) {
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

    fn sample_run_request() -> RunRequest {
        RunRequest {
            request_id: Uuid::new_v4().to_string(),
            chat_id: "chat-1".into(),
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
        let (url, token, server, worker) = websocket_fixture(FakeMode::Normal).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request()).await;
        let accepted = receive_stream_event(&mut socket).await;
        let run_id = match accepted {
            StreamEvent::Accepted {
                run_id, revision, ..
            } => {
                assert_eq!(revision, 1);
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
            matches!(terminal, StreamEvent::Terminal { run_id: id, status: TurnStatus::Completed, revision: 2, .. } if id == run_id)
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
    }

    #[tokio::test]
    async fn websocket_cancel_and_sequence_gap_produce_terminal_outcomes() {
        let (url, token, server, worker) = websocket_fixture(FakeMode::WaitForCancel).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request()).await;
        let accepted = receive_stream_event(&mut socket).await;
        let run_id = match accepted {
            StreamEvent::Accepted { run_id, .. } => run_id,
            other => panic!("expected accepted, got {other:?}"),
        };
        let second_request = websocket_start_request(&url, &token);
        let (mut second_socket, _) = connect_async(second_request).await.unwrap();
        send_start(&mut second_socket, sample_run_request()).await;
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
        server.abort();
        let _ = server.await;
        drop(worker);

        let (url, token, server, _) = websocket_fixture(FakeMode::BadSequence).await;
        let ws_request = websocket_start_request(&url, &token);
        let (mut socket, _) = connect_async(ws_request).await.unwrap();
        send_start(&mut socket, sample_run_request()).await;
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
}
