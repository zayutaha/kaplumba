//! Loopback-only, revisioned HTTP API for local saved chats.

use crate::store::{ChatStore, StoreError};
use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use kaplumba_chat_protocol::{ApiError, ChatRecord, ModelStatus, SamplingSettings};
use serde::Deserialize;
use std::sync::{Arc, Mutex, RwLock};
use uuid::Uuid;

const SESSION_COOKIE: &str = "kaplumba_session";
const MAX_REQUEST_BYTES: usize = 64 * 1024;

#[derive(Clone)]
pub struct ApiState {
    store: Arc<Mutex<ChatStore>>,
    model: Arc<RwLock<ModelStatus>>,
    tokenizer_fingerprint: Arc<String>,
    port: u16,
    session_token: Arc<String>,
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
        }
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
    use axum::body::to_bytes;
    use axum::http::{Request, header};
    use kaplumba_chat_protocol::{DEFAULT_TOP_K, ModelState};
    use tempfile::TempDir;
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
}
