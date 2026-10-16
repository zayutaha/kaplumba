//! Test-only browser smoke harness backed by a deterministic fake executor.
//! Build the React frontend first with `scripts/build-web`.

use axum::body::Body;
use axum::extract::Path;
use axum::http::{Response, StatusCode, header};
use axum::response::IntoResponse;
use axum::routing::get;
use kaplumba_chat_protocol::{ModelState, ModelStatus, RunSummary, TurnStatus, WorkerEvent};
use kaplumba_server::api::{self, RunWorker};
use kaplumba_server::store::ChatStore;
use kaplumba_server::worker::{EngineExecutor, EngineRunRequest, EngineWorker, WorkerError};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::net::TcpListener;

struct PreviewExecutor;

impl EngineExecutor<EngineRunRequest, WorkerEvent, RunSummary> for PreviewExecutor {
    fn validate(&mut self, request: &mut EngineRunRequest) -> Result<(), WorkerError> {
        if request.command.text.as_deref() == Some("[[context-error]]") {
            return Err(WorkerError::InvalidRequest(
                "prompt plus generation exceeds the context limit".into(),
            ));
        }
        Ok(())
    }

    fn execute(
        &mut self,
        request: EngineRunRequest,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(WorkerEvent) -> Result<(), WorkerError>,
    ) -> Result<RunSummary, WorkerError> {
        emit(WorkerEvent::Stats {
            ttft_ms: Some(42.0),
            decode_tokens_per_second: Some(18.5),
        })?;
        let output = format!(
            "Local preview response to: {}\n\n```rust\nfn main() {{ println!(\"Kaplumba\"); }}\n```",
            request.command.text.as_deref().unwrap_or("")
        );
        let characters: Vec<char> = output.chars().collect();
        let delay = if request.command.text.as_deref() == Some("[[socket-loss]]") {
            std::time::Duration::from_secs(2)
        } else if request.command.text.as_deref() == Some("[[slow]]") {
            std::time::Duration::from_millis(500)
        } else {
            std::time::Duration::from_millis(25)
        };
        for (sequence, chunk) in characters.chunks(12).enumerate() {
            std::thread::sleep(delay);
            if cancelled.load(Ordering::Acquire) {
                return Ok(RunSummary {
                    revision: request.chat.revision,
                    status: TurnStatus::Stopped,
                    end_reason: Some("cancelled".into()),
                    error: None,
                    ttft_ms: Some(42.0),
                    decode_tokens_per_second: Some(18.5),
                });
            }
            let text: String = chunk.iter().collect();
            emit(WorkerEvent::Delta {
                sequence: sequence as u64,
                text,
            })?;
        }
        emit(WorkerEvent::FinalTokens {
            user_token_ids: vec![1, 2],
            assistant_token_ids: vec![3, 4],
        })?;
        Ok(RunSummary {
            revision: request.chat.revision,
            status: TurnStatus::Completed,
            end_reason: Some("length".into()),
            error: None,
            ttft_ms: Some(42.0),
            decode_tokens_per_second: Some(18.5),
        })
    }
}

async fn index() -> impl IntoResponse {
    file_response("index.html")
}

async fn asset(Path(file): Path<String>) -> impl IntoResponse {
    if PathBuf::from(&file).components().any(|component| {
        matches!(
            component,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        )
    }) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let res = file_response(&file);
    if res.status() == StatusCode::NOT_FOUND && !file.contains('.') && !file.starts_with("api/") {
        file_response("index.html")
    } else {
        res
    }
}

async fn api_fallback(Path(path): Path<String>) -> impl IntoResponse {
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

fn file_response(file: &str) -> axum::response::Response {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../web/chat-ui/dist")
        .join(file);
    let Ok(bytes) = std::fs::read(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let content_type = match file.rsplit('.').next().unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "wasm" => "application/wasm",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(bytes))
        .unwrap()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let port = std::env::args()
        .nth(1)
        .and_then(|value| value.parse::<u16>().ok())
        .unwrap_or(3300);
    let preview_dir = tempfile::tempdir()?;
    let store = ChatStore::open(preview_dir.path())?;
    let status = ModelStatus {
        model_name: "Preview engine (fake)".into(),
        model_fingerprint: "preview-model-v1".into(),
        state: ModelState::Ready,
        context_limit: 32768,
        top_k_limit: 64,
        active_run_id: None,
    };
    let worker: Arc<RunWorker> = Arc::new(EngineWorker::start(move || {
        Ok((Box::new(PreviewExecutor), status))
    }));
    let state = api::ApiState::new(
        store,
        ModelStatus {
            model_name: "Preview engine (fake)".into(),
            model_fingerprint: "preview-model-v1".into(),
            state: ModelState::Ready,
            context_limit: 32768,
            top_k_limit: 64,
            active_run_id: None,
        },
        "preview-tokenizer-v1".into(),
        port,
    )
    .with_run_worker(worker);
    let app = api::router(state)
        .route("/", get(index))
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
        .route("/{*file}", get(asset));
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    println!("http://127.0.0.1:{}", listener.local_addr()?.port());
    axum::serve(listener, app).await?;
    drop(preview_dir);
    Ok(())
}
