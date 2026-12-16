use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use kaplumba_server::studio_models::{
    DiscoveryIssue, ModelCandidate, ModelChoice, ModelSource, discover, is_qwen4_q4_xl,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

const CURRENT_ID: &str = "current-inkling-2-mini";
const CONTROL_ADDR: &str = "127.0.0.1:18822";
const BACKEND_PORT: u16 = 9321;
const GATEWAY_PORT: u16 = 18821;
const ALLOWED_ORIGIN: &str = "http://127.0.0.1:18821";

#[derive(Clone)]
struct Paths {
    release: PathBuf,
    python: PathBuf,
    gateway_root: PathBuf,
    gateway_python: PathBuf,
    studio_memory_dir: PathBuf,
    engine: PathBuf,
    llama_server: PathBuf,
    memory_guard: PathBuf,
    models_root: PathBuf,
    splash_models: PathBuf,
    lock: PathBuf,
    current_model_dir: PathBuf,
    log_root: PathBuf,
}

#[derive(Clone, Debug)]
struct Entry {
    choice: ModelChoice,
    model_dir: PathBuf,
    served_id: String,
    backend_kind: BackendKind,
}

#[derive(Clone, Debug)]
enum BackendKind {
    Splash,
    Qwen4Llama { model_path: PathBuf },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum KvFormat {
    Bf16,
    Int8,
}

impl KvFormat {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => Some(Self::Bf16),
            "int8" | "q8" | "q8_0" => Some(Self::Int8),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        }
    }

    fn splash_context(self) -> &'static str {
        match self {
            Self::Bf16 => "65536",
            Self::Int8 => "131072",
        }
    }

    fn llama_context(self) -> &'static str {
        match self {
            Self::Bf16 => "16384",
            Self::Int8 => "32768",
        }
    }

    fn llama_cache_type(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "q8_0",
        }
    }
}

#[derive(Clone, Serialize)]
struct PublicState {
    active_id: String,
    kv_format: String,
    switching: bool,
    target_name: Option<String>,
    error: Option<String>,
    ready: bool,
}

struct Supervisor {
    paths: Paths,
    entries: HashMap<String, Entry>,
    active: Entry,
    kv_format: KvFormat,
    backend: Option<Child>,
    gateway: Option<Child>,
}

#[derive(Clone)]
struct AppState {
    choices: Arc<Vec<ModelChoice>>,
    entries: Arc<HashMap<String, Entry>>,
    supervisor: Arc<Mutex<Supervisor>>,
    public: Arc<RwLock<PublicState>>,
}

#[derive(Deserialize)]
struct SelectRequest {
    id: String,
}

#[derive(Deserialize)]
struct KvFormatRequest {
    kv_format: String,
}

#[derive(Serialize)]
struct CatalogResponse<'a> {
    active_id: String,
    switching: bool,
    models: &'a [ModelChoice],
}

fn paths() -> Result<Paths, String> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or("HOME is not set")?;
    let kaplumba = home.join(".kaplumba");
    let release = path_env(
        "KAPLUMBA_SPLASH_RELEASE",
        kaplumba.join("verify/inkling/diagnostic.PZTUD8/splash-1.7.3/splash-1.7.3-arm64-macos26"),
    );
    let gateway_root = path_env(
        "KAPLUMBA_STUDIO_GATEWAY_ROOT",
        kaplumba.join("bin/stack-s93/root"),
    );
    Ok(Paths {
        python: release.join("python/bin/python3"),
        engine: release.join("engine/splash"),
        llama_server: path_env("KAPLUMBA_QWEN4_LLAMA_SERVER", kaplumba.join("dev/llama.cpp-qwen4/build/bin/llama-server")),
        memory_guard: path_env("KAPLUMBA_MEMORY_GUARD", PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/release/examples/guarded-command")),
        models_root: path_env("KAPLUMBA_MODELS_DIR", kaplumba.join("models")),
        splash_models: path_env("KAPLUMBA_SPLASH_MODELS", kaplumba.join("verify/inkling/diagnostic.PZTUD8/splash-models")),
        lock: path_env("KAPLUMBA_ENGINE_LOCK", PathBuf::from("/private/tmp/claude-501/kaplumba-disk.lock")),
        current_model_dir: path_env("KAPLUMBA_STUDIO_CURRENT_MODEL", kaplumba.join("verify/inkling/diagnostic.PZTUD8/splash-models/.resolved/d73ee533f066c279fc7893a6ba628547eb501f6472571da1516ca93903c6a057")),
        gateway_python: path_env("KAPLUMBA_STUDIO_PYTHON", kaplumba.join("splash-runtime/.venv/bin/python")),
        gateway_root,
        studio_memory_dir: path_env(
            "KAPLUMBA_STUDIO_MEMORY_DIR",
            kaplumba.join("studio-memory"),
        ),
        log_root: kaplumba.join("bin"),
        release,
    })
}

fn path_env(name: &str, fallback: PathBuf) -> PathBuf {
    std::env::var_os(name)
        .map(PathBuf::from)
        .unwrap_or(fallback)
}

fn prepare_catalog(paths: &Paths) -> Result<(Vec<ModelChoice>, HashMap<String, Entry>), String> {
    for required in [&paths.python, &paths.engine, &paths.gateway_python] {
        if !required.is_file() {
            return Err(format!(
                "required Studio runtime file is missing: {}",
                required.display()
            ));
        }
    }
    let current_record = read_model_record(&paths.current_model_dir)?;
    let current_family = current_record
        .get("family")
        .and_then(Value::as_str)
        .unwrap_or("Inkling-2-Mini")
        .to_string();
    let current = Entry {
        choice: ModelChoice {
            id: CURRENT_ID.into(),
            name: "Inkling 2 Mini (IQ3_S)".into(),
            family: Some(current_family),
            enabled: true,
            reason: None,
            current: true,
        },
        model_dir: paths.current_model_dir.clone(),
        served_id: std::env::var("KAPLUMBA_STUDIO_CURRENT_MODEL_ID")
            .unwrap_or_else(|_| "local/inkling-2-mini".into()),
        backend_kind: BackendKind::Splash,
    };
    let mut choices = vec![current.choice.clone()];
    let mut entries = HashMap::from([(CURRENT_ID.into(), current)]);

    let discovery =
        discover(&paths.models_root).map_err(|e| format!("could not scan model folder: {e}"))?;
    for issue in discovery.issues {
        choices.push(issue_choice(issue));
    }
    let current_source = current_record
        .get("model")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    for candidate in discovery.candidates {
        let candidate_source = match &candidate.source {
            ModelSource::Gguf(path) | ModelSource::ModelDirectory(path) => path,
        };
        if current_source
            .as_ref()
            .is_some_and(|source| same_file(source, candidate_source))
        {
            continue;
        }
        if is_qwen4_q4_xl(&candidate) {
            let model_path = candidate_source.clone();
            let available = paths.llama_server.is_file() && paths.memory_guard.is_file();
            let entry = Entry {
                choice: ModelChoice {
                    id: candidate.id.clone(),
                    name: candidate.name.clone(),
                    family: Some("Qwen4".into()),
                    enabled: available,
                    reason: (!available)
                        .then(|| "Qwen4 llama.cpp runtime or memory guard is missing".into()),
                    current: false,
                },
                model_dir: candidate.root.clone(),
                served_id: served_id(&candidate),
                backend_kind: BackendKind::Qwen4Llama { model_path },
            };
            choices.push(entry.choice.clone());
            entries.insert(entry.choice.id.clone(), entry);
            continue;
        }
        let cached = cached_prepared_model(&paths.splash_models, candidate_source);
        let prepared = cached.ok_or_else(|| "Model is not prepared in Splash yet".to_string());
        match prepared {
            Ok((model_dir, family)) => {
                let served_id = served_id(&candidate);
                let entry = Entry {
                    choice: ModelChoice {
                        id: candidate.id.clone(),
                        name: candidate.name.clone(),
                        family: Some(family),
                        enabled: true,
                        reason: None,
                        current: false,
                    },
                    model_dir,
                    served_id,
                    backend_kind: BackendKind::Splash,
                };
                choices.push(entry.choice.clone());
                entries.insert(entry.choice.id.clone(), entry);
            }
            Err(reason) if is_draft_only_failure(&reason) => {}
            Err(reason) => choices.push(ModelChoice {
                id: candidate.id,
                name: candidate.name,
                family: None,
                enabled: false,
                reason: Some(reason),
                current: false,
            }),
        }
    }
    choices.sort_by(|a, b| b.current.cmp(&a.current).then_with(|| a.name.cmp(&b.name)));
    Ok((choices, entries))
}

fn issue_choice(issue: DiscoveryIssue) -> ModelChoice {
    let id = opaque_id(&issue.name, &issue.name);
    ModelChoice {
        id,
        name: issue.name,
        family: None,
        enabled: false,
        reason: Some(issue.reason),
        current: false,
    }
}

fn served_id(candidate: &ModelCandidate) -> String {
    let root = candidate
        .root
        .file_name()
        .unwrap_or_default()
        .to_string_lossy();
    let stem = match &candidate.source {
        ModelSource::Gguf(_) => candidate.name.clone(),
        ModelSource::ModelDirectory(path) => path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    };
    format!("local/{}-{}", slug(&root), slug(&stem))
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

fn is_draft_only_failure(reason: &str) -> bool {
    reason
        .to_ascii_lowercase()
        .contains("unsupported model architecture: dflash")
}

fn selected_entry<'a>(entries: &'a HashMap<String, Entry>, id: &str) -> Option<&'a Entry> {
    entries.get(id)
}

fn start_with_rollback(
    previous: &Entry,
    selected: &Entry,
    mut start: impl FnMut(&Entry) -> Result<(), String>,
) -> Result<Entry, String> {
    match start(selected) {
        Ok(()) => Ok(selected.clone()),
        Err(error) => match start(previous) {
            Ok(()) => Err(format!(
                "Could not start {}: {error}. Restored {}.",
                selected.choice.name, previous.choice.name
            )),
            Err(restore) => Err(format!(
                "Could not start {}: {error}. Restoring {} also failed: {restore}.",
                selected.choice.name, previous.choice.name
            )),
        },
    }
}

fn slug(text: &str) -> String {
    let mut out = String::new();
    let mut dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            if dash && !out.is_empty() {
                out.push('-');
            }
            out.push(ch.to_ascii_lowercase());
            dash = false;
        } else {
            dash = true;
        }
    }
    if out.is_empty() { "model".into() } else { out }
}

fn opaque_id(root: &str, name: &str) -> String {
    let input = format!("{root}/{name}");
    let hash = input.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    });
    format!("folder-{}-{:08x}", slug(root), hash as u32)
}

fn read_model_record(model_dir: &Path) -> Result<Value, String> {
    let bytes = fs::read(model_dir.join("model.json"))
        .map_err(|e| format!("cannot read prepared model {}: {e}", model_dir.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("invalid prepared model record: {e}"))
}

fn cached_prepared_model(splash_models: &Path, source: &Path) -> Option<(PathBuf, String)> {
    let source = fs::canonicalize(source).ok()?;
    for selection in fs::read_dir(splash_models.join(".resolved"))
        .ok()?
        .filter_map(Result::ok)
    {
        if !selection.file_type().ok()?.is_dir() {
            continue;
        }
        let model_dir = selection.path();
        let Ok(record) = read_model_record(&model_dir) else {
            continue;
        };
        let Some(family) = record
            .get("family")
            .and_then(Value::as_str)
            .map(str::to_string)
        else {
            continue;
        };
        let Some(files) = record.get("files").and_then(Value::as_object) else {
            continue;
        };
        let matched = files.values().any(|info| {
            let Some(path) = info.get("path").and_then(Value::as_str).map(PathBuf::from) else {
                return false;
            };
            if fs::canonicalize(&path).ok().as_ref() != Some(&source) {
                return false;
            }
            let Ok(meta) = fs::metadata(&path) else {
                return false;
            };
            let expected_bytes = info.get("bytes").and_then(Value::as_u64);
            let expected_mtime = info.get("mtime_ns").and_then(Value::as_u64);
            let actual_mtime = meta
                .modified()
                .ok()
                .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|duration| duration.as_nanos() as u64);
            expected_bytes == Some(meta.len()) && expected_mtime == actual_mtime
        });
        if matched {
            return Some((model_dir, family));
        }
    }
    None
}

fn backend_command(paths: &Paths, entry: &Entry, kv_format: KvFormat) -> Command {
    let mut command = if uses_shared_model_lock(&entry.backend_kind) {
        let mut command = Command::new("/usr/bin/lockf");
        command.args(["-k", "-t", "0"]).arg(&paths.lock);
        command
    } else {
        // Splash's engine owns the shared model lock itself. Wrapping it in
        // lockf makes the Python parent hold the lock while its native engine
        // waits on the same lock from a child process.
        Command::new(&paths.python)
    };
    match &entry.backend_kind {
        BackendKind::Splash => {
            command
                .args(["-m", "server.server"])
                .arg(&entry.model_dir)
                .args([
                    "--model",
                    &entry.served_id,
                    "--port",
                    &BACKEND_PORT.to_string(),
                    "--binary",
                ])
                .arg(&paths.engine)
                .args([
                    "--max-memory",
                    "17G",
                    "--max-context",
                    kv_format.splash_context(),
                    "--kv-format",
                    kv_format.as_str(),
                    "--verify-rows",
                    "auto",
                    "--max-cache-disk",
                    "4G",
                    "--expert-memory",
                    "8G",
                    "--max-concurrent-requests",
                    "2",
                    "--idle-release",
                    "off",
                ])
                .env("PYTHONPATH", &paths.release);
        }
        BackendKind::Qwen4Llama { model_path } => {
            let cache_type = kv_format.llama_cache_type();
            command
                .arg(&paths.memory_guard)
                .arg("12000000000")
                .arg(&paths.llama_server)
                .args(["-m"])
                .arg(model_path)
                .args([
                    "--alias",
                    &entry.served_id,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &BACKEND_PORT.to_string(),
                    "--parallel",
                    "1",
                    "--ctx-size",
                    kv_format.llama_context(),
                    "--batch-size",
                    "2048",
                    "--ubatch-size",
                    "1024",
                    "--cache-type-k",
                    cache_type,
                    "--cache-type-v",
                    cache_type,
                    "--flash-attn",
                    "on",
                    "--load-mode",
                    "mmap",
                    "--lazy-mode",
                    "on",
                    "--no-repack",
                    "--gpu-layers",
                    "all",
                    "--fit",
                    "off",
                    "--moe-cache-mib",
                    "0",
                    "--spec-type",
                    "draft-mtp",
                    "--spec-draft-n-max",
                    "2",
                    "--n-cpu-moe",
                    "32",
                ]);
        }
    }
    command
}

fn spawn_backend(paths: &Paths, entry: &Entry, kv_format: KvFormat) -> Result<Child, String> {
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(paths.log_root.join("studio-model-manager-backend.log"))
        .map_err(|e| format!("cannot open backend log: {e}"))?;
    let stderr = log.try_clone().map_err(|e| e.to_string())?;
    let mut command = backend_command(paths, entry, kv_format);
    command
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(stderr))
        .process_group(0);
    command
        .spawn()
        .map_err(|e| format!("cannot launch model backend: {e}"))
}

fn uses_shared_model_lock(kind: &BackendKind) -> bool {
    // llama.cpp does not use Kaplumba's engine lock; Splash does.
    matches!(kind, BackendKind::Qwen4Llama { .. })
}

fn gateway_command(paths: &Paths, entry: &Entry) -> Command {
    let backend = format!("http://127.0.0.1:{BACKEND_PORT}");
    let backend_kind = match &entry.backend_kind {
        BackendKind::Splash => "splash",
        BackendKind::Qwen4Llama { .. } => "llama",
    };
    let mut command = Command::new(&paths.gateway_python);
    command
        .args([
            "-m",
            "server.studio_gateway",
            "--backend",
            &backend,
            "--backend-kind",
            backend_kind,
            "--host",
            "0.0.0.0",
            "--open-access",
            "--port",
            &GATEWAY_PORT.to_string(),
            "--model-name",
            &entry.served_id,
        ])
        .env("PYTHONPATH", &paths.gateway_root)
        .env("KAPLUMBA_STUDIO_MEMORY_DIR", &paths.studio_memory_dir)
        .process_group(0);
    command
}

fn spawn_gateway(paths: &Paths, entry: &Entry) -> Result<Child, String> {
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(paths.log_root.join("studio-model-manager-gateway.log"))
        .map_err(|e| format!("cannot open gateway log: {e}"))?;
    let stderr = log.try_clone().map_err(|e| e.to_string())?;
    let mut command = gateway_command(paths, entry);
    command.stdout(Stdio::from(log)).stderr(Stdio::from(stderr));
    command
        .spawn()
        .map_err(|e| format!("cannot launch Studio gateway: {e}"))
}

fn stop_child(child: &mut Option<Child>) {
    let Some(mut process) = child.take() else {
        return;
    };
    let pid = process.id() as i32;
    unsafe {
        libc::kill(-pid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if process.try_wait().ok().flatten().is_some() {
            return;
        }
        if Instant::now() >= deadline {
            break;
        }
        thread::sleep(Duration::from_millis(100));
    }
    unsafe {
        libc::kill(-pid, libc::SIGKILL);
    }
    let _ = process.wait();
}

fn http_json(port: u16, path: &str) -> Result<Value, String> {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(
            format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .map_err(|e| e.to_string())?;
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .map_err(|e| e.to_string())?;
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .unwrap_or("");
    serde_json::from_str(body).map_err(|e| format!("invalid response from port {port}: {e}"))
}

fn backend_ready(kind: &BackendKind, value: &Value) -> bool {
    match kind {
        BackendKind::Splash => value.get("ready").and_then(Value::as_bool) == Some(true),
        BackendKind::Qwen4Llama { .. } => value.get("status").and_then(Value::as_str) == Some("ok"),
    }
}

fn wait_ready(
    port: u16,
    child: &mut Child,
    timeout: Duration,
    kind: &BackendKind,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            return Err(format!("process exited while starting (status {status})"));
        }
        let path = match kind {
            BackendKind::Splash => "/status",
            BackendKind::Qwen4Llama { .. } => "/health",
        };
        if let Ok(value) = http_json(port, path) {
            if backend_ready(kind, &value) {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(format!("timed out waiting for port {port}"));
        }
        thread::sleep(Duration::from_secs(1));
    }
}

fn backend_active_requests(kind: &BackendKind) -> Option<u64> {
    match kind {
        BackendKind::Splash => http_json(BACKEND_PORT, "/status")
            .ok()?
            .get("http")?
            .get("requests")?
            .get("active")?
            .as_u64(),
        BackendKind::Qwen4Llama { .. } => {
            let slots = http_json(BACKEND_PORT, "/slots").ok()?;
            let slots = slots.as_array()?;
            Some(
                slots
                    .iter()
                    .filter(|slot| slot.get("is_processing").and_then(Value::as_bool) == Some(true))
                    .count() as u64,
            )
        }
    }
}

impl Supervisor {
    fn start(&mut self, entry: &Entry, kv_format: KvFormat) -> Result<(), String> {
        let mut backend = spawn_backend(&self.paths, entry, kv_format)?;
        if let Err(error) = wait_ready(
            BACKEND_PORT,
            &mut backend,
            Duration::from_secs(900),
            &entry.backend_kind,
        ) {
            let mut doomed = Some(backend);
            stop_child(&mut doomed);
            return Err(error);
        }
        self.backend = Some(backend);
        let mut gateway = match spawn_gateway(&self.paths, entry) {
            Ok(process) => process,
            Err(error) => {
                stop_child(&mut self.backend);
                return Err(error);
            }
        };
        if let Err(error) = wait_ready(
            GATEWAY_PORT,
            &mut gateway,
            Duration::from_secs(60),
            &BackendKind::Splash,
        ) {
            let mut doomed = Some(gateway);
            stop_child(&mut doomed);
            stop_child(&mut self.backend);
            return Err(error);
        }
        self.gateway = Some(gateway);
        self.active = entry.clone();
        self.kv_format = kv_format;
        Ok(())
    }

    fn restart_with(
        &mut self,
        selected: &Entry,
        next_kv: KvFormat,
    ) -> Result<(Entry, KvFormat), String> {
        let deadline = Instant::now() + Duration::from_secs(120);
        while backend_active_requests(&self.active.backend_kind).unwrap_or(0) > 0 {
            if Instant::now() >= deadline {
                return Err("the current model is still handling a request".into());
            }
            thread::sleep(Duration::from_millis(250));
        }
        let previous = self.active.clone();
        let previous_kv = self.kv_format;
        stop_child(&mut self.gateway);
        stop_child(&mut self.backend);
        match self.start(selected, next_kv) {
            Ok(()) => Ok((selected.clone(), next_kv)),
            Err(error) => match self.start(&previous, previous_kv) {
                Ok(()) => Err(format!(
                    "Could not start {} ({}): {error}. Restored {} ({}).",
                    selected.choice.name,
                    next_kv.as_str(),
                    previous.choice.name,
                    previous_kv.as_str()
                )),
                Err(restore) => Err(format!(
                    "Could not start {} ({}): {error}. Restoring {} ({}) also failed: {restore}.",
                    selected.choice.name,
                    next_kv.as_str(),
                    previous.choice.name,
                    previous_kv.as_str()
                )),
            },
        }
    }

    fn switch(&mut self, id: &str) -> Result<Entry, String> {
        if self.active.choice.id == id {
            return Ok(self.active.clone());
        }
        let selected = self
            .entries
            .get(id)
            .filter(|entry| entry.choice.enabled)
            .cloned()
            .ok_or("model is not available")?;
        let kv_format = self.kv_format;
        self.restart_with(&selected, kv_format).map(|(entry, _)| entry)
    }

    fn set_kv_format(&mut self, kv_format: KvFormat) -> Result<KvFormat, String> {
        if self.kv_format == kv_format {
            return Ok(kv_format);
        }
        let active = self.active.clone();
        self.restart_with(&active, kv_format).map(|(_, kv)| kv)
    }
}

impl Drop for Supervisor {
    fn drop(&mut self) {
        stop_child(&mut self.gateway);
        stop_child(&mut self.backend);
    }
}

async fn cors(req: Request, next: Next) -> Response {
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_string();
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    let host_ok = host == CONTROL_ADDR || host == "localhost:18822" || host.ends_with(":18822");
    let origin_ok = origin.is_empty()
        || origin == ALLOWED_ORIGIN
        || (origin.ends_with(":18821")
            && (origin.starts_with("http://") || origin.starts_with("https://")));
    if !host_ok || !origin_ok {
        return (StatusCode::FORBIDDEN, Json(json!({"error":"forbidden"}))).into_response();
    }
    let allow_origin = if origin.is_empty() {
        ALLOWED_ORIGIN
    } else {
        origin.as_str()
    };
    if req.method() == Method::OPTIONS {
        let mut response = StatusCode::NO_CONTENT.into_response();
        add_cors(response.headers_mut(), allow_origin);
        response.headers_mut().insert(
            header::ACCESS_CONTROL_ALLOW_METHODS,
            HeaderValue::from_static("GET, POST, OPTIONS"),
        );
        response.headers_mut().insert(
            header::ACCESS_CONTROL_ALLOW_HEADERS,
            HeaderValue::from_static("content-type"),
        );
        return response;
    }
    let mut response = next.run(req).await;
    add_cors(response.headers_mut(), allow_origin);
    response
}

fn add_cors(headers: &mut HeaderMap, origin: &str) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_str(origin).unwrap_or(HeaderValue::from_static(ALLOWED_ORIGIN)),
    );
    headers.insert(header::VARY, HeaderValue::from_static("Origin"));
}

async fn get_models(State(state): State<AppState>) -> Response {
    let public = state.public.read().unwrap().clone();
    let response = CatalogResponse {
        active_id: public.active_id,
        switching: public.switching,
        models: &state.choices,
    };
    Json(response).into_response()
}

async fn get_status(State(state): State<AppState>) -> Json<PublicState> {
    Json(state.public.read().unwrap().clone())
}

async fn select_model(
    State(state): State<AppState>,
    Json(request): Json<SelectRequest>,
) -> Response {
    if selected_entry(&state.entries, &request.id).is_none() {
        let exists = state.choices.iter().any(|choice| choice.id == request.id);
        return (
            if exists {
                StatusCode::CONFLICT
            } else {
                StatusCode::NOT_FOUND
            },
            Json(json!({"error":"model is not enabled"})),
        )
            .into_response();
    }
    {
        let mut public = state.public.write().unwrap();
        if public.switching {
            return (
                StatusCode::CONFLICT,
                Json(json!({"error":"a model switch is already running"})),
            )
                .into_response();
        }
        if public.active_id == request.id {
            return (
                StatusCode::OK,
                Json(json!({"active_id":request.id,"unchanged":true})),
            )
                .into_response();
        }
        public.switching = true;
        public.error = None;
        public.target_name = state
            .entries
            .get(&request.id)
            .map(|entry| entry.choice.name.clone());
        public.ready = false;
    }
    let supervisor = state.supervisor.clone();
    let public = state.public.clone();
    let id = request.id;
    tokio::task::spawn_blocking(move || {
        let result = supervisor.lock().unwrap().switch(&id);
        let mut status = public.write().unwrap();
        status.switching = false;
        status.target_name = None;
        match result {
            Ok(entry) => {
                status.active_id = entry.choice.id;
                status.ready = true;
                status.error = None;
            }
            Err(error) => {
                status.ready = supervisor
                    .lock()
                    .unwrap()
                    .gateway
                    .as_ref()
                    .is_some_and(|_| true);
                status.error = Some(error);
            }
        }
    });
    (StatusCode::ACCEPTED, Json(json!({"switching":true}))).into_response()
}

async fn set_kv_format(
    State(state): State<AppState>,
    Json(request): Json<KvFormatRequest>,
) -> Response {
    let Some(kv_format) = KvFormat::parse(&request.kv_format) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":"unsupported kv_format; expected bf16 or int8"})),
        )
            .into_response();
    };
    {
        let mut public = state.public.write().unwrap();
        if public.switching {
            return (
                StatusCode::CONFLICT,
                Json(json!({"error":"a backend reload is already running"})),
            )
                .into_response();
        }
        if public.kv_format == kv_format.as_str() {
            return (
                StatusCode::OK,
                Json(json!({"kv_format":kv_format.as_str(),"unchanged":true})),
            )
                .into_response();
        }
        public.switching = true;
        public.error = None;
        public.target_name = Some(format!("KV {}", kv_format.as_str()));
        public.ready = false;
    }
    let supervisor = state.supervisor.clone();
    let public = state.public.clone();
    tokio::task::spawn_blocking(move || {
        let result = supervisor.lock().unwrap().set_kv_format(kv_format);
        let mut status = public.write().unwrap();
        status.switching = false;
        status.target_name = None;
        match result {
            Ok(applied) => {
                status.kv_format = applied.as_str().into();
                status.ready = true;
                status.error = None;
            }
            Err(error) => {
                status.ready = supervisor.lock().unwrap().gateway.is_some();
                status.error = Some(error);
            }
        }
    });
    (
        StatusCode::ACCEPTED,
        Json(json!({"switching":true,"kv_format":kv_format.as_str()})),
    )
        .into_response()
}

fn main() -> Result<(), String> {
    let paths = paths()?;
    fs::create_dir_all(&paths.log_root).map_err(|e| e.to_string())?;
    let (choices, entries) = prepare_catalog(&paths)?;
    if std::env::var_os("STUDIO_MODEL_MANAGER_CATALOG_ONLY").is_some() {
        println!(
            "{}",
            serde_json::to_string_pretty(&choices).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let active = entries
        .get(CURRENT_ID)
        .cloned()
        .ok_or("current model is absent from the catalog")?;
    let initial_kv = KvFormat::Int8;
    let mut supervisor = Supervisor {
        paths,
        entries: entries.clone(),
        active: active.clone(),
        kv_format: initial_kv,
        backend: None,
        gateway: None,
    };
    supervisor.start(&active, initial_kv)?;
    let public = Arc::new(RwLock::new(PublicState {
        active_id: active.choice.id.clone(),
        kv_format: initial_kv.as_str().into(),
        switching: false,
        target_name: None,
        error: None,
        ready: true,
    }));
    let state = AppState {
        choices: Arc::new(choices),
        entries: Arc::new(entries),
        supervisor: Arc::new(Mutex::new(supervisor)),
        public: public.clone(),
    };
    let no_open = std::env::args().any(|arg| arg == "--no-open");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async move {
        let app = Router::new()
            .route("/models", get(get_models))
            .route("/status", get(get_status))
            .route("/select", post(select_model))
            .route("/kv-format", post(set_kv_format))
            .layer(middleware::from_fn(cors))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind(("0.0.0.0", 18822)).await.map_err(|e| format!("cannot bind model manager at 0.0.0.0:18822: {e}"))?;
        println!("Studio model manager listening at http://0.0.0.0:18822 (local: http://{CONTROL_ADDR}); page http://127.0.0.1:{GATEWAY_PORT}/",);
        if !no_open { let _ = Command::new("open").arg(format!("http://127.0.0.1:{GATEWAY_PORT}/")).spawn(); }
        let shutdown = async {
            #[cfg(unix)]
            {
                use tokio::signal::unix::{signal, SignalKind};
                if let Ok(mut terminate) = signal(SignalKind::terminate()) {
                    tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = terminate.recv() => {} }
                } else { let _ = tokio::signal::ctrl_c().await; }
            }
            #[cfg(not(unix))]
            let _ = tokio::signal::ctrl_c().await;
        };
        axum::serve(listener, app).with_graceful_shutdown(shutdown).await.map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use tower::ServiceExt;

    #[test]
    fn both_gateway_backends_use_the_configured_memory_directory() {
        let mut paths = paths().unwrap();
        paths.studio_memory_dir = "/tmp/studio memory test".into();
        let mut entry = Entry {
            choice: ModelChoice {
                id: "test".into(),
                name: "Test".into(),
                family: None,
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir: PathBuf::new(),
            served_id: "test".into(),
            backend_kind: BackendKind::Splash,
        };
        for kind in [
            BackendKind::Splash,
            BackendKind::Qwen4Llama {
                model_path: PathBuf::new(),
            },
        ] {
            entry.backend_kind = kind;
            let command = gateway_command(&paths, &entry);
            let memory_dir = command
                .get_envs()
                .find(|(name, _)| *name == "KAPLUMBA_STUDIO_MEMORY_DIR")
                .and_then(|(_, value)| value);
            assert_eq!(memory_dir, Some(paths.studio_memory_dir.as_os_str()));
        }
    }

    #[test]
    fn draft_gguf_architectures_are_not_selectable_targets() {
        assert!(is_draft_only_failure(
            "Unsupported model architecture: dflash"
        ));
        assert!(!is_draft_only_failure("Unsupported GGUF quantization type"));
    }

    #[test]
    fn backend_startup_uses_each_servers_readiness_shape() {
        assert!(backend_ready(&BackendKind::Splash, &json!({"ready": true})));
        assert!(!backend_ready(
            &BackendKind::Splash,
            &json!({"status": "ok"})
        ));
        assert!(backend_ready(
            &BackendKind::Qwen4Llama {
                model_path: PathBuf::new()
            },
            &json!({"status": "ok"})
        ));
        assert!(!backend_ready(
            &BackendKind::Qwen4Llama {
                model_path: PathBuf::new()
            },
            &json!({"status": "loading"})
        ));
    }

    #[test]
    fn only_llama_cpp_is_wrapped_by_the_shared_model_lock() {
        assert!(!uses_shared_model_lock(&BackendKind::Splash));
        assert!(uses_shared_model_lock(&BackendKind::Qwen4Llama {
            model_path: PathBuf::new(),
        }));
    }

    #[test]
    fn model_lookup_accepts_only_catalog_ids_not_filesystem_paths() {
        let item = Entry {
            choice: ModelChoice {
                id: "local-prime-abcd1234".into(),
                name: "Prime".into(),
                family: Some("Inkling-2-Mini".into()),
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir: PathBuf::from("/tmp/prepared"),
            served_id: "local/prime".into(),
            backend_kind: BackendKind::Splash,
        };
        let entries = HashMap::from([(item.choice.id.clone(), item)]);
        assert!(selected_entry(&entries, "local-prime-abcd1234").is_some());
        assert!(selected_entry(&entries, "/Users/zayaantaha/.kaplumba/models/prime").is_none());
        assert!(selected_entry(&entries, "../prime").is_none());
    }

    #[test]
    fn failed_switch_restarts_previous_model_before_reporting_error() {
        let entry = |id: &str, name: &str| Entry {
            choice: ModelChoice {
                id: id.into(),
                name: name.into(),
                family: None,
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir: PathBuf::from(format!("/tmp/{id}")),
            served_id: format!("local/{id}"),
            backend_kind: BackendKind::Splash,
        };
        let old = entry("old", "Old model");
        let new = entry("new", "New model");
        let mut launches = Vec::new();
        let result = start_with_rollback(&old, &new, |model| {
            launches.push(model.choice.id.clone());
            if model.choice.id == "new" {
                Err("fixture startup failure".into())
            } else {
                Ok(())
            }
        });
        assert!(result.unwrap_err().contains("Restored Old model"));
        assert_eq!(launches, ["new", "old"]);
    }

    #[test]
    fn reports_when_selected_and_rollback_models_both_fail() {
        let entry = |id: &str, name: &str| Entry {
            choice: ModelChoice {
                id: id.into(),
                name: name.into(),
                family: None,
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir: PathBuf::from(format!("/tmp/{id}")),
            served_id: format!("local/{id}"),
            backend_kind: BackendKind::Splash,
        };
        let result = start_with_rollback(&entry("old", "Old"), &entry("new", "New"), |_| {
            Err("fixture failure".into())
        });
        let message = result.unwrap_err();
        assert!(message.contains("Restoring Old also failed"));
        assert_eq!(message.matches("fixture failure").count(), 2);
    }

    #[tokio::test]
    async fn control_api_allows_only_the_studio_origin_and_handles_preflight() {
        async fn ok() -> StatusCode {
            StatusCode::OK
        }
        let app = Router::new()
            .route("/ping", get(ok))
            .layer(middleware::from_fn(cors));
        let trusted = Request::builder()
            .uri("/ping")
            .header(header::HOST, CONTROL_ADDR)
            .header(header::ORIGIN, ALLOWED_ORIGIN)
            .body(Body::empty())
            .unwrap();
        let response = app.clone().oneshot(trusted).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .unwrap(),
            ALLOWED_ORIGIN
        );

        let untrusted = Request::builder()
            .uri("/ping")
            .header(header::HOST, CONTROL_ADDR)
            .header(header::ORIGIN, "http://evil.invalid")
            .body(Body::empty())
            .unwrap();
        assert_eq!(
            app.clone().oneshot(untrusted).await.unwrap().status(),
            StatusCode::FORBIDDEN
        );

        let preflight = Request::builder()
            .method(Method::OPTIONS)
            .uri("/select")
            .header(header::HOST, CONTROL_ADDR)
            .header(header::ORIGIN, ALLOWED_ORIGIN)
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(preflight).await.unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert_eq!(
            response
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_METHODS)
                .unwrap(),
            "GET, POST, OPTIONS"
        );
    }

    #[test]
    fn cached_preparation_reuses_only_unchanged_source_weights() {
        let tmp = tempfile::tempdir().unwrap();
        let source = tmp.path().join("prime.gguf");
        fs::write(&source, b"same").unwrap();
        let metadata = fs::metadata(&source).unwrap();
        let mtime_ns = metadata
            .modified()
            .unwrap()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let splash_models = tmp.path().join("splash-models");
        let prepared = splash_models.join(".resolved/test");
        fs::create_dir_all(&prepared).unwrap();
        let record = json!({
            "family":"Inkling-2-Mini",
            "files":{"target/prime.gguf":{"path":source,"bytes":metadata.len(),"mtime_ns":mtime_ns}}
        });
        fs::write(
            prepared.join("model.json"),
            serde_json::to_vec(&record).unwrap(),
        )
        .unwrap();
        assert_eq!(
            cached_prepared_model(&splash_models, &source),
            Some((prepared, "Inkling-2-Mini".into()))
        );
        fs::write(&source, b"changed size").unwrap();
        assert!(cached_prepared_model(&splash_models, &source).is_none());
    }

    #[test]
    fn kv_format_parses_supported_values_and_scales_backend_context() {
        assert_eq!(KvFormat::parse("bf16"), Some(KvFormat::Bf16));
        assert_eq!(KvFormat::parse("int8"), Some(KvFormat::Int8));
        assert_eq!(KvFormat::parse("Q8"), Some(KvFormat::Int8));
        assert_eq!(KvFormat::parse("q4"), None);
        assert_eq!(KvFormat::parse("q6"), None);

        let paths = paths().unwrap();
        let make_entry = |kind: BackendKind| Entry {
            choice: ModelChoice {
                id: "test".into(),
                name: "Test".into(),
                family: None,
                enabled: true,
                reason: None,
                current: false,
            },
            model_dir: PathBuf::from("/tmp/model"),
            served_id: "local/test".into(),
            backend_kind: kind,
        };
        let arg_after = |cmd: &Command, flag: &str| -> Option<String> {
            let args: Vec<_> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
            args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
        };

        let splash_bf16 = backend_command(&paths, &make_entry(BackendKind::Splash), KvFormat::Bf16);
        assert_eq!(arg_after(&splash_bf16, "--kv-format").as_deref(), Some("bf16"));
        assert_eq!(arg_after(&splash_bf16, "--max-context").as_deref(), Some("65536"));

        let splash_int8 = backend_command(&paths, &make_entry(BackendKind::Splash), KvFormat::Int8);
        assert_eq!(arg_after(&splash_int8, "--kv-format").as_deref(), Some("int8"));
        assert_eq!(arg_after(&splash_int8, "--max-context").as_deref(), Some("131072"));

        let llama_int8 = backend_command(
            &paths,
            &make_entry(BackendKind::Qwen4Llama { model_path: PathBuf::from("/tmp/m.gguf") }),
            KvFormat::Int8,
        );
        assert_eq!(arg_after(&llama_int8, "--cache-type-k").as_deref(), Some("q8_0"));
        assert_eq!(arg_after(&llama_int8, "--cache-type-v").as_deref(), Some("q8_0"));
        assert_eq!(arg_after(&llama_int8, "--ctx-size").as_deref(), Some("32768"));
    }

    #[tokio::test]
    async fn kv_format_route_validates_format_and_reports_unchanged_or_conflict() {
        let paths = paths().unwrap();
        let active = Entry {
            choice: ModelChoice {
                id: "test".into(),
                name: "Test".into(),
                family: None,
                enabled: true,
                reason: None,
                current: true,
            },
            model_dir: PathBuf::from("/tmp/model"),
            served_id: "local/test".into(),
            backend_kind: BackendKind::Splash,
        };
        let state = AppState {
            choices: Arc::new(vec![active.choice.clone()]),
            entries: Arc::new(HashMap::from([(active.choice.id.clone(), active.clone())])),
            supervisor: Arc::new(Mutex::new(Supervisor {
                paths,
                entries: HashMap::new(),
                active: active.clone(),
                kv_format: KvFormat::Bf16,
                backend: None,
                gateway: None,
            })),
            public: Arc::new(RwLock::new(PublicState {
                active_id: active.choice.id,
                kv_format: "bf16".into(),
                switching: false,
                target_name: None,
                error: None,
                ready: true,
            })),
        };
        let app = Router::new()
            .route("/kv-format", post(set_kv_format))
            .route("/status", get(get_status))
            .with_state(state.clone());

        let invalid = Request::builder()
            .method(Method::POST)
            .uri("/kv-format")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"kv_format":"q4"}"#))
            .unwrap();
        assert_eq!(app.clone().oneshot(invalid).await.unwrap().status(), StatusCode::BAD_REQUEST);

        let unchanged = Request::builder()
            .method(Method::POST)
            .uri("/kv-format")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"kv_format":"bf16"}"#))
            .unwrap();
        let resp = app.clone().oneshot(unchanged).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        state.public.write().unwrap().switching = true;
        let busy = Request::builder()
            .method(Method::POST)
            .uri("/kv-format")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"kv_format":"int8"}"#))
            .unwrap();
        assert_eq!(app.oneshot(busy).await.unwrap().status(), StatusCode::CONFLICT);
    }
}
