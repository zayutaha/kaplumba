use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kaplumba_chat_protocol::{ModelState, ModelStatus};
use kaplumba_engine::config::{load_config, load_quantization_config};
use kaplumba_engine::sampler::MAX_DEVICE_TOP_K;
use kaplumba_server::api::{ApiState, RunWorker};
use kaplumba_server::store::ChatStore;
use kaplumba_server::worker::{KaplumbaModelOwner, model_fingerprint, tokenizer_fingerprint};

pub fn run(model_path: &Path, port: u16, splash_url: Option<&str>) -> Result<(), String> {
    if let Some(url) = splash_url {
        return run_splash(model_path, port, url);
    }
    let model_path = model_path.to_path_buf();
    let config = load_config(&model_path.join("config.json")).map_err(|error| error.to_string())?;
    let raw_model_name = model_path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("local model")
        .to_owned();
    let quantization = load_quantization_config(&model_path.join("quantization_config.json"))
        .map_err(|error| error.to_string())?;
    let model_name = quantization.display_label(&raw_model_name);
    let model_hash = model_fingerprint(&model_path)?;
    let tokenizer_hash = tokenizer_fingerprint(&model_path)?;
    let context_limit = kaplumba_engine::generate::model_context_limit(
        quantization.bits,
        config.max_position_embeddings,
    );
    let model_status = ModelStatus {
        model_name,
        model_fingerprint: model_hash,
        state: ModelState::Loading,
        context_limit: context_limit as u32,
        top_k_limit: MAX_DEVICE_TOP_K as u32,
        active_run_id: None,
    };

    let store_path = chats_directory()?;
    let store = ChatStore::open(&store_path).map_err(|error| error.to_string())?;
    let load_path = model_path.clone();
    let worker = Arc::new(RunWorker::start(move || {
        eprintln!("preparing model {} ...", load_path.display());
        let owner = KaplumbaModelOwner::load(&load_path)?;
        let (executor, status) = owner.into_executor()?;
        eprintln!("model ready");
        Ok((Box::new(executor), status))
    }));
    let worker_status = worker.status();
    let state = ApiState::new(store, model_status, tokenizer_hash, port).with_run_worker(worker);
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address)
            .await
            .map_err(|error| format!("could not bind {address}: {error}"))?;
        println!("Kaplumba chat: http://{address}");
        tokio::select! {
            result = kaplumba_server::serve(listener, state) => result.map_err(|error| error.to_string()),
            message = wait_for_gpu_busy(worker_status) => Err(message),
        }
    })
}

fn run_splash(model_path: &Path, port: u16, url: &str) -> Result<(), String> {
    use kaplumba_chat_protocol::{ModelState, ModelStatus};
    use kaplumba_server::splash_executor::SplashExecutor;
    let metadata = std::fs::metadata(model_path)
        .map_err(|e| format!("pinned Splash target {}: {e}", model_path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "Splash target must be the pinned GGUF file: {}",
            model_path.display()
        ));
    }
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Inkling")
        .to_owned();
    let fingerprint = checkpoint_fingerprint(model_path)?;
    let tokenizer_hash = format!("splash-tokenizer:{url}");
    // The selected Inkling target is served by Splash; the local Gemma config
    // loader does not understand this GGUF family.
    let limit = 32768;
    let status = ModelStatus {
        model_name,
        model_fingerprint: fingerprint,
        state: ModelState::Loading,
        context_limit: limit,
        top_k_limit: MAX_DEVICE_TOP_K as u32,
        active_run_id: None,
    };
    let store = ChatStore::open(&chats_directory()?).map_err(|e| e.to_string())?;
    let (executor, ready_status) = SplashExecutor::connect(url.to_owned(), status)
        .map_err(|error| format!("Splash backend is not ready: {error}"))?;
    let worker_status = ready_status.clone();
    let worker = Arc::new(RunWorker::start(move || {
        Ok((Box::new(executor), worker_status))
    }));
    let state = ApiState::new(store, ready_status, tokenizer_hash, port)
        .with_run_worker(worker)
        .with_external_backend();
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind(address)
            .await
            .map_err(|e| format!("could not bind {address}: {e}"))?;
        println!("Kaplumba chat: http://{address}");
        kaplumba_server::serve(listener, state)
            .await
            .map_err(|e| e.to_string())
    })
}

fn checkpoint_fingerprint(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hash = 0xcbf29ce484222325u64;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        for byte in &buffer[..count] {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    Ok(format!("fnv1a64-{hash:016x}"))
}

async fn wait_for_gpu_busy(status: kaplumba_server::worker::WorkerStatus) -> String {
    loop {
        if let Err(message) = status.snapshot()
            && kaplumba_engine::gpu_lock::is_busy_message(&message)
        {
            return message;
        }
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
}

fn chats_directory() -> Result<PathBuf, String> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .ok_or_else(|| "HOME is not set; cannot locate ~/.kaplumba/chats".to_owned())?;
    Ok(home.join(".kaplumba").join("chats"))
}
