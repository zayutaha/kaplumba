//! Rust bridge to a separately managed Splash OpenAI-compatible HTTP service.
use crate::worker::{EngineExecutor, EngineRunRequest, WorkerError};
use kaplumba_chat_protocol::{ModelState, ModelStatus, Role, RunSummary, TurnStatus, WorkerEvent};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub struct SplashExecutor {
    host: String,
    port: u16,
    completion_model: String,
    status: ModelStatus,
}

impl SplashExecutor {
    pub fn connect(base: String, mut status: ModelStatus) -> Result<(Self, ModelStatus), String> {
        let rest = base
            .strip_prefix("http://")
            .ok_or("Splash URL must use http://")?;
        let (host, port) = match rest.rsplit_once(':') {
            Some((host, port)) if !port.contains('/') => (
                host.to_owned(),
                port.parse::<u16>().map_err(|_| "invalid Splash URL port")?,
            ),
            _ => (rest.split('/').next().unwrap_or(rest).to_owned(), 80),
        };
        if host.is_empty() || rest.contains('@') || host.contains('/') {
            return Err("invalid Splash URL authority".into());
        }
        let mut executor = Self {
            host,
            port,
            completion_model: String::new(),
            status: status.clone(),
        };
        let (code, body) = executor
            .request("GET", "/status", None)
            .map_err(|e| format!("Splash status request failed: {e}"))?;
        if !(200..300).contains(&code) {
            return Err(format!("Splash status returned HTTP {code}"));
        }
        let status_json: Value = serde_json::from_slice(&body)
            .map_err(|e| format!("malformed Splash status JSON: {e}"))?;
        if !status_json
            .get("ready")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            return Err("Splash reports that the model is not ready".into());
        }
        if let Some(context_limit) = status_json
            .get("maximum_context_tokens")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
        {
            status.context_limit = context_limit;
        }
        if status_json.get("model").is_some_and(Value::is_string) {
            status.model_name = status_json["model"].as_str().unwrap().to_owned();
        }
        let (code, body) = executor
            .request("GET", "/v1/models", None)
            .map_err(|e| format!("Splash model-list request failed: {e}"))?;
        if !(200..300).contains(&code) {
            return Err(format!("Splash model-list request returned HTTP {code}"));
        }
        let model_list: Value = serde_json::from_slice(&body)
            .map_err(|e| format!("malformed Splash model-list JSON: {e}"))?;
        executor.completion_model = model_list
            .pointer("/data/0/id")
            .and_then(Value::as_str)
            .filter(|id| !id.is_empty())
            .ok_or("Splash model-list response has no model ID")?
            .to_owned();
        status.state = ModelState::Ready;
        executor.status = status.clone();
        Ok((executor, status))
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        payload: Option<&Value>,
    ) -> Result<(u16, Vec<u8>), String> {
        let address = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| e.to_string())?
            .next()
            .ok_or("Splash host did not resolve")?;
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5))
            .map_err(|e| e.to_string())?;
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
            .map_err(|e| e.to_string())?;
        let body = payload
            .map(serde_json::to_vec)
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_default();
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nAccept: application/json\r\n", self.host).map_err(|e| e.to_string())?;
        if payload.is_some() {
            write!(
                stream,
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            )
            .map_err(|e| e.to_string())?;
        }
        stream
            .write_all(b"\r\n")
            .and_then(|_| stream.write_all(&body))
            .map_err(|e| e.to_string())?;
        let mut reader = BufReader::new(stream);
        let mut first = String::new();
        reader.read_line(&mut first).map_err(|e| e.to_string())?;
        let code = first
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or("malformed HTTP status line")?;
        let mut length = None;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    length = v.trim().parse::<usize>().ok();
                }
            }
        }
        let mut response = Vec::new();
        if let Some(n) = length {
            response.resize(n, 0);
            reader
                .read_exact(&mut response)
                .map_err(|e| e.to_string())?;
        } else {
            reader
                .read_to_end(&mut response)
                .map_err(|e| e.to_string())?;
        }
        Ok((code, response))
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, WorkerError> {
        let (code, body) = self
            .request(
                "POST",
                "/tokenize",
                Some(&json!({"content": text, "add_special": false})),
            )
            .map_err(WorkerError::Model)?;
        if !(200..300).contains(&code) {
            return Err(WorkerError::Model(format!(
                "Splash tokenizer returned HTTP {code}"
            )));
        }
        let value: Value = serde_json::from_slice(&body)
            .map_err(|e| WorkerError::Model(format!("malformed Splash tokenizer JSON: {e}")))?;
        let tokens = value
            .get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                WorkerError::Model("Splash tokenizer response is missing integer tokens".into())
            })?;
        tokens
            .iter()
            .map(|t| {
                t.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| {
                        WorkerError::Model("Splash tokenizer returned a malformed token ID".into())
                    })
            })
            .collect()
    }
}

impl EngineExecutor<EngineRunRequest, WorkerEvent, RunSummary> for SplashExecutor {
    fn validate(&mut self, request: &mut EngineRunRequest) -> Result<(), WorkerError> {
        let msgs = &mut request.chat.messages;
        if msgs.len() < 2 || msgs.len() % 2 != 0 {
            return Err(WorkerError::InvalidRequest(
                "chat transcript is not a complete turn branch".into(),
            ));
        }
        for message in msgs.iter_mut().filter(|m| m.role == Role::User) {
            message.token_ids = self.tokenize(&message.content)?;
        }
        let tail = msgs
            .last()
            .ok_or_else(|| WorkerError::InvalidRequest("missing assistant placeholder".into()))?;
        if tail.id != request.assistant_message_id || tail.role != Role::Assistant {
            return Err(WorkerError::InvalidRequest(
                "pending turn is not the transcript tail".into(),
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
        let start = Instant::now();
        let mut messages = Vec::new();
        if !request.chat.system_prompt.is_empty() {
            messages.push(json!({"role":"system","content":request.chat.system_prompt}));
        }
        for m in request
            .chat
            .messages
            .iter()
            .filter(|m| !(m.role == Role::Assistant && m.content.is_empty()))
        {
            messages.push(json!({"role": if m.role == Role::User {"user"} else {"assistant"}, "content":m.content}));
        }
        let settings = &request.chat.settings;
        let payload = json!({"model":self.completion_model,"messages":messages,"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"none","temperature":settings.temperature,"top_p":settings.top_p,"top_k":settings.top_k,"min_p":settings.min_p,"repetition_penalty":settings.repetition_penalty,"seed":request.resolved_seed,"max_tokens":settings.max_new_tokens});
        let address = (self.host.as_str(), self.port)
            .to_socket_addrs()
            .map_err(|e| WorkerError::Model(e.to_string()))?
            .next()
            .ok_or_else(|| WorkerError::Model("Splash host did not resolve".into()))?;
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(5))
            .map_err(|e| WorkerError::Model(e.to_string()))?;
        stream
            .set_read_timeout(Some(Duration::from_millis(100)))
            .map_err(|e| WorkerError::Model(e.to_string()))?;
        let body = serde_json::to_vec(&payload).map_err(|e| WorkerError::Model(e.to_string()))?;
        write!(stream,"POST /v1/chat/completions HTTP/1.1\r\nHost: {}\r\nConnection: close\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\n\r\n",self.host,body.len()).and_then(|_|stream.write_all(&body)).map_err(|e|WorkerError::Model(e.to_string()))?;
        let mut reader = BufReader::new(stream);
        let mut first = String::new();
        reader
            .read_line(&mut first)
            .map_err(|e| WorkerError::Model(e.to_string()))?;
        let code = first
            .split_whitespace()
            .nth(1)
            .and_then(|v| v.parse::<u16>().ok())
            .ok_or_else(|| WorkerError::Model("malformed Splash HTTP status".into()))?;
        let mut is_chunked = false;
        loop {
            let mut line = String::new();
            reader
                .read_line(&mut line)
                .map_err(|e| WorkerError::Model(e.to_string()))?;
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if line.to_ascii_lowercase().starts_with("transfer-encoding:")
                && line.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
        if !(200..300).contains(&code) {
            return Err(WorkerError::Model(format!(
                "Splash completion returned HTTP {code}"
            )));
        }
        let mut chunked = ChunkedReader::new(reader, is_chunked);
        let mut parser = SseParser::default();
        let mut sequence = 0;
        let mut text = String::new();
        let mut done = false;
        let mut usage = None;
        let mut first_delta_ms = None;
        let mut last_delta_ms = None;
        let mut splash_decode_tps = None;
        loop {
            if cancelled.load(Ordering::Acquire) {
                return Err(WorkerError::Cancelled);
            }
            let mut buf = [0u8; 4096];
            match chunked.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    for data in parser.push(&buf[..n])? {
                        if data == "[DONE]" {
                            done = true;
                            break;
                        }
                        let v = parse_sse_json(&data)?;
                        if let Some(err) = v.get("error") {
                            return Err(WorkerError::Model(format!("Splash SSE error: {err}")));
                        }
                        if let Some(u) = v.get("usage") {
                            usage = Some(u.clone());
                        }
                        if let Some(latency) = v.pointer("/metrics/request_latency") {
                            splash_decode_tps = latency
                                .get("stream_tokens_per_second")
                                .and_then(Value::as_f64)
                                .or(splash_decode_tps);
                        }
                        if let Some(delta) = v
                            .pointer("/choices/0/delta/content")
                            .and_then(Value::as_str)
                        {
                            if !delta.is_empty() {
                                let delta_ms = start.elapsed().as_secs_f64() * 1000.0;
                                first_delta_ms.get_or_insert(delta_ms);
                                last_delta_ms = Some(delta_ms);
                                text.push_str(delta);
                                emit(WorkerEvent::Delta {
                                    sequence,
                                    text: delta.to_owned(),
                                })?;
                                sequence += 1;
                            }
                        }
                    }
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    continue;
                }
                Err(e) => return Err(WorkerError::Model(e.to_string())),
            }
            if done {
                break;
            }
        }
        if !done {
            return Err(WorkerError::Model("Splash SSE ended before [DONE]".into()));
        }
        let user = request
            .chat
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::User)
            .ok_or_else(|| WorkerError::InvalidRequest("missing user message".into()))?;
        let user_ids = self.tokenize(&user.content)?;
        let assistant_ids = self.tokenize(&text)?;
        emit(WorkerEvent::FinalTokens {
            user_token_ids: user_ids,
            assistant_token_ids: assistant_ids.clone(),
        })?;
        let generated = usage
            .as_ref()
            .and_then(|u| u.get("completion_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(assistant_ids.len() as u64) as f64;
        let ttft = first_delta_ms;
        let rate = splash_decode_tps.or_else(|| match (generated, first_delta_ms, last_delta_ms) {
            (tokens, Some(first), Some(last)) if tokens > 1.0 && last > first => {
                Some((tokens - 1.0) / ((last - first) / 1000.0))
            }
            _ => None,
        });
        emit(WorkerEvent::Stats {
            ttft_ms: ttft,
            decode_tokens_per_second: rate,
        })?;
        Ok(RunSummary {
            revision: request.chat.revision,
            status: TurnStatus::Completed,
            end_reason: Some("stop".into()),
            error: None,
            ttft_ms: ttft,
            decode_tokens_per_second: rate,
        })
    }
}

struct ChunkedReader<R: BufRead> {
    inner: R,
    remaining: usize,
    finished: bool,
    chunked: bool,
}

impl<R: BufRead> ChunkedReader<R> {
    fn new(inner: R, chunked: bool) -> Self {
        Self {
            inner,
            remaining: 0,
            finished: false,
            chunked,
        }
    }
}

impl<R: BufRead> Read for ChunkedReader<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() || self.finished {
            return Ok(0);
        }
        if !self.chunked {
            return self.inner.read(out);
        }
        if self.remaining == 0 {
            let mut line = String::new();
            self.inner.read_line(&mut line)?;
            let count = usize::from_str_radix(line.trim().split(';').next().unwrap_or(""), 16)
                .map_err(|_| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid HTTP chunk size")
                })?;
            if count == 0 {
                loop {
                    line.clear();
                    self.inner.read_line(&mut line)?;
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                }
                self.finished = true;
                return Ok(0);
            }
            self.remaining = count;
        }
        let limit = out.len().min(self.remaining);
        let count = self.inner.read(&mut out[..limit])?;
        if count == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated HTTP chunk",
            ));
        }
        self.remaining -= count;
        if self.remaining == 0 {
            let mut crlf = [0; 2];
            self.inner.read_exact(&mut crlf)?;
            if crlf != *b"\r\n" {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid HTTP chunk terminator",
                ));
            }
        }
        Ok(count)
    }
}

#[derive(Default)]
struct SseParser {
    pending: Vec<u8>,
    data: String,
}

fn parse_sse_json(data: &str) -> Result<Value, WorkerError> {
    serde_json::from_str(data)
        .map_err(|e| WorkerError::Model(format!("malformed Splash SSE JSON: {e}")))
}

impl SseParser {
    fn push(&mut self, bytes: &[u8]) -> Result<Vec<String>, WorkerError> {
        self.pending.extend_from_slice(bytes);
        let mut events = Vec::new();
        while let Some(pos) = self.pending.iter().position(|b| *b == b'\n') {
            let mut line = self.pending.drain(..=pos).collect::<Vec<_>>();
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            let line = std::str::from_utf8(&line)
                .map_err(|e| WorkerError::Model(format!("invalid UTF-8 in Splash SSE: {e}")))?;
            if line.is_empty() {
                if !self.data.is_empty() {
                    events.push(self.data.trim_end_matches('\n').to_owned());
                    self.data.clear();
                }
            } else if let Some(value) = line.strip_prefix("data:") {
                self.data.push_str(value.strip_prefix(' ').unwrap_or(value));
                self.data.push('\n');
            } else if line.starts_with("event: error") {
                return Err(WorkerError::Model("Splash SSE error event".into()));
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    fn reply(stream: &mut TcpStream, body: &str) {
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        )
        .unwrap();
    }

    fn mock_executor(tokenizer_body: &'static str) -> SplashExecutor {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for response in [
                r#"{"model":"mock-inkling","ready":true,"maximum_context_tokens":16384}"#,
                r#"{"data":[{"id":"mock/inkling"}]}"#,
                tokenizer_body,
            ] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut request = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                request.read_line(&mut line).unwrap();
                loop {
                    line.clear();
                    request.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                }
                reply(&mut stream, response);
            }
        });
        let status = ModelStatus {
            model_name: "inkling".into(),
            model_fingerprint: "pinned".into(),
            state: ModelState::Loading,
            context_limit: 32768,
            top_k_limit: 1024,
            active_run_id: None,
        };
        SplashExecutor::connect(format!("http://{addr}"), status)
            .unwrap()
            .0
    }

    #[test]
    fn mock_http_tokenizer_returns_exact_integer_ids() {
        let executor = mock_executor(r#"{"tokens":[12,345,4294967295]}"#);
        assert_eq!(executor.tokenize("hello").unwrap(), vec![12, 345, u32::MAX]);
        assert_eq!(executor.status.context_limit, 16384);
    }

    #[test]
    fn mock_http_tokenizer_rejects_missing_or_malformed_ids() {
        let missing = mock_executor(r#"{"tokens":[1,"2"]}"#);
        assert!(
            missing
                .tokenize("x")
                .unwrap_err()
                .to_string()
                .contains("malformed token ID")
        );
        let missing = mock_executor(r#"{"ids":[1,2]}"#);
        assert!(
            missing
                .tokenize("x")
                .unwrap_err()
                .to_string()
                .contains("missing integer tokens")
        );
    }

    fn read_json_request(stream: &TcpStream) -> (String, Value) {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut first = String::new();
        reader.read_line(&mut first).unwrap();
        let path = first.split_whitespace().nth(1).unwrap().to_owned();
        let mut length = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some((key, value)) = line.split_once(':')
                && key.eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        (path, value)
    }

    fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
        write!(stream, "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
        stream.write_all(body).unwrap();
    }

    #[test]
    fn mock_http_stream_preserves_history_sampling_usage_and_token_ids() {
        use kaplumba_chat_protocol::{
            CHAT_SCHEMA_VERSION, ChatRecord, MessageRecord, RunAction, RunRequest, SamplingSettings,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let server_requests = requests.clone();
        let server = std::thread::spawn(move || {
            for _ in 0..6 {
                let (mut stream, _) = listener.accept().unwrap();
                let (path, value) = read_json_request(&stream);
                server_requests.lock().unwrap().push((path.clone(), value));
                match path.as_str() {
                    "/status" => send_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        br#"{"model":"mock-inkling","ready":true,"maximum_context_tokens":16384}"#,
                    ),
                    "/v1/models" => send_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        br#"{"data":[{"id":"mock/inkling"}]}"#,
                    ),
                    "/tokenize" => send_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        br#"{"tokens":[11,22]}"#,
                    ),
                    "/v1/chat/completions" => {
                        let events = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"metrics\":{\"request_latency\":{\"ttft_ms\":12,\"stream_tokens_per_second\":75.0}}}\n\ndata: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\ndata: [DONE]\n\n";
                        send_response(&mut stream, "200 OK", "text/event-stream", events);
                    }
                    path => panic!("unexpected endpoint {path}"),
                }
            }
        });

        let status = ModelStatus {
            model_name: "Inkling.gguf".into(),
            model_fingerprint: "pinned-sha".into(),
            state: ModelState::Loading,
            context_limit: 32768,
            top_k_limit: 1024,
            active_run_id: None,
        };
        let (mut executor, _) = SplashExecutor::connect(format!("http://{addr}"), status).unwrap();
        let mut settings = SamplingSettings::default();
        settings.temperature = 0.8;
        settings.top_p = 0.9;
        settings.top_k = 40;
        settings.min_p = 0.02;
        settings.repetition_penalty = 1.05;
        settings.max_new_tokens = 80;
        let mut run = EngineRunRequest {
            command: RunRequest {
                request_id: "request-1".into(),
                chat_id: "chat-1".into(),
                expected_revision: 3,
                action: RunAction::Send,
                target_message_id: None,
                text: Some("hello".into()),
            },
            chat: ChatRecord {
                schema_version: CHAT_SCHEMA_VERSION,
                id: "chat-1".into(),
                revision: 4,
                title: "test".into(),
                title_is_user_set: false,
                created_at_ms: 1,
                updated_at_ms: 1,
                model_fingerprint: "pinned-sha".into(),
                tokenizer_fingerprint: "remote-tokenizer".into(),
                system_prompt: "be concise".into(),
                system_prompt_locked: false,
                settings,
                messages: vec![
                    MessageRecord {
                        id: "user-1".into(),
                        role: Role::User,
                        content: "hello".into(),
                        token_ids: vec![],
                    },
                    MessageRecord {
                        id: "assistant-1".into(),
                        role: Role::Assistant,
                        content: String::new(),
                        token_ids: vec![],
                    },
                ],
                turns: vec![],
            },
            assistant_message_id: "assistant-1".into(),
            resolved_seed: 123,
        };
        executor.validate(&mut run).unwrap();
        let mut events = Vec::new();
        let summary = executor
            .execute(run, &AtomicBool::new(false), &mut |event| {
                events.push(event);
                Ok(())
            })
            .unwrap();
        server.join().unwrap();

        assert_eq!(summary.status, TurnStatus::Completed);
        assert!(
            events
                .iter()
                .any(|event| matches!(event, WorkerEvent::Delta { text, .. } if text == "hi"))
        );
        assert!(events.iter().any(|event| matches!(event, WorkerEvent::FinalTokens { user_token_ids, assistant_token_ids } if user_token_ids == &[11, 22] && assistant_token_ids == &[11, 22])));
        assert!(events.iter().any(|event| matches!(event, WorkerEvent::Stats { decode_tokens_per_second: Some(rate), .. } if (*rate - 75.0).abs() < 1e-9)));
        let requests = requests.lock().unwrap();
        let (path, payload) = requests
            .iter()
            .find(|(path, _)| path == "/v1/chat/completions")
            .unwrap();
        assert_eq!(path, "/v1/chat/completions");
        assert_eq!(
            payload["messages"][0],
            json!({"role":"system","content":"be concise"})
        );
        assert_eq!(
            payload["messages"][1],
            json!({"role":"user","content":"hello"})
        );
        assert!((payload["temperature"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert!((payload["top_p"].as_f64().unwrap() - 0.9).abs() < 1e-6);
        assert_eq!(payload["top_k"], 40);
        assert!((payload["min_p"].as_f64().unwrap() - 0.02).abs() < 1e-6);
        assert!((payload["repetition_penalty"].as_f64().unwrap() - 1.05).abs() < 1e-6);
        assert_eq!(payload["max_tokens"], 80);
        assert_eq!(payload["seed"], 123);
        assert_eq!(payload["stream_options"]["include_usage"], true);
        assert_eq!(payload["model"], "mock/inkling");
        assert_eq!(payload["reasoning_effort"], "none");
    }

    #[test]
    fn cancellation_drops_the_active_splash_connection() {
        use kaplumba_chat_protocol::{
            CHAT_SCHEMA_VERSION, ChatRecord, MessageRecord, RunAction, RunRequest,
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let upstream_closed = Arc::new(AtomicBool::new(false));
        let closed = upstream_closed.clone();
        let server = std::thread::spawn(move || {
            let (mut status, _) = listener.accept().unwrap();
            let _ = read_json_request(&status);
            send_response(
                &mut status,
                "200 OK",
                "application/json",
                br#"{"model":"mock","ready":true,"maximum_context_tokens":16384}"#,
            );

            let (mut models, _) = listener.accept().unwrap();
            let _ = read_json_request(&models);
            send_response(
                &mut models,
                "200 OK",
                "application/json",
                br#"{"data":[{"id":"mock/inkling"}]}"#,
            );

            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_json_request(&stream);
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n")
                .unwrap();
            stream.flush().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut byte = [0];
            let _ = stream.read(&mut byte);
            closed.store(true, Ordering::Release);
        });
        let status = ModelStatus {
            model_name: "mock".into(),
            model_fingerprint: "pinned".into(),
            state: ModelState::Loading,
            context_limit: 32768,
            top_k_limit: 1024,
            active_run_id: None,
        };
        let (mut executor, _) = SplashExecutor::connect(format!("http://{addr}"), status).unwrap();
        let run = EngineRunRequest {
            command: RunRequest {
                request_id: "cancel".into(),
                chat_id: "chat".into(),
                expected_revision: 1,
                action: RunAction::Send,
                target_message_id: None,
                text: Some("hello".into()),
            },
            chat: ChatRecord {
                schema_version: CHAT_SCHEMA_VERSION,
                id: "chat".into(),
                revision: 1,
                title: "test".into(),
                title_is_user_set: false,
                created_at_ms: 1,
                updated_at_ms: 1,
                model_fingerprint: "pinned".into(),
                tokenizer_fingerprint: "tok".into(),
                system_prompt: String::new(),
                system_prompt_locked: false,
                settings: Default::default(),
                messages: vec![
                    MessageRecord {
                        id: "user".into(),
                        role: Role::User,
                        content: "hello".into(),
                        token_ids: vec![1],
                    },
                    MessageRecord {
                        id: "assistant".into(),
                        role: Role::Assistant,
                        content: String::new(),
                        token_ids: vec![],
                    },
                ],
                turns: vec![],
            },
            assistant_message_id: "assistant".into(),
            resolved_seed: 9,
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_signal = cancelled.clone();
        let signal_thread = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(250));
            cancel_signal.store(true, Ordering::Release);
        });
        let result = executor.execute(run, &cancelled, &mut |_| Ok(()));
        signal_thread.join().unwrap();
        server.join().unwrap();
        assert_eq!(result.unwrap_err(), WorkerError::Cancelled);
        assert!(upstream_closed.load(Ordering::Acquire));
    }
    #[test]
    fn sse_parser_handles_boundaries_and_multiple_deltas() {
        let mut p = SseParser::default();
        assert!(
            p.push(b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\r\n\r")
                .unwrap()
                .is_empty()
        );
        let events = p
            .push(b"\ndata: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\ndata: [DONE]\n\n")
            .unwrap();
        assert_eq!(events.len(), 3);
    }

    #[test]
    fn empty_completion_can_terminate_with_done() {
        let mut parser = SseParser::default();
        assert_eq!(parser.push(b"data: [DONE]\n\n").unwrap(), ["[DONE]"]);
    }
    #[test]
    fn malformed_sse_json_is_diagnosable() {
        let error = parse_sse_json("{").unwrap_err();
        assert!(error.to_string().contains("malformed Splash SSE JSON"));
    }
    #[test]
    fn token_ids_reject_negative_or_overflow() {
        for v in [json!(-1), json!(u64::MAX)] {
            assert!(v.as_u64().and_then(|n| u32::try_from(n).ok()).is_none());
        }
    }

    #[test]
    fn chunked_http_body_decodes_across_small_reads() {
        let input = b"4\r\ntest\r\n3\r\n123\r\n0\r\n\r\n";
        let mut reader = ChunkedReader::new(std::io::Cursor::new(input), true);
        let mut output = Vec::new();
        let mut small = [0; 2];
        loop {
            let n = reader.read(&mut small).unwrap();
            if n == 0 {
                break;
            }
            output.extend_from_slice(&small[..n]);
        }
        assert_eq!(output, b"test123");
    }

    #[test]
    fn splash_connection_rejects_a_model_that_is_still_loading() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_json_request(&stream);
            send_response(
                &mut stream,
                "200 OK",
                "application/json",
                br#"{"ready":false}"#,
            );
        });
        let status = ModelStatus {
            model_name: "inkling".into(),
            model_fingerprint: "pinned".into(),
            state: ModelState::Loading,
            context_limit: 32768,
            top_k_limit: 1024,
            active_run_id: None,
        };
        let error = match SplashExecutor::connect(format!("http://{addr}"), status) {
            Ok(_) => panic!("Splash connect must reject a loading model"),
            Err(error) => error,
        };
        server.join().unwrap();
        assert!(error.contains("not ready"));
    }
}
