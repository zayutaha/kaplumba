//! Rust-only WebDriver smoke/evidence runner. Start `mock_web` first.

use base64::Engine as _;
use serde_json::{Value, json};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

struct DriverProcess(Child);

impl Drop for DriverProcess {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn main() -> Result<(), String> {
    let base_url = env::args()
        .nth(1)
        .unwrap_or_else(|| "http://127.0.0.1:3300".into());
    let driver_bin = env::var("CHROMEDRIVER_BIN").unwrap_or_else(|_| "chromedriver".into());
    let child = Command::new(driver_bin)
        .arg("--port=9516")
        .arg("--log-path=/tmp/chromedriver.log")
        .arg("--verbose")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| format!("start ChromeDriver (set CHROMEDRIVER_BIN): {error}"))?;
    let _driver = DriverProcess(child);
    wait_driver()?;

    let mut options = json!({
        "args": [
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--force-device-scale-factor=1",
            "--window-size=1440,1000",
        ]
    });
    if let Ok(binary) = env::var("CHROME_BIN")
        && !binary.is_empty()
    {
        options["binary"] = json!(binary);
    }
    let session = call(
        "POST",
        "/session",
        Some(
            json!({"capabilities":{"alwaysMatch":{"browserName":"chrome","pageLoadStrategy":"normal","goog:chromeOptions":options}}}),
        ),
    )?;
    let session_id = session
        .get("sessionId")
        .or_else(|| {
            session
                .get("value")
                .and_then(|value| value.get("sessionId"))
        })
        .and_then(Value::as_str)
        .ok_or_else(|| format!("ChromeDriver did not return a session ID: {session}"))?
        .to_owned();
    let session_root = format!("/session/{session_id}");
    let result = run_browser(&session_root, &base_url);
    let _ = call("DELETE", &session_root, None);
    result
}

fn run_browser(session: &str, base_url: &str) -> Result<(), String> {
    let evidence_dir = env::var_os("KAPLUMBA_EVIDENCE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../spec/local-chat-ui/evidence/browser")
        });
    fs::create_dir_all(&evidence_dir)
        .map_err(|error| format!("create {}: {error}", evidence_dir.display()))?;

    let chat_url = if base_url.ends_with("/chat") {
        base_url.to_string()
    } else {
        format!("{base_url}/chat")
    };
    call(
        "POST",
        &format!("{session}/url"),
        Some(json!({"url":chat_url})),
    )?;
    thread::sleep(Duration::from_secs(3));
    wait_for(
        session,
        "document.body && document.body.innerText.includes('What’s on your mind today?')",
        20,
    )?;
    execute(
        session,
        "window.__caught_errors = []; window.addEventListener('error', e => window.__caught_errors.push(String(e.error ? (e.error.stack || e.error.message) : e.message))); window.addEventListener('unhandledrejection', e => window.__caught_errors.push(String(e.reason ? (e.reason.stack || e.reason.message) : e.reason))); return true;",
    )?;

    for (name, width, height) in [
        ("desktop", 1440, 1000),
        ("tablet", 768, 1024),
        ("mobile", 360, 800),
    ] {
        call(
            "POST",
            &format!("{session}/window/rect"),
            Some(json!({"x":0,"y":0,"width":width,"height":height})),
        )?;
        thread::sleep(Duration::from_millis(250));
        save_screenshot(session, &evidence_dir.join(format!("{name}.png")))?;
        let errs = execute(
            session,
            "return (window.__caught_errors && window.__caught_errors.length) ? window.__caught_errors.join('\\n---\\n') : null;",
        )?;
        if !errs.is_null() {
            return Err(format!("Page crashed during {name} capture: {errs}"));
        }
    }

    call(
        "POST",
        &format!("{session}/window/rect"),
        Some(json!({"x":0,"y":0,"width":1440,"height":1000})),
    )?;
    thread::sleep(Duration::from_millis(250));

    let err_msg = execute(
        session,
        "const btn = Array.from(document.querySelectorAll('button')).find(b => b.innerText.includes('Show Error')); if (btn) { btn.click(); return 'clicked'; } return null;",
    )?;
    if !err_msg.is_null() {
        thread::sleep(Duration::from_millis(500));
        let console_errs = execute(
            session,
            "return (window.__last_console_errors && window.__last_console_errors.length) ? window.__last_console_errors.slice(-20).join('\\n===LOG===\\n') : 'no console errors';",
        )?;
        return Err(format!("Page crashed: {console_errs}"));
    }

    call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(
            json!({"script":"document.querySelector('.new-chat').click(); return true;","args":[]}),
        ),
    )?;
    wait_for(
        session,
        "document.querySelector('button[aria-label=\"Open sampling settings\"]:not(:disabled)') !== null",
        10,
    )?;
    call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(
            json!({"script":"document.querySelector('button[aria-label=\"Open sampling settings\"]').click(); return true;","args":[]}),
        ),
    )?;
    wait_for(session, "document.querySelector('.settings') !== null", 5)?;
    let settings = execute(
        session,
        "return [...document.querySelectorAll('.field')].map(e => e.innerText).join('|')",
    )?;
    let settings = settings.as_str().unwrap_or_default();
    for expected in [
        "Temperature",
        "Top P",
        "Top K",
        "Min P",
        "Repetition penalty",
        "Max new tokens",
        "System prompt",
    ] {
        if !settings.contains(expected) {
            return Err(format!("sampling panel is missing {expected}: {settings}"));
        }
    }
    save_screenshot(session, &evidence_dir.join("sampling.png"))?;

    set_message(session, "browser acceptance")?;
    call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(
            json!({"script":"document.querySelector('button[aria-label=\"Close sampling settings\"]').click(); document.querySelector('button[aria-label=\"Send message\"]').click(); return true;","args":[]}),
        ),
    )?;
    wait_for(
        session,
        "document.body.innerText.includes('Local preview response to: browser acceptance') && document.querySelector('button[aria-label=\"Stop generation\"]') === null",
        20,
    )?;
    save_screenshot(session, &evidence_dir.join("conversation.png"))?;

    // Use the fake server's deliberately slow response so the WebSocket remains
    // active while the owned mock server is terminated. This forces a real TCP
    // close and verifies the client stops waiting instead of staying busy.
    set_message(session, "[[socket-loss]]")?;
    call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(
            json!({"script":"document.querySelector('button[aria-label=\"Send message\"]').click(); return true;","args":[]}),
        ),
    )?;
    wait_for(
        session,
        "document.querySelector('button[aria-label=\"Stop generation\"]') !== null",
        10,
    )?;
    let server_pid = env::var("KAPLUMBA_MOCK_SERVER_PID")
        .map_err(|_| "set KAPLUMBA_MOCK_SERVER_PID to the owned preview server PID".to_owned())?
        .parse::<libc::pid_t>()
        .map_err(|error| format!("invalid mock server PID: {error}"))?;
    // SAFETY: the browser-smoke script starts this exact process and provides
    // its PID; no unrelated process is selected or signaled.
    if unsafe { libc::kill(server_pid, libc::SIGTERM) } != 0 {
        return Err(format!(
            "could not stop owned preview server PID {server_pid}"
        ));
    }
    wait_for(
        session,
        "document.querySelector('button[aria-label=\"Stop generation\"]') === null && document.querySelector('.api-error') !== null",
        10,
    )?;
    save_screenshot(session, &evidence_dir.join("socket-loss.png"))?;

    println!(
        "browser smoke passed; screenshots: {}",
        evidence_dir.display()
    );
    Ok(())
}

fn set_message(session: &str, message: &str) -> Result<(), String> {
    call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(json!({
            "script":"const e = document.querySelector('textarea.aui-composer-input') || document.querySelector('textarea[aria-label*=\"Message\"]') || document.querySelector('textarea'); if (!e) throw new Error('composer textarea not found'); Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set.call(e,arguments[0]); e.dispatchEvent(new Event('input',{bubbles:true})); e.dispatchEvent(new Event('change',{bubbles:true})); return true;",
            "args":[message]
        })),
    )?;
    Ok(())
}

fn wait_for(session: &str, condition: &str, seconds: u64) -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    loop {
        if execute(session, &format!("return Boolean({condition})"))?.as_bool() == Some(true) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let body = execute(session, "return document.body.innerText")?;
            return Err(format!(
                "timed out waiting for browser condition; body={body}"
            ));
        }
        thread::sleep(Duration::from_millis(100));
    }
}

fn execute(session: &str, script: &str) -> Result<Value, String> {
    let response = call(
        "POST",
        &format!("{session}/execute/sync"),
        Some(json!({"script":script,"args":[]})),
    )?;
    Ok(response.get("value").cloned().unwrap_or(Value::Null))
}

fn cdp(session: &str, command: &str, parameters: Value) -> Result<(), String> {
    call(
        "POST",
        &format!("{session}/goog/cdp/execute"),
        Some(json!({"cmd":command,"params":parameters})),
    )?;
    Ok(())
}

fn save_screenshot(session: &str, path: &std::path::Path) -> Result<(), String> {
    let response = call("GET", &format!("{session}/screenshot"), None)?;
    let encoded = response
        .get("value")
        .and_then(Value::as_str)
        .ok_or_else(|| "WebDriver screenshot response has no base64 value".to_owned())?;
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .map_err(|error| format!("decode screenshot: {error}"))?;
    fs::write(path, bytes).map_err(|error| format!("write {}: {error}", path.display()))
}

fn wait_driver() -> Result<(), String> {
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if TcpStream::connect("127.0.0.1:9516").is_ok() {
            return Ok(());
        }
        thread::sleep(Duration::from_millis(50));
    }
    Err("ChromeDriver did not listen on 127.0.0.1:9516".into())
}

fn call(method: &str, path: &str, body: Option<Value>) -> Result<Value, String> {
    let address = "127.0.0.1:9516"
        .to_socket_addrs()
        .map_err(|error| error.to_string())?
        .next()
        .ok_or_else(|| "could not resolve ChromeDriver address".to_owned())?;
    let payload = body
        .map(|value| serde_json::to_vec(&value).map_err(|error| error.to_string()))
        .transpose()?
        .unwrap_or_default();
    eprintln!("WD call: {method} {path}");
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(3))
        .map_err(|error| format!("connect ChromeDriver: {error}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|error| error.to_string())?;
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:9516\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        payload.len()
    )
    .and_then(|()| stream.write_all(&payload))
    .map_err(|error| format!("write WebDriver request: {error}"))?;
    let mut reader = BufReader::new(stream);
    let mut header_bytes = Vec::new();
    loop {
        let mut line = Vec::new();
        reader
            .read_until(b'\n', &mut line)
            .map_err(|error| format!("read WebDriver headers: {error}"))?;
        if line.is_empty() {
            return Err("ChromeDriver closed before returning HTTP headers".into());
        }
        header_bytes.extend_from_slice(&line);
        if line == b"\r\n" {
            break;
        }
    }
    let headers = String::from_utf8_lossy(&header_bytes);
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| "ChromeDriver response has no HTTP status".to_owned())?;
    let body = if headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        let mut encoded = Vec::new();
        reader
            .read_to_end(&mut encoded)
            .map_err(|error| format!("read chunked WebDriver response: {error}"))?;
        decode_chunked(&encoded)?
    } else {
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().ok())
                    .flatten()
            })
            .ok_or_else(|| "ChromeDriver response has no Content-Length".to_owned())?;
        let mut body = vec![0; content_length];
        reader
            .read_exact(&mut body)
            .map_err(|error| format!("read WebDriver response body: {error}"))?;
        body
    };
    let parsed: Value = serde_json::from_slice(&body).map_err(|error| {
        format!(
            "parse WebDriver response ({status}): {error}: {}",
            String::from_utf8_lossy(&body)
        )
    })?;
    if !(200..300).contains(&status)
        || parsed
            .get("value")
            .is_some_and(|value| value.get("error").is_some())
    {
        return Err(format!(
            "WebDriver {method} {path} failed ({status}): {parsed}"
        ));
    }
    Ok(parsed)
}

fn decode_chunked(mut input: &[u8]) -> Result<Vec<u8>, String> {
    let mut output = Vec::new();
    loop {
        let line_end = input
            .windows(2)
            .position(|window| window == b"\r\n")
            .ok_or_else(|| "malformed chunked response size".to_owned())?;
        let size = usize::from_str_radix(
            std::str::from_utf8(&input[..line_end]).map_err(|error| error.to_string())?,
            16,
        )
        .map_err(|error| error.to_string())?;
        input = &input[line_end + 2..];
        if size == 0 {
            return Ok(output);
        }
        if input.len() < size + 2 || &input[size..size + 2] != b"\r\n" {
            return Err("truncated chunked response".into());
        }
        output.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
}
