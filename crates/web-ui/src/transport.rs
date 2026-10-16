use gloo_net::http::{Request, RequestBuilder, Response};
use kaplumba_chat_protocol::{ApiError, ChatRecord, ModelStatus, SamplingSettings};
use serde::Serialize;
use serde::de::DeserializeOwned;

async fn decode<T: DeserializeOwned>(response: Response) -> Result<T, String> {
    if response.ok() {
        response.json().await.map_err(|error| error.to_string())
    } else {
        let status = response.status();
        let message = response
            .json::<ApiError>()
            .await
            .map(|error| error.message)
            .unwrap_or_else(|_| format!("local server returned HTTP {status}"));
        Err(message)
    }
}

async fn send_json<T: DeserializeOwned>(request: RequestBuilder) -> Result<T, String> {
    let response = request.send().await.map_err(|error| error.to_string())?;
    decode(response).await
}

pub async fn establish_session() -> Result<(), String> {
    let response = Request::get("/api/v1/session")
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if response.ok() {
        Ok(())
    } else {
        Err(format!(
            "local session could not start (HTTP {})",
            response.status()
        ))
    }
}

pub async fn status() -> Result<ModelStatus, String> {
    send_json(Request::get("/api/v1/status")).await
}

pub async fn list_chats() -> Result<Vec<ChatRecord>, String> {
    send_json(Request::get("/api/v1/chats")).await
}

pub async fn get_chat(id: &str) -> Result<ChatRecord, String> {
    send_json(Request::get(&format!("/api/v1/chats/{}", encode_path(id)))).await
}

pub async fn create_chat() -> Result<ChatRecord, String> {
    send_json(Request::post("/api/v1/chats")).await
}

#[derive(Serialize)]
struct RenamePatch<'a> {
    expected_revision: u64,
    title: &'a str,
}

pub async fn rename_chat(id: &str, revision: u64, title: &str) -> Result<ChatRecord, String> {
    let body = RenamePatch {
        expected_revision: revision,
        title,
    };
    let builder = Request::patch(&format!("/api/v1/chats/{}", encode_path(id)))
        .json(&body)
        .map_err(|error| error.to_string())?;
    let response = builder.send().await.map_err(|error| error.to_string())?;
    decode(response).await
}

#[derive(Serialize)]
struct RevisionPatch {
    expected_revision: u64,
}

pub async fn delete_chat(id: &str, revision: u64) -> Result<(), String> {
    let body = RevisionPatch {
        expected_revision: revision,
    };
    let builder = Request::delete(&format!("/api/v1/chats/{}", encode_path(id)))
        .json(&body)
        .map_err(|error| error.to_string())?;
    let response = builder.send().await.map_err(|error| error.to_string())?;
    if response.ok() {
        Ok(())
    } else {
        decode::<serde_json::Value>(response).await.map(|_| ())
    }
}

#[derive(Serialize)]
struct SettingsPatch<'a> {
    expected_revision: u64,
    settings: &'a SamplingSettings,
    system_prompt: Option<&'a str>,
}

pub async fn save_settings(
    id: &str,
    revision: u64,
    settings: &SamplingSettings,
    system_prompt: Option<&str>,
) -> Result<ChatRecord, String> {
    let body = SettingsPatch {
        expected_revision: revision,
        settings,
        system_prompt,
    };
    let builder = Request::patch(&format!("/api/v1/chats/{}", encode_path(id)))
        .json(&body)
        .map_err(|error| error.to_string())?;
    let response = builder.send().await.map_err(|error| error.to_string())?;
    decode(response).await
}

pub fn open_stream() -> Result<gloo_net::websocket::futures::WebSocket, String> {
    let window = web_sys::window().ok_or_else(|| "browser window is unavailable".to_owned())?;
    let location = window.location();
    let protocol = location
        .protocol()
        .map_err(|error| format!("browser protocol: {error:?}"))?;
    let host = location
        .host()
        .map_err(|error| format!("browser host: {error:?}"))?;
    let scheme = if protocol == "https:" { "wss" } else { "ws" };
    gloo_net::websocket::futures::WebSocket::open(&format!("{scheme}://{host}/api/v1/stream"))
        .map_err(|error| error.to_string())
}

pub fn text_message<T: Serialize>(value: &T) -> Result<gloo_net::websocket::Message, String> {
    serde_json::to_string(value)
        .map(gloo_net::websocket::Message::Text)
        .map_err(|error| error.to_string())
}

pub fn parse_stream_event(
    message: gloo_net::websocket::Message,
) -> Result<Option<kaplumba_chat_protocol::StreamEvent>, String> {
    match message {
        gloo_net::websocket::Message::Text(text) => {
            let value: serde_json::Value = serde_json::from_str(&text)
                .map_err(|error| format!("invalid local stream message: {error}"))?;
            if value.get("type").is_some() {
                serde_json::from_value(value)
                    .map(Some)
                    .map_err(|error| format!("invalid local stream event: {error}"))
            } else {
                let error: ApiError = serde_json::from_value(value)
                    .map_err(|error| format!("invalid local stream error: {error}"))?;
                Err(error.message)
            }
        }
        gloo_net::websocket::Message::Bytes(_) => Err("unexpected binary stream event".into()),
    }
}

fn encode_path(value: &str) -> String {
    value
        .bytes()
        .map(|byte| match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (byte as char).to_string()
            }
            _ => format!("%{byte:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod stream_tests {
    use super::parse_stream_event;
    use gloo_net::websocket::Message;
    use kaplumba_chat_protocol::StreamEvent;

    #[test]
    fn parses_ordered_events_and_surface_server_admission_errors() {
        let event = parse_stream_event(Message::Text(
            r#"{"type":"delta","run_id":"r","sequence_start":0,"sequence_end":0,"text":"hi"}"#
                .into(),
        ))
        .unwrap();
        assert!(matches!(
            event,
            Some(StreamEvent::Delta {
                sequence_start: 0,
                sequence_end: 0,
                ..
            })
        ));

        let error = parse_stream_event(Message::Text(
            r#"{"code":"invalid_context","message":"prompt is too long","request_id":null,"details":null}"#.into(),
        ))
        .unwrap_err();
        assert_eq!(error, "prompt is too long");
    }

    #[test]
    fn malformed_or_binary_stream_messages_fail_closed() {
        assert!(parse_stream_event(Message::Text("not json".into())).is_err());
        assert!(parse_stream_event(Message::Bytes(vec![1, 2, 3])).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::encode_path;

    #[test]
    fn path_segment_encoding_prevents_slash_and_query_injection() {
        assert_eq!(encode_path("chat/one?x=2"), "chat%2Fone%3Fx%3D2");
        assert_eq!(encode_path("abc-_.~09"), "abc-_.~09");
    }
}
