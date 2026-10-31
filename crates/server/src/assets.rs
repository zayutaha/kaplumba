use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::Response;

include!(concat!(env!("OUT_DIR"), "/embedded_assets.rs"));

pub async fn serve(uri: axum::http::Uri) -> Response {
    let requested = uri.path().trim_start_matches('/');
    let path = if requested.is_empty() {
        "index.html"
    } else {
        requested
    };
    let (mime, bytes) =
        if let Some((_, mime, bytes)) = EMBEDDED_ASSETS.iter().find(|(name, _, _)| *name == path) {
            (*mime, *bytes)
        } else if !path.contains('.') && !path.starts_with("api/") {
            let Some((_, mime, bytes)) = EMBEDDED_ASSETS
                .iter()
                .find(|(name, _, _)| *name == "index.html")
            else {
                return Response::builder()
                    .status(StatusCode::NOT_FOUND)
                    .body(Body::from("Not found"))
                    .expect("static response is valid");
            };
            (*mime, *bytes)
        } else {
            return Response::builder()
                .status(StatusCode::NOT_FOUND)
                .body(Body::from("Not found"))
                .expect("static response is valid");
        };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, HeaderValue::from_static(mime))
        .header(
            header::X_CONTENT_TYPE_OPTIONS,
            HeaderValue::from_static("nosniff"),
        )
        .body(Body::from(bytes))
        .expect("asset response is valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn serves_index_and_returns_not_found_for_unknown_assets() {
        let index = serve(axum::http::Uri::from_static("/")).await;
        assert_eq!(index.status(), StatusCode::OK);
        assert_eq!(
            index.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );
        let body = axum::body::to_bytes(index.into_body(), usize::MAX)
            .await
            .unwrap();
        assert!(
            std::str::from_utf8(&body)
                .unwrap()
                .contains("<title>Kaplumba</title>")
        );

        let chat = serve(axum::http::Uri::from_static("/chat")).await;
        assert_eq!(chat.status(), StatusCode::OK);
        assert_eq!(
            chat.headers().get(header::CONTENT_TYPE).unwrap(),
            "text/html; charset=utf-8"
        );

        let missing = serve(axum::http::Uri::from_static("/missing.js")).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn api_router_fallback_serves_embedded_ui() {
        use axum::body::to_bytes;
        use kaplumba_chat_protocol::{ModelState, ModelStatus};
        use tower::ServiceExt;

        let directory = tempfile::tempdir().unwrap();
        let store = crate::store::ChatStore::open(directory.path()).unwrap();
        let state = crate::api::ApiState::new(
            store,
            ModelStatus {
                model_name: "fixture".into(),
                model_fingerprint: "model".into(),
                state: ModelState::Ready,
                context_limit: 8192,
                top_k_limit: 256,
                active_run_id: None,
            },
            "tokenizer".into(),
            3000,
        );
        let response = crate::api::router(state)
            .oneshot(
                axum::http::Request::builder()
                    .uri("/")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert!(
            std::str::from_utf8(&body)
                .unwrap()
                .contains("<title>Kaplumba</title>")
        );
    }

    #[test]
    fn generated_asset_map_has_root_document_and_unique_paths() {
        assert!(
            EMBEDDED_ASSETS.iter().any(|(path, mime, bytes)| {
                *path == "index.html" && mime.starts_with("text/html") && !bytes.is_empty()
            }),
            "embedded UI must include a non-empty index.html"
        );
        for (index, (path, _, _)) in EMBEDDED_ASSETS.iter().enumerate() {
            assert!(!path.starts_with('/'));
            assert!(!path.split('/').any(|part| part == ".."));
            assert!(
                EMBEDDED_ASSETS[index + 1..]
                    .iter()
                    .all(|(other, _, _)| other != path),
                "duplicate embedded path {path}"
            );
        }
    }
}
