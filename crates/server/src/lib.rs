//! Local chat server and durable transcript storage.

pub mod api;
#[cfg(feature = "embedded-assets")]
pub mod assets;
pub mod splash_executor;
pub mod store;
pub mod studio_models;
pub mod worker;

pub async fn serve(listener: tokio::net::TcpListener, state: api::ApiState) -> std::io::Result<()> {
    axum::serve(listener, api::router(state)).await
}
