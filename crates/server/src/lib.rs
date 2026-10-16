//! Local chat server and durable transcript storage.

pub mod api;
pub mod store;
pub mod worker;

pub async fn serve(listener: tokio::net::TcpListener, state: api::ApiState) -> std::io::Result<()> {
    axum::serve(listener, api::router(state)).await
}
