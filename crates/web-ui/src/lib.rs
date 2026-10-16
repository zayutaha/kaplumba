#[cfg(target_arch = "wasm32")]
use yew::Renderer;

#[cfg(target_arch = "wasm32")]
mod app;

#[allow(dead_code)]
mod components;
#[allow(dead_code)]
mod markdown;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    Renderer::<app::App>::new().render();
}

#[cfg(not(target_arch = "wasm32"))]
pub fn start() {}
