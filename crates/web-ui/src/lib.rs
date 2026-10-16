#[cfg(target_arch = "wasm32")]
use yew::Renderer;

#[cfg(target_arch = "wasm32")]
mod app;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod state;
#[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
mod transport;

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
