# Kaplumba local chat

The UI is a dark-only Yew/WebAssembly app served by the Rust CLI on loopback.
The release binary embeds the Trunk output, so serving the app does not need a
separate frontend process or an internet connection.

## Prerequisites

- Rust toolchain for this workspace
- `wasm32-unknown-unknown` Rust target
- Trunk 0.21 or newer
- A supported local model directory

Install the Wasm target and Trunk if needed:

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
```

## Build

Run the complete model-free web checks and create the release binary:

```sh
scripts/check-web
```

To build only the frontend distribution:

```sh
scripts/build-web
```

An ordinary CLI build leaves the web feature disabled and does not require
Trunk, the Wasm target, or a `dist/` directory. The web server and embedded
assets are enabled explicitly with `--features web`.

## Launch

Check GPU availability before starting the model. The model loads in the single
owner thread and can use substantial unified memory.

```sh
scripts/gpuq status
scripts/gpuq try -- ./target/release/kaplumba \
  --serve --model "$HOME/.kaplumba/models/<model-directory>" --port 3000
```

Open `http://127.0.0.1:3000`. Chat history is stored under
`~/.kaplumba/chats/`. Use `scripts/gpuq try --` for model launches; exit 75
means another model process owns the GPU.

For a browser preview without loading a model, build the UI and use the fake
server with the Rust WebDriver smoke runner:

```sh
CHROMEDRIVER_BIN=/path/to/chromedriver \
CHROME_BIN="/path/to/Google Chrome for Testing" \
scripts/browser-smoke
```

The runner starts and stops the fake server, saves desktop/tablet/mobile and
interaction screenshots under `spec/local-chat-ui/evidence/browser/`, and
forces a socket disconnect during a slow preview response. It never loads a
model.
