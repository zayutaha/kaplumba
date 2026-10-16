# Kaplumba local chat

The production browser app is the chat-only React/Vite frontend in `web/chat-ui`.
The Rust CLI embeds its static build, so Node is needed to build the frontend but
not to run it. The app is dark-only and talks to the existing local Rust chat API.

## Build

```sh
scripts/build-web
cargo build --release -p kaplumba-cli --features web
```

The Vite development server can proxy `/api` and WebSocket traffic to a running
Kaplumba server on port 3000:

```sh
cd web/chat-ui
npm ci
npm run dev
```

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
