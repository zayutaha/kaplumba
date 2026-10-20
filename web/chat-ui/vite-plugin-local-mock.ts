// SPDX-License-Identifier: AGPL-3.0-only
// Development-only responses for previewing the upstream Studio UI without its Python API.
import type { Plugin } from "vite";

const health = {
  status: "healthy",
  service: "Kaplumba local UI preview",
  version: "dev-mock",
  chat_only: false,
  device_type: "mac",
  apple_silicon: true,
  hardware_detecting: false,
  native_path_leases_supported: false,
};

function json(response: import("node:http").ServerResponse, body: unknown, status = 200) {
  response.statusCode = status;
  response.setHeader("Content-Type", "application/json; charset=utf-8");
  response.end(JSON.stringify(body));
}

export function localMockPlugin(): Plugin {
  return {
    name: "kaplumba-local-ui-mock",
    apply: "serve",
    transformIndexHtml: {
      order: "pre",
      handler(html) {
        return html.replace(
          "<head>",
          '<head><script>localStorage.setItem("unsloth_auth_token", "kaplumba-dev-preview");</script>',
        );
      },
    },
    configureServer(server) {
      server.middlewares.use((request, response, next) => {
        const path = new URL(request.url ?? "/", "http://localhost").pathname;
        if (path === "/api/health" || path === "/api/liveness") {
          json(response, health);
          return;
        }
        if (path === "/api/settings/pinned-models") {
          json(response, { pinned: [], connected: [], embedding: [] });
          return;
        }
        if (path === "/api/models/list") {
          json(response, {
            models: [{ id: "kaplumba-preview-model", name: "Kaplumba Preview (mock)", is_mlx: true }],
            default_models: ["kaplumba-preview-model"],
          });
          return;
        }
        if (path === "/api/inference/status") {
          json(response, {
            active_model: "kaplumba-preview-model",
            model_identifier: "kaplumba-preview-model",
            is_vision: false,
            is_mlx: true,
            is_local_model: true,
            loading: [],
            loaded: ["kaplumba-preview-model"],
            serving: ["kaplumba-preview-model"],
            serving_checkpoints: ["kaplumba-preview-model"],
            context_length: 8192,
          });
          return;
        }
        if (path === "/api/chat/projects") {
          json(response, { projects: [] });
          return;
        }
        if (path === "/api/hub/local") {
          json(response, {
            models_dir: "",
            lmstudio_dirs: [],
            ollama_dirs: [],
            hermes_dirs: [],
            models: [],
          });
          return;
        }
        if (path === "/api/inference/chat/completions" || path === "/v1/chat/completions") {
          if (request.method !== "POST") {
            json(response, { detail: "POST required" }, 405);
            return;
          }
          let body = "";
          request.setEncoding("utf8");
          request.on("data", (chunk: string) => { body += chunk; });
          request.on("end", () => {
            let prompt = "";
            try {
              const payload = JSON.parse(body) as { messages?: Array<{ role?: string; content?: unknown }> };
              const last = payload.messages?.filter((message) => message.role === "user").at(-1);
              prompt = typeof last?.content === "string" ? last.content : "";
            } catch {
              json(response, { error: { message: "Invalid JSON request" } }, 400);
              return;
            }
            response.statusCode = 200;
            response.setHeader("Content-Type", "text/event-stream; charset=utf-8");
            response.setHeader("Cache-Control", "no-cache");
            const chunk = {
              id: "kaplumba-dev-mock",
              object: "chat.completion.chunk",
              choices: [{ index: 0, delta: { content: `Local mock response to: ${prompt}` }, finish_reason: null }],
            };
            response.write(`data: ${JSON.stringify(chunk)}\n\n`);
            response.end("data: [DONE]\n\n");
          });
          return;
        }
        if (path.startsWith("/api/")) {
          json(response, { detail: `No local UI mock for ${path}` }, 404);
          return;
        }
        next();
      });
    },
  };
}
