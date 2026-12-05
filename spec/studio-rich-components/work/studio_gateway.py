"""Serve the Studio web page in front of any OpenAI-compatible backend (llama-server, …).

Splash serves studio.html itself. Models Splash's engine does not run (for example Inkling 2,
through upstream llama.cpp's llama-server) get the same page, tools and API shape from this
gateway: it serves the page and studio-assets, /studio/tools and /studio/tool (studio_tools.py),
/status and /v1/models in Splash's shape (with capabilities read from the model's chat template),
and streams /v1/chat/completions and /apply-template through to the backend, renaming the few
sampling fields llama-server spells differently. Standard library only.

usage: python3 -m server.studio_gateway --backend http://127.0.0.1:18832 [--backend-kind llama|splash]
       [--port 18821] [--model-name NAME]
"""
import argparse, hashlib, http.client, ipaddress, json, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import studio_pdf, studio_tools
from .errors import APIError

HERE = Path(__file__).parent
ASSETS = HERE / "studio-assets"
TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".json": "application/json",
         ".webp": "image/webp", ".png": "image/png", ".woff2": "font/woff2", ".html": "text/html; charset=utf-8"}
# Splash's names -> llama-server's names
RENAME = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
PRIVATE = ("_splash_prefill_only", "_splash_prefill_tokens", "_splash_token_ids")


class Backend:
    def __init__(self, url, name, kind="llama"):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.name, self.kind = u.hostname, u.port or 80, name, kind
        self._caps = None; self._caps_name = None; self._ctx = None; self.record = None; self._lock = threading.Lock()

    def request(self, method, path, body=None, timeout=600):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request(method, path, body=json.dumps(body).encode() if body is not None else None,
                  headers={"Content-Type": "application/json"} if body is not None else {})
        r = c.getresponse(); r._conn = c
        return r

    def json(self, method, path, body=None, timeout=10):
        r = self.request(method, path, body, timeout)
        try:
            return r.status, json.loads(r.read() or b"{}")
        finally:
            r._conn.close()

    def ready(self):
        try:
            if self.kind == "splash":
                code, status = self.json("GET", "/status", timeout=3)
                return code == 200 and status.get("ready") is True
            return self.json("GET", "/health", timeout=3)[0] == 200
        except OSError:
            return False

    def served_name(self):
        """The model id the backend serves right now. The gateway never trusts a configured name alone: the id
        the backend reports is the only one it sends, so the page, the gateway and the engine always agree.
        --model-name is only a preference when the backend serves several models. Not cached, so a backend
        that restarts with another model is picked up on the next request."""
        code, response = self.json("GET", "/v1/models", timeout=5)
        records = [m for m in (response.get("data") or []) if isinstance(m, dict) and m.get("id")] if code == 200 else []
        if not records:
            raise OSError("the backend reports no served model")
        chosen = next((m for m in records if m["id"] == self.name), records[0])
        self.record = chosen   # the backend's own description: its id, limits and modalities
        return chosen["id"]

    def props(self):
        """Context length and capabilities, cached from backend metadata."""
        name = self.served_name()
        with self._lock:
            if self.kind == "splash" or (self._caps is not None and self._caps_name != name):
                # Splash's capabilities can change with a restart of the same model name (for example a vision
                # projector added), so they are read again on each request rather than kept.
                self._caps = None
            self._caps_name = name
            if self._caps is None:
                if self.kind == "splash":
                    code, status = self.json("GET", "/status")
                    if code != 200 or status.get("ready") is not True:
                        raise OSError("Splash is not ready")
                    code, response = self.json("GET", "/v1/models")
                    models = response.get("data") or []
                    if code != 200 or not models:
                        raise OSError("Splash did not report a served model")
                    model = next((item for item in models if item.get("id") == name), models[0])
                    reasoning = model.get("reasoning") or {}
                    self._ctx = int(status.get("maximum_context_tokens") or model.get("max_model_len") or 16384)
                    self._caps = {
                        "thinking": bool(reasoning.get("thinks")),
                        "reasoning_effort": bool(reasoning.get("efforts")),
                        "tools": bool(model.get("tools", True)),
                        "vision": bool(model.get("vision")),
                        "message_boundary": None,
                    }
                    return self._ctx, self._caps
                _, p = self.json("GET", "/props")
                tmpl = p.get("chat_template", "") or ""
                self._ctx = (p.get("default_generation_settings") or {}).get("n_ctx") or p.get("n_ctx") or 16384
                self._caps = {
                    "thinking": any(s in tmpl for s in ("enable_thinking", "reasoning_effort", "content_thinking", "<think>")),
                    "reasoning_effort": "reasoning_effort" in tmpl,
                    "tools": "tools" in tmpl,
                    "vision": bool((p.get("modalities") or {}).get("vision")),
                    "message_boundary": "<|end_message|>" if "<|end_message|>" in tmpl else None,
                }
            return self._ctx, self._caps


def translate(body, backend_kind="llama"):
    if backend_kind == "splash":
        return dict(body)
    body = {RENAME.get(k, k): v for k, v in body.items() if k not in PRIVATE or k == "_splash_prefill_only"}
    if body.pop("_splash_prefill_only", False):
        # A warm-up: process the prompt into the backend's cache and generate nothing.
        body["max_tokens"] = 0; body["n_predict"] = 0
    body.setdefault("cache_prompt", True)
    return body


def trace(path, body):
    """One log line per forwarded chat request: a short hash of every message, so two requests that should share a
    prompt prefix can be compared by eye (a differing early hash is why the engine's prefix cache misses)."""
    try:
        h = lambda x: hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:8]
        msgs = [(m.get("role"), h(m), sum(1 for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url") if isinstance(m.get("content"), list) else 0) for m in body.get("messages", [])]
        flags = h({k: body.get(k) for k in ("chat_template_kwargs", "reasoning_effort", "cache_salt")})
        imgs = h([p.get("image_url", {}).get("url") for m in body.get("messages", []) if isinstance(m.get("content"), list) for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"])
        print(time.strftime("%H:%M:%S"), path, "msgs(role,hash,images)", msgs, "tools", h(body.get("tools")), "flags", flags, "images", imgs,
              "stream", body.get("stream"), "max_tokens", body.get("max_tokens"), flush=True)
    except Exception:
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SplashStudioGateway"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, data, ctype, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers(); self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _same_origin(self):
        """Refuse other sites and DNS-rebound hosts (as Splash's validate_headers does).
        --open-access turns this off: any host and any origin may connect (insecure, on purpose)."""
        if getattr(self.server, "open_access", False):
            return True
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            try:
                o = urllib.parse.urlsplit(origin)
                if o.hostname not in ("127.0.0.1", "localhost", "::1") or o.port != self.server.server_address[1]:
                    return False
            except ValueError:
                return False
        return True

    def do_GET(self):
        if not self._same_origin():
            return self._json(403, {"error": {"message": "forbidden"}})
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            return self._send(200, (HERE / "studio.html").read_bytes(), TYPES[".html"], {"Cache-Control": "no-store", "Pragma": "no-cache", "Expires": "0"})
        if path == "/favicon.ico":
            return self._send(200, (ASSETS / "favicon.png").read_bytes(), "image/png")
        if path.startswith("/studio-assets/"):
            f = (ASSETS / path.removeprefix("/studio-assets/")).resolve()
            if ASSETS.resolve() in f.parents and f.suffix in TYPES and f.is_file():
                return self._send(200, f.read_bytes(), TYPES[f.suffix], {"Cache-Control": "no-store", "Pragma": "no-cache", "Expires": "0"})
            return self._json(404, {"error": {"message": "not found"}})
        be = self.server.backend
        if path == "/health":
            return self._json(200, {"status": "ok"})
        if path in ("/status", "/ready"):
            ready = be.ready()
            try:
                ctx = be.props()[0] if ready else None
            except (OSError, ValueError, KeyError):
                ready = False; ctx = None
            return self._json(200, {"ready": ready, "maximum_context_tokens": ctx,
                                    "backend": "splash" if be.kind == "splash" else "llama-server"})
        if path == "/studio/tools":
            return self._json(200, studio_tools.info())
        if path == "/studio/skills":
            try:
                return self._json(200, {"skills": studio_tools.skills_list()})
            except (OSError, ValueError) as error:
                return self._json(500, {"error": {"message": str(error)}})
        if path.startswith("/studio/skills/"):
            raw_id = path[len("/studio/skills/"):]
            if not raw_id or "/" in raw_id:
                return self._json(404, {"error": {"message": "not found"}})
            try:
                skill = studio_tools.skill_read(urllib.parse.unquote(raw_id))
                return self._json(200, {"skill": skill})
            except KeyError as error:
                return self._json(404, {"error": {"message": str(error)}})
            except (OSError, ValueError) as error:
                return self._json(400, {"error": {"message": str(error)}})
        if path in ("/v1/models",) or path.startswith("/v1/models/"):
            if not be.ready():
                return self._json(503, {"error": {"message": "model is loading"}})
            ctx, caps = be.props()
            name = be.served_name()
            model = {"id": name, "object": "model", "owned_by": "splash" if be.kind == "splash" else "llama.cpp", "max_model_len": ctx,
                     "context_length": ctx, "capabilities": caps, "limits": (be.record or {}).get("limits"), "family": "Inkling 2" if "inkling" in name.lower() else None}
            return self._json(200, {"object": "list", "data": [model]} if path == "/v1/models" else model)
        return self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self._same_origin():
            return self._json(403, {"error": {"message": "forbidden"}})
        path = urllib.parse.urlsplit(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        if path == "/studio/skills":
            if n > 70 * 1024:
                return self._json(413, {"error": {"message": "skill request exceeds 64 KiB content limit"}})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                skill = studio_tools.skill_create(body)
                return self._json(200, {"skill": skill})
            except (json.JSONDecodeError, UnicodeDecodeError):
                return self._json(400, {"error": {"message": "invalid JSON or UTF-8"}})
            except PermissionError as error:
                return self._json(403, {"error": {"message": str(error)}})
            except (OSError, TypeError, ValueError) as error:
                return self._json(400, {"error": {"message": str(error)}})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json(400, {"error": {"message": "invalid JSON"}})
        if path == "/studio/tool":
            if self.headers.get("X-Splash-Studio") != "1":
                return self._json(403, {"error": {"message": "studio tools answer only the gateway's own page"}})
            return self._json(200, studio_tools.run(body))
        if path in ("/apply-template", "/v1/chat/completions", "/v1/completions") and isinstance(body, dict):
            try:
                body["model"] = self.server.backend.served_name()
            except OSError as error:
                return self._json(503, {"error": {"message": f"model is not ready: {error}"}})
        if path in ("/apply-template", "/v1/chat/completions") and self.server.backend.kind == "splash":
            covers = []
            try:   # PDFs become their pages here (lean: screenshots only where they add something), see studio_pdf.py
                studio_pdf.expand_documents(body, covers)
            except APIError as error:
                return self._json(error.status, {"error": {"message": error.message}})
        if path == "/apply-template":
            if self.server.backend.kind == "splash":
                token_ids = bool(body.pop("_splash_token_ids", False))
                if token_ids:
                    code, rendered = self.server.backend.json("POST", path, body)
                    if code != 200 or not isinstance(rendered.get("prompt"), str):
                        return self._json(code if code >= 400 else 502, {"error": {"message": "Splash template rendering failed"}})
                    code, tokenized = self.server.backend.json(
                        "POST", "/tokenize", {"content": rendered["prompt"], "add_special": False, "parse_special": True}
                    )
                    tokens = tokenized.get("tokens")
                    if code != 200 or not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
                        return self._json(code if code >= 400 else 502, {"error": {"message": "Splash tokenization failed"}})
                    return self._json(200, {"prompt": rendered["prompt"], "prompt_tokens": tokens})
                if covers:   # preflight of attached PDFs: hand back page-1 covers for the composer cards
                    code, rendered = self.server.backend.json("POST", path, body, timeout=120)
                    if code == 200:
                        rendered["covers"] = covers
                    return self._json(code, rendered)
                return self._proxy(path, body)
            if body.pop("_splash_token_ids", False):
                return self._json(400, {"error": {"message": "token ids are a Splash engine feature"}})
            return self._proxy("/apply-template", translate(body, self.server.backend.kind))
        if path in ("/v1/chat/completions", "/v1/completions"):
            trace(path, body)
            return self._proxy(path, translate(body, self.server.backend.kind))
        if path == "/v1/cache/purge" and isinstance(body, dict):
            # A purge affects every Studio chat sharing this engine. Keep this
            # control route loopback-only even when the gateway's public
            # --open-access mode relaxes the normal same-origin guard.
            try:
                local_peer = ipaddress.ip_address(self.client_address[0]).is_loopback
            except ValueError:
                local_peer = False
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            origin = self.headers.get("Origin")
            if not local_peer or host not in ("127.0.0.1", "localhost", "::1"):
                return self._json(403, {"error": {"message": "forbidden"}})
            if origin:
                try:
                    o = urllib.parse.urlsplit(origin)
                    if o.hostname not in ("127.0.0.1", "localhost", "::1") or o.port != self.server.server_address[1]:
                        return self._json(403, {"error": {"message": "forbidden"}})
                except ValueError:
                    return self._json(403, {"error": {"message": "forbidden"}})
            return self._proxy(path, body)
        return self._json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        if not self._same_origin():
            return self._json(403, {"error": {"message": "forbidden"}})
        path = urllib.parse.urlsplit(self.path).path
        prefix = "/studio/skills/"
        raw_id = path[len(prefix):] if path.startswith(prefix) else ""
        if not raw_id or "/" in raw_id:
            return self._json(404, {"error": {"message": "not found"}})
        try:
            studio_tools.skill_delete(urllib.parse.unquote(raw_id))
            return self._json(200, {"ok": True})
        except KeyError as error:
            return self._json(404, {"error": {"message": str(error)}})
        except PermissionError as error:
            return self._json(403, {"error": {"message": str(error)}})
        except (OSError, ValueError) as error:
            return self._json(400, {"error": {"message": str(error)}})

    def _proxy(self, path, body):
        try:
            r = self.server.backend.request("POST", path, body)
        except OSError as e:
            return self._json(503, {"error": {"message": f"backend unavailable: {e}"}})
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass   # Stop: closing the backend connection makes llama-server cancel the request
        finally:
            r._conn.close()
        self.close_connection = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True); ap.add_argument("--port", type=int, default=18821)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--model-name", default="model")
    ap.add_argument("--backend-kind", choices=("llama", "splash"), default="llama")
    ap.add_argument("--open-access", action="store_true",
                    help="INSECURE: accept any Host and Origin, so anyone who can reach the port can use the tools (python, terminal)")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler); srv.daemon_threads = True
    srv.open_access = a.open_access
    srv.backend = Backend(a.backend, a.model_name, a.backend_kind)
    print(f"Studio gateway on http://{a.host}:{a.port}/ -> {a.backend} ({a.backend_kind})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
