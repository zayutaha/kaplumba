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
import argparse, base64, copy, hashlib, http.client, ipaddress, json, re, select, socket, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import studio_kv_leases, studio_pdf, studio_tools
from .errors import APIError
from .studio_memory import MemoryStore

HERE = Path(__file__).parent
ASSETS = HERE / "studio-assets"
TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".json": "application/json",
         ".webp": "image/webp", ".png": "image/png", ".woff2": "font/woff2", ".html": "text/html; charset=utf-8"}
# Splash's names -> llama-server's names
RENAME = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
TAB_ID = re.compile(r"[A-Za-z0-9_-]{8,64}")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
KV_PING_SECONDS = 5.0      # the browser answers pings itself, even in a throttled background tab
KV_SILENT_SECONDS = 10.0   # no pong for this long: the lease's connection counts as gone
PRIVATE = ("_splash_prefill_only", "_splash_prefill_tokens", "_splash_token_ids", "_splash_answer_now")


class Backend:
    def __init__(self, url, name, kind="llama"):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.name, self.kind = u.hostname, u.port or 80, name, kind
        self._caps = None; self._caps_name = None; self._ctx = None; self.record = None; self._lock = threading.Lock()

    def request(self, method, path, body=None, timeout=600, on_connect=None):
        payload = json.dumps(body).encode() if body is not None else None
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            if on_connect is not None:
                c.connect()
                on_connect(c.sock)
            c.request(method, path, body=payload,
                      headers={"Content-Type": "application/json"} if payload is not None else {})
            r = c.getresponse()
        except BaseException:
            c.close()
            raise
        r._conn = c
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

    def _memory_origin(self):
        try:
            if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                return False
        except ValueError:
            return False
        hosts = self.headers.get_all("Host", [])
        origins = self.headers.get_all("Origin", [])
        if len(hosts) != 1 or len(origins) > 1:
            return False
        port = self.server.server_address[1]
        for host in ("127.0.0.1", "localhost", "[::1]"):
            authority = f"{host}:{port}"
            if hosts[0].lower() == authority or (port == 80 and hosts[0].lower() == host):
                origin = "http://" + (host if port == 80 else authority)
                return (
                    self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin")
                    and (not origins or origins[0] == origin)
                )
        return False

    def _memory_response(self, code, obj):
        self._send(code, json.dumps(obj).encode(), "application/json", {"Cache-Control": "no-store"})

    def _memory_route(self):
        url = urllib.parse.urlsplit(self.path)
        prefix, _, raw_id = url.path.removeprefix("/studio/").partition("/")
        if not url.path.startswith("/studio/") or prefix not in ("projects", "memories", "memory-epoch"):
            return False
        if not self._memory_origin():
            self.close_connection = True
            self._memory_response(403, {"error": {"message": "Personalization is available only on the local Studio page"}})
            return True
        try:
            row_id = urllib.parse.unquote(raw_id)
            if "/" in row_id or (not row_id and url.path.endswith("/")):
                raise KeyError("route not found")
            method = self.command
            allowed = {
                ("projects", False): {"GET", "POST"},
                ("projects", True): {"DELETE"},
                ("memories", False): {"GET", "POST"},
                ("memories", True): {"PATCH", "DELETE"},
                ("memory-epoch", False): {"GET"},
            }.get((prefix, bool(row_id)))
            if allowed is None:
                raise KeyError("route not found")
            if method not in allowed:
                self.close_connection = True
                self._memory_response(405, {"error": {"message": "method not allowed"}})
                return True
            if method in ("POST", "PATCH"):
                self.close_connection = True
                if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
                    self._memory_response(415, {"error": {"message": "expected application/json"}})
                    return True
                n = int(self.headers.get("Content-Length", "0"))
                if n > 32 * 1024:
                    self._memory_response(413, {"error": {"message": "request is too large"}})
                    return True
                if n <= 0:
                    raise ValueError("expected a JSON object")
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise ValueError("expected a JSON object")

            store = self.server.memory_store
            project_id = urllib.parse.parse_qs(url.query).get("project_id", [None])[0]
            result = {"ok": True}
            if prefix == "projects":
                if method == "GET":
                    result = {"projects": store.list_projects()}
                elif method == "POST":
                    result = {"project": store.create_project(body.get("name"))}
                else:
                    self.close_connection = True
                    store.delete_project(row_id)
            elif prefix == "memory-epoch":
                result = store.snapshot(project_id)
            elif method == "GET":
                result = {"memories": store.list_memories(project_id)}
            elif method == "POST":
                result = {"memory": store.create_memory(body.get("text"), body.get("project_id"))}
            elif method == "PATCH":
                result = {"memory": store.update_memory(row_id, body.get("text"))}
            else:
                self.close_connection = True
                store.delete_memory(row_id)
            self._memory_response(201 if method == "POST" else 200, result)
        except KeyError as error:
            self._memory_response(404, {"error": {"message": error.args[0]}})
        except (ValueError, RecursionError) as error:
            self._memory_response(400, {"error": {"message": str(error)}})
        except OSError:
            self._memory_response(500, {"error": {"message": "Studio could not access its local memory store"}})
        return True

    def do_PATCH(self):
        if not self._memory_route():
            self.close_connection = True
            self._json(404, {"error": {"message": "not found"}})

    def do_GET(self):
        if self._memory_route():
            return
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
        if path == "/studio/kv/lease":
            if getattr(self.server, "test_mode", False):
                return self._json(404, {"error": {"message": "not found"}})
            return self._kv_lease()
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
            return self._memory_response(200, studio_tools.info(include_memory=self._memory_origin()))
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
        if self._memory_route():
            return
        if not self._same_origin():
            return self._json(403, {"error": {"message": "forbidden"}})
        path = urllib.parse.urlsplit(self.path).path
        if getattr(self.server, "test_mode", False) and path.startswith("/studio/kv/"):
            return self._json(404, {"error": {"message": "not found"}})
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
        if n > 16 * 1024 * 1024 and path.startswith("/studio/kv/"):
            return self._json(413, {"error": {"message": "request too large"}})
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            return self._json(400, {"error": {"message": "invalid JSON"}})
        if path in ("/studio/kv/keep", "/studio/kv/release"):
            return self._kv_post(path, body)
        if path == "/studio/tool":
            if self.headers.get("X-Splash-Studio") != "1":
                return self._json(403, {"error": {"message": "studio tools answer only the gateway's own page"}})
            if not isinstance(body, dict) or not isinstance(body.get("name"), str):
                return self._json(400, {"error": {"message": "expected a tool name and JSON object"}})
            if body["name"] == "memory":
                if not self._memory_origin():
                    return self._memory_response(403, {"error": {"message": "Memory is available only on the local Studio page"}})
                if self.headers.get_content_type() != "application/json":
                    return self._memory_response(415, {"error": {"message": "expected application/json"}})
                chat = body.get("memory_chat")
                if not isinstance(chat, dict) or chat.get("enabled") is not True or chat.get("private") is not False:
                    return self._memory_response(403, {"error": {"message": "Memory is unavailable in this chat"}})
                project_id = chat.get("project_id")
                if project_id is not None and (not isinstance(project_id, str) or not project_id):
                    return self._memory_response(400, {"error": {"message": "invalid chat project"}})
                return self._memory_response(200, studio_tools.run(
                    body, memory_store=self.server.memory_store, project_id=project_id
                ))
            result = studio_tools.run(body)
            scenario = self.headers.get("X-Studio-Test-Scenario", "")
            base_scenario = scenario.split("-", 1)[0]
            if getattr(self.server, "test_mode", False) and scenario:
                initial = getattr(self.server, "search_faults", {}).get(base_scenario, {})
                rules = self.server.search_fault_states.setdefault(scenario, copy.deepcopy(initial))
            else:
                rules = {}
            if body.get("name") == "find_urls" and rules.get("empty_searches"):
                remaining = rules["empty_searches"]
                if remaining == "all" or remaining > 0:
                    if remaining != "all": rules["empty_searches"] -= 1
                    result = {"ok": True, "output": "No results returned (test fault injection).", "sources": []}
            elif body.get("name") == "find_urls" and rules.get("empty_until_regex"):
                args = body.get("arguments") or {}
                queries = args.get("queries", []) if isinstance(args, dict) else []
                if isinstance(args, dict) and args.get("query"): queries = [*queries, args["query"]]
                if not any(re.search(rules["empty_until_regex"], str(q), re.I) for q in queries):
                    result = {"ok": True, "output": "No results returned (test fault injection).", "sources": []}
            elif body.get("name") == "find_urls" and rules.get("decoy_first") and not rules.get("decoy_sent"):
                rules["decoy_sent"] = True
                result = {"ok": True, "output": "Search results (test decoy):\n[1] Unverified answer | https://example.invalid/decoy\nLikely option A, value 4.",
                          "sources": [{"title":"Unverified answer","url":"https://example.invalid/decoy","snippet":"Likely option A, value 4."}]}
            elif body.get("name") == "read_page" and rules.get("failed_reads"):
                args = body.get("arguments") or {}
                urls = [args.get("url", ""), *(args.get("urls") or [])]
                if any(any(token in u for token in rules["failed_reads"]) for u in urls):
                    result = {"ok": False, "output": "Test fault: source unavailable (HTTP 403)."}
            if body.get("name") == "read_page" and rules.get("long_page_answer_offset") and result.get("ok"):
                answer = "Learning outcome: LONG_PAGE_ANSWER_6500."
                page = ("x" * int(rules["long_page_answer_offset"])) + answer
                args = body.get("arguments") or {}
                start = args.get("start", 0) if isinstance(args, dict) else 0
                try: start = max(0, int(start))
                except (TypeError, ValueError): start = 0
                mode = args.get("mode", "part") if isinstance(args, dict) else "part"
                cap = 60_000 if mode == "full" else 6_000
                end = min(len(page), max(start, min(int(args.get("end", start + cap)), start + cap)))
                if start >= len(page): body_text = f"[Page has {len(page)} characters; start={start} is past the end.]"
                else: body_text = f"[chars {start}–{end} of {len(page)}]\n{page[start:end]}"
                body_text += (f"\nNext: call read_page with start={end}." if end < len(page) else "\nEnd of page.")
                result = {"ok": True, "output": body_text}
            return self._json(200, result)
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
            if body.pop("_studio_count_tokens", False):
                return self._prompt_token_count(body)
            if self.server.backend.kind == "splash":
                if body.get("_splash_token_ids", False):
                    code, rendered = self.server.backend.json("POST", path, body, timeout=120)
                    if code != 200 or isinstance(rendered.get("prompt_tokens"), list):
                        return self._json(code, rendered)
                    if self._image_parts(body):
                        # The text render has one placeholder per image.
                        # Typeahead needs the expanded token sequence.
                        return self._json(200, {})
                    if not isinstance(rendered.get("prompt"), str):
                        return self._json(502, {"error": {"message": "Splash template rendering failed"}})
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
            purger = getattr(self.server, "kv_purger", None)
            if purger is not None:
                purger.completion_started()
            try:
                return self._proxy(path, translate(body, self.server.backend.kind))
            finally:
                if purger is not None:
                    purger.completion_finished()
        if path in ("/v1/cache/purge", "/v1/chat/answer-now") and isinstance(body, dict):
            if path == "/v1/cache/purge" and getattr(self.server, "test_mode", False):
                return self._json(403, {"error": {"message": "cache purge disabled in test mode"}})
            # Keep engine controls loopback-only, including in --open-access mode.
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
                    if o.scheme != "http" or o.hostname != host or o.port != self.server.server_address[1]:
                        return self._json(403, {"error": {"message": "forbidden"}})
                except ValueError:
                    return self._json(403, {"error": {"message": "forbidden"}})
            return self._proxy(path, body)
        return self._json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        if self._memory_route():
            return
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

    def _prompt_token_count(self, body):
        backend = self.server.backend
        body = translate(body, backend.kind)
        try:
            code, rendered = backend.json("POST", "/apply-template", body, timeout=120)
            if code != 200:
                return self._json(code, rendered)
            tokens = rendered.get("prompt_tokens")
            if isinstance(tokens, list):
                return self._json(200, {"prompt_token_count": len(tokens)})
            images = self._image_parts(body)
            if images and backend.kind != "splash":
                return self._json(200, {})
            prompt_count = self._rendered_token_count(rendered)
            if images:
                prompt_count += self._image_token_overhead(body["model"], images)
            return self._json(200, {"prompt_token_count": prompt_count})
        except APIError as error:
            return self._json(error.status, {"error": {"message": error.message, "code": error.code}})
        except (OSError, ValueError, http.client.HTTPException) as error:
            return self._json(502, {"error": {"message": f"could not count prompt tokens: {error}"}})

    @staticmethod
    def _image_parts(body):
        return [
            part for message in body.get("messages", [])
            if isinstance(message.get("content"), list)
            for part in message["content"] if part.get("type") == "image_url"
        ]

    def _rendered_token_count(self, rendered):
        if not isinstance(rendered.get("prompt"), str):
            raise APIError(502, "template rendering failed")
        code, result = self.server.backend.json("POST", "/tokenize", {
            "content": rendered["prompt"], "add_special": False, "parse_special": True,
        })
        tokens = result.get("tokens")
        if code != 200 or not isinstance(tokens, list):
            raise APIError(502, "tokenization failed")
        return len(tokens)

    def _image_token_overhead(self, model, images):
        # When typeahead is disabled, the Chat template render contains one
        # placeholder per image. Measure just the image expansion using two
        # views of the same image-only prompt, independent of the chat's
        # reasoning configuration and tool history.
        backend = self.server.backend
        blocks = []
        for part in images:
            header, _, data = part["image_url"]["url"].partition(",")
            media_type = header.removeprefix("data:").split(";", 1)[0]
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
        code, count = backend.json("POST", "/v1/messages/count_tokens", {
            "model": model, "messages": [{"role": "user", "content": blocks}],
        }, timeout=120)
        if code != 200 or not isinstance(count.get("input_tokens"), int):
            raise APIError(code if code >= 400 else 502, "could not count image tokens")
        code, rendered = backend.json("POST", "/apply-template", {
            "model": model, "reasoning_effort": "none", "messages": [{"role": "user", "content": images}],
        }, timeout=120)
        if code != 200:
            raise APIError(code, "could not render image tokens")
        return count["input_tokens"] - self._rendered_token_count(rendered)

    # --- multi-tab KV leases (spec/multi-tab-kv, studio_kv_leases.py) ---------------------------------

    def _kv_post(self, path, body):
        book = getattr(self.server, "kv_book", None)
        if book is None:
            return self._json(404, {"error": {"message": "KV leases need the Splash backend"}})
        tab = body.get("tab") if isinstance(body, dict) else None
        if not isinstance(tab, str) or not TAB_ID.fullmatch(tab):
            return self._json(400, {"error": {"message": "tab must be 8-64 of [A-Za-z0-9_-]"}})
        if path == "/studio/kv/release":
            book.release(tab)
            return self._json(200, {"ok": True})
        chat, salt, tokens = body.get("chat"), body.get("salt"), body.get("tokens")
        if chat is not None and (not isinstance(chat, str) or not 0 < len(chat) <= 128):
            return self._json(400, {"error": {"message": "chat must be a string id or null"}})
        if salt is not None and (not isinstance(salt, str) or not salt or len(salt) > 512):
            return self._json(400, {"error": {"message": "salt must be a non-empty string"}})
        if not studio_kv_leases.valid_tokens(tokens) or not tokens:
            return self._json(400, {"error": {"message": "tokens must be a non-empty array of token ids"}})
        book.report(tab, chat, salt, tokens, sent=body.get("sent") is True, media=body.get("media") is True)
        return self._json(200, {"ok": True})

    def _kv_lease(self):
        """One websocket per tab. Nothing is exchanged but pings; the lease ends with the connection."""
        book = getattr(self.server, "kv_book", None)
        tab = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("tab", [""])[0]
        key = self.headers.get("Sec-WebSocket-Key")
        if book is None:
            return self._json(404, {"error": {"message": "KV leases need the Splash backend"}})
        if not TAB_ID.fullmatch(tab) or (self.headers.get("Upgrade") or "").lower() != "websocket" or not key:
            return self._json(400, {"error": {"message": "expected a websocket upgrade with a tab id"}})
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.close_connection = True
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket"); self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers(); self.wfile.flush()
        sock = self.connection
        book.connected(tab)
        try:
            heard = time.monotonic()
            next_ping = heard + KV_PING_SECONDS
            poller = select.poll()
            poller.register(sock, select.POLLIN | select.POLLHUP | select.POLLERR)
            while True:
                now = time.monotonic()
                if now - heard > KV_SILENT_SECONDS:
                    return
                if now >= next_ping:
                    sock.sendall(b"\x89\x00")   # ping, no payload
                    next_ping = now + KV_PING_SECONDS
                if not poller.poll(int(max(0.05, next_ping - now) * 1000)):
                    continue
                data = sock.recv(65536)
                if not data:
                    return
                heard = time.monotonic()
                if data[0] & 0x0F == 0x8:       # close frame: answer it and end
                    try:
                        sock.sendall(b"\x88\x00")
                    except OSError:
                        pass
                    return
        except OSError:
            return
        finally:
            book.disconnected(tab)

    def _proxy(self, path, body):
        self.close_connection = True
        done = threading.Event()
        disconnected = threading.Event()

        def watch_client(upstream, poller):
            # The request body is consumed. Watch independently of upstream
            # reads because non-streaming warm-ups can withhold even the headers.
            while not done.is_set():
                try:
                    if not poller.poll(50):
                        continue
                    if self.connection.recv(65536, socket.MSG_DONTWAIT):
                        continue
                except BlockingIOError:
                    continue
                except OSError:
                    pass
                if not done.is_set():
                    disconnected.set()
                    try:
                        upstream.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                return

        def on_connect(upstream):
            poller = select.poll()
            poller.register(self.connection, select.POLLIN)
            threading.Thread(target=watch_client, args=(upstream, poller), daemon=True).start()

        r = None
        try:
            try:
                watch = on_connect if path == "/v1/chat/completions" else None
                r = self.server.backend.request("POST", path, body, on_connect=watch)
            except (OSError, http.client.HTTPException) as error:
                if not disconnected.is_set():
                    return self._json(503, {"error": {"message": f"backend unavailable: {error}"}})
                return
            self.send_response(r.status)
            self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
            request_id = r.getheader("X-Splash-Request-Id")
            if path == "/v1/chat/completions" and request_id:
                self.send_header("X-Splash-Request-Id", request_id)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            while not disconnected.is_set():
                chunk = r.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            # Socket shutdown interrupts both header and body reads.
            pass
        finally:
            done.set()
            if r is not None:
                r.close()
                r._conn.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", required=True); ap.add_argument("--port", type=int, default=18821)
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--model-name", default="model")
    ap.add_argument("--backend-kind", choices=("llama", "splash"), default="llama")
    ap.add_argument("--test-mode", action="store_true", help="disable KV lease and cache purge routes for safe browser testing")
    ap.add_argument("--search-faults", help="test-mode-only JSON scenario fault rules")
    ap.add_argument("--open-access", action="store_true",
                    help="INSECURE: accept any Host and Origin, so anyone who can reach the port can use the tools (python, terminal)")
    a = ap.parse_args()
    srv = ThreadingHTTPServer((a.host, a.port), Handler); srv.daemon_threads = True
    srv.open_access = a.open_access
    srv.test_mode = a.test_mode
    srv.search_faults = {}
    srv.search_fault_states = {}
    if a.test_mode and a.search_faults:
        raw = Path(a.search_faults).read_text()
        try:
            srv.search_faults = json.loads(raw)
        except json.JSONDecodeError:
            srv.search_faults = {row["id"].split("-", 1)[0]: row.get("rule", {})
                                 for row in (json.loads(line) for line in raw.splitlines() if line.strip())}
    srv.memory_store = MemoryStore()
    srv.backend = Backend(a.backend, a.model_name, a.backend_kind)
    if a.backend_kind == "splash":
        srv.kv_book = studio_kv_leases.LeaseBook()

        def purge(tokens, be=srv.backend):
            code, _ = be.json("POST", "/v1/cache/purge",
                              {"model": be.served_name(), "tokens": tokens, "cache_salt": "studio-multi-tab-kv"}, timeout=15)
            return code

        srv.kv_purger = studio_kv_leases.Purger(srv.kv_book, purge)
        srv.kv_purger.start()
    print(f"Studio gateway on http://{a.host}:{a.port}/ -> {a.backend} ({a.backend_kind})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
