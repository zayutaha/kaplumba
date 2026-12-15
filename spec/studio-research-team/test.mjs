#!/usr/bin/env node
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";

const HERE = path.dirname(new URL(import.meta.url).pathname);

function resolveHtmlPath(argv) {
  const idx = argv.indexOf("--html");
  if (idx >= 0 && argv[idx + 1]) return path.resolve(argv[idx + 1]);
  if (process.env.STUDIO_HTML) return path.resolve(process.env.STUDIO_HTML);
  const direct = path.join(HERE, "studio.html");
  if (fs.existsSync(direct)) return direct;
  return path.join(HERE, "work/studio.html");
}

const HTML_PATH = resolveHtmlPath(process.argv.slice(2));

// ---------- Minimal faithful DOM + HTML parser for executing real studio.html script ----------
function decodeEntities(str) {
  return String(str)
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

function parseAttributes(attrText) {
  const attrs = new Map();
  const re = /([A-Za-z_:][\w:.-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrText))) {
    const name = m[1];
    const val = m[2] !== undefined ? m[2] : m[3] !== undefined ? m[3] : m[4] !== undefined ? m[4] : "";
    attrs.set(name, decodeEntities(val));
  }
  return attrs;
}

const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"]);

function parseHtmlFragment(html, ownerDocument, rootTarget = null) {
  const nodes = [];
  const stack = [{ children: nodes, tag: null }];
  const tokRe = /<!--[\s\S]*?-->|<\/([A-Za-z][A-Za-z0-9:-]*)\s*>|<([A-Za-z][A-Za-z0-9:-]*)((?:\s+[^<>]*?)?)(\/?)\s*>|([^<]+)/g;
  let m;
  while ((m = tokRe.exec(String(html || "")))) {
    const top = stack[stack.length - 1];
    if (m[0].startsWith("<!--")) continue;
    if (m[1]) {
      const closeTag = m[1].toLowerCase();
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tag === closeTag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    if (m[2]) {
      const tag = m[2].toLowerCase();
      const selfClose = !!m[4] || VOID_TAGS.has(tag);
      const el = ownerDocument.createElement(tag);
      const attrs = parseAttributes(m[3] || "");
      for (const [k, v] of attrs.entries()) el.setAttribute(k, v);
      if (top.el) top.el.append(el);
      else top.children.push(el);
      if (!selfClose) {
        stack.push({ tag, el, children: el.childNodes });
      }
      continue;
    }
    if (m[5]) {
      const txt = ownerDocument.createTextNode(decodeEntities(m[5]));
      if (top.el) top.el.append(txt);
      else top.children.push(txt);
    }
  }
  if (rootTarget) {
    rootTarget.childNodes = [];
    for (const c of nodes) rootTarget.append(c);
  }
  return nodes;
}

function createMiniDom(htmlSource) {
  const docListeners = new Map();
  const winListeners = new Map();

  function addListener(map, type, fn) {
    if (!map.has(type)) map.set(type, new Set());
    map.get(type).add(fn);
  }
  function removeListener(map, type, fn) {
    map.get(type)?.delete(fn);
  }
  function makeEvent(type, init = {}) {
    return {
      type,
      target: null,
      currentTarget: null,
      defaultPrevented: false,
      propagationStopped: false,
      preventDefault() { this.defaultPrevented = true; },
      stopPropagation() { this.propagationStopped = true; },
      ...init
    };
  }

  class MiniText {
    constructor(text, ownerDocument) {
      this.nodeType = 3;
      this._text = String(text);
      this.parentNode = null;
      this.parentElement = null;
      this.ownerDocument = ownerDocument;
    }
    get textContent() { return this._text; }
    set textContent(v) { this._text = String(v); }
    remove() {
      if (!this.parentNode) return;
      const i = this.parentNode.childNodes.indexOf(this);
      if (i >= 0) this.parentNode.childNodes.splice(i, 1);
      this.parentNode = null;
      this.parentElement = null;
    }
  }

  class MiniElement {
    constructor(tagName, ownerDocument) {
      this.nodeType = 1;
      this.tagName = String(tagName || "div").toUpperCase();
      this.localName = this.tagName.toLowerCase();
      this.ownerDocument = ownerDocument;
      this.parentNode = null;
      this.parentElement = null;
      this.childNodes = [];
      this._attrs = new Map();
      this._listeners = new Map();
      this._value = "";
      this._checked = false;
      this._disabled = false;
      this._hidden = false;
      this.scrollTop = 0;
      this.scrollHeight = 100;
      this.clientHeight = 100;
      this.offsetWidth = 100;
      this.offsetHeight = 32;
      this.style = {
        cssText: "",
        setProperty: (k, v) => { this.style[k] = String(v); },
        removeProperty: (k) => { delete this.style[k]; }
      };
      this.classList = {
        add: (...cls) => {
          const cur = new Set(this.className.split(/\s+/).filter(Boolean));
          for (const c of cls) if (c) cur.add(c);
          this.className = [...cur].join(" ");
        },
        remove: (...cls) => {
          const rm = new Set(cls);
          this.className = this.className.split(/\s+/).filter((c) => c && !rm.has(c)).join(" ");
        },
        toggle: (c, force) => {
          const has = this.classList.contains(c);
          const next = force !== undefined ? !!force : !has;
          if (next) this.classList.add(c);
          else this.classList.remove(c);
          return next;
        },
        contains: (c) => this.className.split(/\s+/).filter(Boolean).includes(c)
      };
      this.dataset = new Proxy({}, {
        get: (_, prop) => {
          const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
          return this._attrs.get(attr);
        },
        set: (_, prop, val) => {
          const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
          this.setAttribute(attr, String(val));
          return true;
        },
        deleteProperty: (_, prop) => {
          const attr = "data-" + String(prop).replace(/[A-Z]/g, (m) => "-" + m.toLowerCase());
          this.removeAttribute(attr);
          return true;
        }
      });
    }
    get isConnected() {
      let cur = this;
      while (cur) {
        if (cur === this.ownerDocument.documentElement) return true;
        cur = cur.parentNode;
      }
      return false;
    }
    get children() { return this.childNodes.filter((c) => c.nodeType === 1); }
    get firstChild() { return this.childNodes[0] || null; }
    get firstElementChild() { return this.children[0] || null; }
    get lastElementChild() { const ch = this.children; return ch[ch.length - 1] || null; }
    get nextSibling() {
      if (!this.parentNode) return null;
      const i = this.parentNode.childNodes.indexOf(this);
      return i >= 0 ? (this.parentNode.childNodes[i + 1] || null) : null;
    }
    get id() { return this._attrs.get("id") || ""; }
    set id(v) { this.setAttribute("id", String(v)); }
    get className() { return this._attrs.get("class") || ""; }
    set className(v) { this.setAttribute("class", String(v)); }
    get hidden() { return this._hidden || this._attrs.has("hidden"); }
    set hidden(v) {
      this._hidden = !!v;
      if (v) this._attrs.set("hidden", "");
      else this._attrs.delete("hidden");
    }
    get disabled() { return this._disabled || this._attrs.has("disabled"); }
    set disabled(v) {
      this._disabled = !!v;
      if (v) this._attrs.set("disabled", "");
      else this._attrs.delete("disabled");
    }
    get value() { return this._value; }
    set value(v) { this._value = v == null ? "" : String(v); }
    get checked() { return this._checked; }
    set checked(v) { this._checked = !!v; }
    get files() { return this._files || []; }
    set files(v) { this._files = v; }
    get textContent() {
      return this.childNodes.map((c) => c.textContent).join("");
    }
    set textContent(v) {
      this.childNodes = [];
      if (v != null && String(v) !== "") this.append(this.ownerDocument.createTextNode(String(v)));
    }
    get innerText() { return this.textContent; }
    set innerText(v) { this.textContent = v; }
    get innerHTML() {
      return this.childNodes.map((c) => c.nodeType === 3 ? c.textContent : `<${c.localName}>${c.innerHTML}</${c.localName}>`).join("");
    }
    set innerHTML(html) {
      parseHtmlFragment(html, this.ownerDocument, this);
    }
    getAttribute(k) { return this._attrs.has(k) ? this._attrs.get(k) : null; }
    hasAttribute(k) { return this._attrs.has(k); }
    setAttribute(k, v) {
      this._attrs.set(k, String(v));
      if (k === "hidden") this._hidden = true;
      if (k === "disabled") this._disabled = true;
      if (k === "value") this._value = String(v);
    }
    removeAttribute(k) {
      this._attrs.delete(k);
      if (k === "hidden") this._hidden = false;
      if (k === "disabled") this._disabled = false;
    }
    append(...items) {
      for (const item of items) {
        if (item == null) continue;
        if (item._isFragment) {
          this.append(...item.childNodes);
          item.childNodes = [];
          continue;
        }
        const node = typeof item === "string" ? this.ownerDocument.createTextNode(item) : item;
        node.remove();
        node.parentNode = this;
        node.parentElement = this;
        this.childNodes.push(node);
      }
    }
    prepend(...items) {
      const resolved = [];
      for (const item of items) {
        if (item == null) continue;
        if (item._isFragment) resolved.push(...item.childNodes);
        else resolved.push(typeof item === "string" ? this.ownerDocument.createTextNode(item) : item);
      }
      for (const n of resolved.reverse()) {
        n.remove();
        n.parentNode = this;
        n.parentElement = this;
        this.childNodes.unshift(n);
      }
    }
    insertBefore(node, ref) {
      if (!ref) { this.append(node); return node; }
      node.remove();
      const idx = this.childNodes.indexOf(ref);
      node.parentNode = this;
      node.parentElement = this;
      if (idx < 0) this.childNodes.push(node);
      else this.childNodes.splice(idx, 0, node);
      return node;
    }
    insertAdjacentHTML(pos, html) {
      const nodes = parseHtmlFragment(html, this.ownerDocument);
      if (pos === "beforeend") this.append(...nodes);
      else if (pos === "afterbegin") this.prepend(...nodes);
    }
    replaceChildren(...items) {
      for (const c of [...this.childNodes]) c.remove();
      this.append(...items);
    }
    replaceWith(...items) {
      if (!this.parentNode) return;
      const p = this.parentNode;
      const idx = p.childNodes.indexOf(this);
      this.parentNode = null;
      this.parentElement = null;
      const expanded = [];
      for (const it of items) {
        if (it == null) continue;
        if (it._isFragment) expanded.push(...it.childNodes);
        else expanded.push(typeof it === "string" ? this.ownerDocument.createTextNode(it) : it);
      }
      for (const n of expanded) {
        n.remove();
        n.parentNode = p;
        n.parentElement = p;
      }
      p.childNodes.splice(idx, 1, ...expanded);
    }
    remove() {
      if (!this.parentNode) return;
      const i = this.parentNode.childNodes.indexOf(this);
      if (i >= 0) this.parentNode.childNodes.splice(i, 1);
      this.parentNode = null;
      this.parentElement = null;
    }
    matches(sel) {
      return String(sel).split(",").some((part) => matchSingleSelector(this, part.trim()));
    }
    closest(sel) {
      let cur = this;
      while (cur && cur.nodeType === 1) {
        if (cur.matches(sel)) return cur;
        cur = cur.parentElement;
      }
      return null;
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = (n) => {
        for (const c of n.children) {
          if (c.matches(sel)) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    }
    addEventListener(type, fn) { addListener(this._listeners, type, fn); }
    removeEventListener(type, fn) { removeListener(this._listeners, type, fn); }
    dispatchEvent(ev) {
      if (!ev.target) ev.target = this;
      let cur = this;
      while (cur) {
        ev.currentTarget = cur;
        const propHandler = cur["on" + ev.type];
        if (typeof propHandler === "function") propHandler.call(cur, ev);
        for (const fn of cur._listeners?.get(ev.type) || []) fn.call(cur, ev);
        if (ev.propagationStopped) break;
        cur = cur.parentElement;
      }
      if (!ev.propagationStopped) {
        ev.currentTarget = this.ownerDocument;
        for (const fn of docListeners.get(ev.type) || []) fn.call(this.ownerDocument, ev);
        for (const fn of winListeners.get(ev.type) || []) fn.call(globalThis, ev);
      }
      return !ev.defaultPrevented;
    }
    click() {
      if (this.disabled) return;
      this.dispatchEvent(makeEvent("click"));
    }
    focus() { this.ownerDocument.activeElement = this; }
    select() {}
    getBoundingClientRect() { return { left: 10, top: 10, right: 110, bottom: 42, width: 100, height: 32 }; }
  }

  function matchSingleSelector(el, sel) {
    if (!sel) return false;
    const parts = sel.split(/\s+/).filter(Boolean);
    if (parts.length > 1) {
      if (!matchCompound(el, parts[parts.length - 1])) return false;
      let cur = el.parentElement;
      for (let i = parts.length - 2; i >= 0; i--) {
        while (cur && !matchCompound(cur, parts[i])) cur = cur.parentElement;
        if (!cur) return false;
        cur = cur.parentElement;
      }
      return true;
    }
    return matchCompound(el, sel);
  }

  function matchCompound(el, compound) {
    let s = compound.replace(/>/g, "");
    const tagM = /^[A-Za-z][A-Za-z0-9-]*/.exec(s);
    if (tagM) {
      if (el.localName !== tagM[0].toLowerCase()) return false;
      s = s.slice(tagM[0].length);
    }
    for (const idM of s.matchAll(/#([A-Za-z0-9_-]+)/g)) {
      if (el.id !== idM[1]) return false;
    }
    s = s.replace(/#[A-Za-z0-9_-]+/g, "");
    for (const clsM of s.matchAll(/\.([A-Za-z0-9_-]+)/g)) {
      if (!el.classList.contains(clsM[1])) return false;
    }
    s = s.replace(/\.[A-Za-z0-9_-]+/g, "");
    for (const attrM of s.matchAll(/\[([^\]=]+)(?:=["']?([^\]"']*)["']?)?\]/g)) {
      const k = attrM[1].trim();
      if (attrM[2] === undefined) {
        if (!el.hasAttribute(k)) return false;
      } else {
        if (el.getAttribute(k) !== attrM[2]) return false;
      }
    }
    return true;
  }

  const document = {
    documentElement: null,
    head: null,
    body: null,
    activeElement: null,
    hidden: false,
    title: "",
    createElement(tag) {
      if (tag === "template") {
        const t = new MiniElement("template", document);
        Object.defineProperty(t, "content", {
          get() {
            const f = document.createDocumentFragment();
            f.childNodes = [...t.childNodes];
            return f;
          }
        });
        return t;
      }
      return new MiniElement(tag, document);
    },
    createTextNode(t) { return new MiniText(t, document); },
    createDocumentFragment() {
      return {
        _isFragment: true,
        childNodes: [],
        append(...items) {
          for (const it of items) {
            if (it == null) continue;
            if (it._isFragment) this.childNodes.push(...it.childNodes);
            else this.childNodes.push(typeof it === "string" ? document.createTextNode(it) : it);
          }
        },
        replaceChildren(...items) { this.childNodes = []; this.append(...items); }
      };
    },
    querySelector(s) { return document.documentElement.querySelector(s); },
    querySelectorAll(s) { return document.documentElement.querySelectorAll(s); },
    addEventListener(type, fn) { addListener(docListeners, type, fn); },
    removeEventListener(type, fn) { removeListener(docListeners, type, fn); },
    dispatchEvent(ev) { return document.body.dispatchEvent(ev); }
  };
  document.documentElement = new MiniElement("html", document);
  document.head = new MiniElement("head", document);
  document.body = new MiniElement("body", document);
  document.documentElement.append(document.head, document.body);

  const bodyStart = htmlSource.indexOf("<body");
  const bodyEnd = htmlSource.indexOf("<script>\"use strict\";");
  const bodyHtml = htmlSource.slice(htmlSource.indexOf(">", bodyStart) + 1, bodyEnd);
  parseHtmlFragment(bodyHtml, document, document.body);

  return { document, docListeners, winListeners, makeEvent };
}

// ---------- In-memory persistent IndexedDB + localStorage backing ----------
function createBrowserBacking() {
  return {
    localStorageData: new Map(),
    idb: new Map(),
    failIdbOpen: false,
    failIdbWrite: false
  };
}

function createIndexedDbShim(backing) {
  function asyncTick(fn) {
    queueMicrotask(fn);
  }
  return {
    open(name, version = 1) {
      const req = { result: null, error: null, onupgradeneeded: null, onsuccess: null, onerror: null };
      asyncTick(() => {
        if (backing.failIdbOpen) {
          req.error = new Error("Simulated IndexedDB open failure");
          req.onerror?.({ target: req });
          return;
        }
        let dbRec = backing.idb.get(name);
        const needUpgrade = !dbRec || dbRec.version < version;
        if (!dbRec) {
          dbRec = { name, version, stores: new Map() };
          backing.idb.set(name, dbRec);
        }
        const api = {
          get objectStoreNames() {
            const names = [...dbRec.stores.keys()];
            return { contains: (n) => names.includes(n) };
          },
          createObjectStore(storeName, opts = {}) {
            const storeRec = { keyPath: opts.keyPath || "id", rows: new Map(), indexes: new Map() };
            dbRec.stores.set(storeName, storeRec);
            return {
              createIndex(idxName, kp) { storeRec.indexes.set(idxName, kp); }
            };
          },
          transaction(storeName, mode) {
            const tx = { oncomplete: null, onerror: null, onabort: null, error: null, _aborted: false, _pending: 0, _scheduled: false };
            const maybeComplete = () => {
              if (tx._aborted || tx._pending > 0 || tx._scheduled) return;
              tx._scheduled = true;
              asyncTick(() => {
                if (tx._aborted || tx._pending > 0) {
                  tx._scheduled = false;
                  return;
                }
                if (mode === "readwrite" && backing.failIdbWrite) {
                  tx.error = new Error("Simulated IndexedDB write error");
                  tx.onerror?.({ target: tx });
                  return;
                }
                tx.oncomplete?.({ target: tx });
              });
            };
            const runOp = (fn) => {
              tx._pending++;
              asyncTick(() => {
                try {
                  if (!tx._aborted) fn();
                } finally {
                  tx._pending--;
                  maybeComplete();
                }
              });
            };
            tx.abort = () => {
              if (tx._aborted) return;
              tx._aborted = true;
              tx.error = tx.error || new Error("Aborted");
              asyncTick(() => tx.onabort?.({ target: tx }));
            };
            tx.objectStore = (sn) => {
              const storeRec = dbRec.stores.get(sn);
              if (!storeRec) throw new Error(`Missing object store ${sn}`);
              asyncTick(maybeComplete);
              return {
                put(val) {
                  const r = { onsuccess: null, onerror: null };
                  runOp(() => {
                    if (mode === "readwrite" && !backing.failIdbWrite) {
                      const cloned = structuredClone(val);
                      storeRec.rows.set(cloned[storeRec.keyPath], cloned);
                      r.onsuccess?.({ target: r });
                    }
                  });
                  return r;
                },
                delete(key) {
                  const r = { onsuccess: null, onerror: null };
                  runOp(() => {
                    if (mode === "readwrite" && !backing.failIdbWrite) {
                      storeRec.rows.delete(key);
                      r.onsuccess?.({ target: r });
                    }
                  });
                  return r;
                },
                clear() {
                  const r = { onsuccess: null, onerror: null };
                  runOp(() => {
                    if (mode === "readwrite" && !backing.failIdbWrite) {
                      storeRec.rows.clear();
                      r.onsuccess?.({ target: r });
                    }
                  });
                  return r;
                },
                get(key) {
                  const r = { result: undefined, onsuccess: null, onerror: null };
                  runOp(() => {
                    const row = storeRec.rows.get(key);
                    r.result = row ? structuredClone(row) : undefined;
                    r.onsuccess?.({ target: r });
                  });
                  return r;
                },
                getAll() {
                  const r = { result: [], onsuccess: null, onerror: null };
                  runOp(() => {
                    r.result = [...storeRec.rows.values()].map((x) => structuredClone(x));
                    r.onsuccess?.({ target: r });
                  });
                  return r;
                },
                count() {
                  const r = { result: 0, onsuccess: null, onerror: null };
                  runOp(() => {
                    r.result = storeRec.rows.size;
                    r.onsuccess?.({ target: r });
                  });
                  return r;
                }
              };
            };
            return tx;
          },
          close() {}
        };
        req.result = api;
        if (needUpgrade) {
          dbRec.version = version;
          req.onupgradeneeded?.({ target: req });
        }
        req.onsuccess?.({ target: req });
      });
      return req;
    }
  };
}

function createLocalStorageShim(backing) {
  return {
    get length() { return backing.localStorageData.size; },
    key(i) { return [...backing.localStorageData.keys()][i] ?? null; },
    getItem(k) { return backing.localStorageData.has(k) ? backing.localStorageData.get(k) : null; },
    setItem(k, v) { backing.localStorageData.set(String(k), String(v)); },
    removeItem(k) { backing.localStorageData.delete(String(k)); }
  };
}

function createMockGateway(initial = {}) {
  const state = {
    ready: true,
    backend: "splash",
    maxContext: 131072,
    kvFormat: "int8",
    switching: false,
    modelId: "local/inkling-2-mini",
    toolCalls: [],
    completionRequests: [],
    applyTemplateCalls: [],
    kvSwitchCalls: 0,
    tokenMultiplier: 1,
    nextPromptTokens: null,
    onTool: null,
    onChat: null,
    ...initial
  };
  const modelsJson = JSON.parse(
    fs.readFileSync(
      path.join(process.env.HOME || "", ".kaplumba/bin/stack-s93/root/server/studio-assets/models.json"),
      "utf8"
    )
  );
  const sseResponse = (chunks) => {
    const enc = new TextEncoder();
    const lines = chunks.map((c) => (typeof c === "string" ? c : `data: ${JSON.stringify(c)}\n\n`));
    lines.push("data: [DONE]\n\n");
    const body = new ReadableStream({
      start(controller) {
        for (const l of lines) controller.enqueue(enc.encode(l));
        controller.close();
      }
    });
    return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
  };

  async function mockFetch(url, opts = {}) {
    const u = String(url);
    const body = opts.body && typeof opts.body === "string" ? JSON.parse(opts.body) : null;
    if (opts.signal?.aborted) throw new DOMException("aborted", "AbortError");

    if (u === "/status") {
      return Response.json({
        ready: state.ready,
        maximum_context_tokens: state.maxContext,
        backend: state.backend,
        kv_format: state.kvFormat
      });
    }
    if (u.endsWith(":18822/status")) {
      return Response.json({
        ready: state.ready,
        switching: state.switching,
        kv_format: state.kvFormat
      });
    }
    if (u.endsWith(":18822/kv-format")) {
      state.kvSwitchCalls++;
      return Response.json({ ok: true });
    }
    if (u === "/v1/models") {
      return Response.json({
        object: "list",
        data: [{
          id: state.modelId,
          object: "model",
          max_model_len: state.maxContext,
          context_length: state.maxContext,
          capabilities: { thinking: true, reasoning_effort: true, tools: true, vision: false }
        }]
      });
    }
    if (u === "/studio-assets/models.json") {
      return Response.json(modelsJson);
    }
    if (u === "/studio/tools") {
      return Response.json({
        memory_available: true,
        tools: [
          { name: "find_urls", label: "Web search", group: "search", schema: { type: "function", function: { name: "find_urls", description: "Search web", parameters: { type: "object", properties: { queries: { type: "array", items: { type: "string" } }, mode: { type: "string" } } } } } },
          { name: "read_page", label: "Read page", group: "search", schema: { type: "function", function: { name: "read_page", description: "Read page", parameters: { type: "object", properties: { url: { type: "string" }, chars: { type: "integer" }, start: { type: "integer" } } } } } },
          { name: "python", label: "Python", group: "tools", schema: { type: "function", function: { name: "python", description: "Python", parameters: { type: "object", properties: { code: { type: "string" } } } } } },
          { name: "terminal", label: "Terminal", group: "tools", schema: { type: "function", function: { name: "terminal", description: "Terminal", parameters: { type: "object", properties: { command: { type: "string" } } } } } },
          { name: "memory", label: "Memory", group: "memory", schema: { type: "function", function: { name: "memory", description: "Memory", parameters: { type: "object", properties: { op: { type: "string" } } } } } }
        ]
      });
    }
    if (u === "/studio/skills") return Response.json({ skills: [{ id: "deep-research", name: "Deep Research", description: "Research", builtin: true }] });
    if (u.startsWith("/studio/skills/")) return Response.json({ skill: { id: "deep-research", name: "Deep Research", content: "Verify claims." } });
    if (u.startsWith("/studio/projects")) return Response.json({ projects: [] });
    if (u.startsWith("/studio/memory-epoch")) return Response.json({ block: "", digest: "0".repeat(64) });
    if (u === "/studio/tool") {
      const headers = opts.headers || {};
      if (headers["X-Splash-Studio"] !== "1") {
        return Response.json({ error: { message: "studio tools answer only the gateway's own page" } }, { status: 403 });
      }
      state.toolCalls.push({ body, headers });
      if (state.onTool) return Response.json(await state.onTool(body, opts));
      return Response.json({ ok: true, output: "Mock search/read output", sources: [{ url: "https://example.org/a", title: "Example A" }] });
    }
    if (u === "/apply-template") {
      state.applyTemplateCalls.push(body);
      if (body._studio_count_tokens) {
        const textLen = JSON.stringify(body.messages || []).length + JSON.stringify(body.tools || []).length;
        const count = state.nextPromptTokens != null ? state.nextPromptTokens : Math.max(64, Math.ceil((textLen / 4) * state.tokenMultiplier));
        return Response.json({ prompt_token_count: count });
      }
      return Response.json({ prompt: "Thinking effort level: High\nuser: x", prompt_tokens: [1, 2, 3, 4, 5, 6, 7, 8] });
    }
    if (u === "/v1/chat/completions") {
      state.completionRequests.push(body);
      if (state.onChat) return state.onChat(body, opts, sseResponse);
      return sseResponse([
        { choices: [{ delta: { content: "Normal answer." } }] },
        { choices: [{ delta: {}, finish_reason: "stop" }], usage: { prompt_tokens: 100, completion_tokens: 5 } }
      ]);
    }
    if (u === "/v1/cache/purge") return Response.json({ ok: true });
    return Response.json({ error: { message: "Unhandled mock URL: " + u } }, { status: 404 });
  }

  return { state, mockFetch, sseResponse };
}

async function createTab(backing, gateway, opts = {}) {
  const html = fs.readFileSync(opts.htmlPath || HTML_PATH, "utf8");
  const start = html.indexOf('<script>"use strict";');
  const end = html.indexOf("</script>", start);
  const scriptCode = html.slice(start + "<script>".length, end);

  const dom = createMiniDom(html);
  const localStorage = createLocalStorageShim(backing);
  const indexedDB = createIndexedDbShim(backing);

  const timers = new Set();
  const intervals = new Set();
  const sandbox = {
    console,
    Date,
    Math,
    JSON,
    RegExp,
    Object,
    Array,
    String,
    Number,
    Boolean,
    Set,
    Map,
    WeakMap,
    Symbol,
    Promise,
    Error,
    TypeError,
    RangeError,
    DOMException,
    structuredClone,
    TextEncoder,
    TextDecoder,
    URL,
    URLSearchParams,
    Blob,
    Response,
    Headers,
    AbortController,
    AbortSignal,
    crypto: {
      getRandomValues: (arr) => crypto.randomFillSync(arr),
      subtle: crypto.webcrypto.subtle
    },
    performance: { now: () => Date.now() },
    location: { protocol: "http:", hostname: "127.0.0.1", host: "127.0.0.1:18821", pathname: "/" },
    navigator: { userAgent: "StudioTest/1.0", clipboard: { writeText: async () => {} }, sendBeacon: () => true },
    innerWidth: 1280,
    innerHeight: 800,
    matchMedia: () => ({ matches: false, addEventListener() {} }),
    localStorage,
    indexedDB,
    document: dom.document,
    fetch: gateway.mockFetch,
    confirm: () => true,
    prompt: () => "Project",
    speechSynthesis: { speaking: false, cancel() {}, speak() {} },
    requestAnimationFrame: (fn) => { const id = setTimeout(() => { timers.delete(id); fn(Date.now()); }, 0); timers.add(id); return id; },
    cancelAnimationFrame: (id) => { timers.delete(id); clearTimeout(id); },
    setTimeout: (fn, ms) => { const id = setTimeout(() => { timers.delete(id); fn(); }, Math.min(ms, 60000)); timers.add(id); return id; },
    clearTimeout: (id) => { timers.delete(id); clearTimeout(id); },
    setInterval: (fn, ms) => { const id = setInterval(fn, ms); intervals.add(id); return id; },
    clearInterval: (id) => { intervals.delete(id); clearInterval(id); },
    addEventListener: (type, fn) => {
      if (!dom.winListeners.has(type)) dom.winListeners.set(type, new Set());
      dom.winListeners.get(type).add(fn);
    },
    removeEventListener: (type, fn) => dom.winListeners.get(type)?.delete(fn),
    dispatchEvent: (ev) => {
      for (const fn of dom.winListeners.get(ev.type) || []) fn(ev);
    }
  };
  sandbox.window = sandbox;
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;

  const ctx = vm.createContext(sandbox);
  vm.runInContext(scriptCode, ctx, { filename: opts.htmlPath || HTML_PATH });

  // Let initial async poll() and normalizeAllInterruptedOnBoot() settle
  await new Promise((r) => setTimeout(r, 30));

  return {
    ctx,
    dom,
    team: ctx.StudioTeam,
    $(sel) { return dom.document.querySelector(sel); },
    pressKey(key, mods = {}) {
      const ev = dom.makeEvent("keydown", {
        key,
        metaKey: !!mods.metaKey,
        ctrlKey: !!mods.ctrlKey,
        shiftKey: !!mods.shiftKey,
        altKey: !!mods.altKey,
        repeat: !!mods.repeat,
        isComposing: !!mods.isComposing,
        keyCode: mods.keyCode || 0
      });
      for (const fn of dom.winListeners.get("keydown") || []) fn(ev);
      return ev;
    },
    pageHide() {
      const ev = dom.makeEvent("pagehide");
      for (const fn of dom.winListeners.get("pagehide") || []) fn(ev);
    },
    destroy() {
      for (const id of timers) clearTimeout(id);
      for (const id of intervals) clearInterval(id);
    },
    async tick(ms = 20) { await new Promise((r) => setTimeout(r, ms)); }
  };
}

function runInTab(tab, code) {
  return vm.runInContext(code, tab.ctx);
}

// ---------- T2 Test Suite ----------
async function testModeControlsAndPreflight() {
  const backing = createBrowserBacking();
  const gw = createMockGateway();
  const tab = await createTab(backing, gw);
  try {
    const pill = tab.$("#teamPill");
    assert.ok(pill, "teamPill exists");
    assert.equal(pill.getAttribute("aria-pressed"), "false");
    assert.equal(tab.$("#teamBanner").hidden, true);

    // Repeat and IME composition must be ignored
    tab.pressKey("D", { metaKey: true, shiftKey: true, repeat: true });
    assert.equal(tab.team.isArmed(), false, "repeat keydown ignored");
    tab.pressKey("D", { metaKey: true, shiftKey: true, isComposing: true });
    assert.equal(tab.team.isArmed(), false, "composing keydown ignored");

    // Cmd+Shift+D arms
    tab.pressKey("D", { metaKey: true, shiftKey: true });
    assert.equal(tab.team.isArmed(), true, "Cmd+Shift+D arms");
    assert.equal(pill.getAttribute("aria-pressed"), "true");
    assert.equal(tab.$("#teamBanner").hidden, false);

    // Toggle button shares handler & disarms
    pill.click();
    assert.equal(tab.team.isArmed(), false, "button click disarms");
    assert.equal(pill.getAttribute("aria-pressed"), "false");

    // Re-arm via Ctrl+Shift+D
    tab.pressKey("d", { ctrlKey: true, shiftKey: true });
    assert.equal(tab.team.isArmed(), true);

    // Put draft in composer; test every blocker without losing draft or flipping settings
    const inp = tab.$("#input");
    inp.value = "Compare local KV formats and accuracy.";

    // 1. Web search OFF (default)
    await runInTab(tab, "send()");
    assert.equal(tab.$("#teamBlocker").hidden, false, "blocker shown when web disabled");
    assert.match(tab.$("#teamBlocker").textContent, /Web search is turned off/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on web blocker");
    assert.equal(runInTab(tab, "S.search"), false, "never silently enabled S.search");
    assert.equal(gw.state.completionRequests.length, 0, "no inference call on blocked submit");

    // 2. Temporary chat ON
    tab.$("#searchPill").click();
    tab.$("#tempBtn").click();
    await runInTab(tab, "send()");
    assert.match(tab.$("#teamBlocker").textContent, /saved chat/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on temp chat blocker");
    assert.equal(runInTab(tab, "temp"), true, "never silently disabled temporary chat");

    // 3. Permissions set to ask
    tab.$("#tempBtn").click();
    runInTab(tab, "S.perm = 'ask'; saveS(); syncPills();");
    await runInTab(tab, "send()");
    assert.match(tab.$("#teamBlocker").textContent, /Ask for approval/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on perm=ask blocker");
    assert.equal(runInTab(tab, "S.perm"), "ask", "never silently switched permissions");

    // 4. Non-Q8 backend (bf16)
    runInTab(tab, "S.perm = 'auto'; saveS(); syncPills();");
    gw.state.kvFormat = "bf16";
    await runInTab(tab, "send()");
    assert.match(tab.$("#teamBlocker").textContent, /Q8 \(int8\)/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on bf16 blocker");
    assert.equal(gw.state.kvSwitchCalls, 0, "never silently called kv-format switch");

    // 5. Non-splash backend & small context
    gw.state.kvFormat = "int8";
    gw.state.backend = "llama-server";
    gw.state.maxContext = 32768;
    await runInTab(tab, "send()");
    assert.match(tab.$("#teamBlocker").textContent, /Splash backend/i);
    assert.match(tab.$("#teamBlocker").textContent, /below 65,536/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on backend/context blocker");

    // 6. Storage unavailable
    gw.state.backend = "splash";
    gw.state.maxContext = 131072;
    backing.failIdbOpen = true;
    await runInTab(tab, "send()");
    assert.match(tab.$("#teamBlocker").textContent, /IndexedDB|storage/i);
    assert.equal(inp.value, "Compare local KV formats and accuracy.", "draft preserved on storage blocker");
  } finally {
    tab.destroy();
  }
}

async function testToolIsolationAndWindowBudget() {
  const backing = createBrowserBacking();
  const gw = createMockGateway();
  const tab = await createTab(backing, gw);
  try {
    runInTab(tab, "S.search = true; S.perm = 'auto'; S.quickAnswer = true; syncPills();");
    // Request builder must ignore quickAnswer bounds and restrict tools to find_urls/read_page
    const req = runInTab(tab, `(() => {
      const ag = { agentId: "researcher-1", cacheSalt: "salt-1", messages: [{ role: "user", content: "q" }] };
      return StudioTeam.buildRequest(ag);
    })()`);
    assert.equal(req.thinking_token_budget, undefined, "no quick mode thinking_token_budget");
    assert.equal(req.chat_template_kwargs.studio_bounded_reasoning, undefined, "no studio_bounded_reasoning");
    assert.deepEqual(req.tools.map((t) => t.function.name).sort(), ["find_urls", "read_page"]);
    assert.equal(req.cache_salt, "salt-1");

    // Disallowed tools rejected without gateway call
    for (const badTool of ["python", "terminal", "memory", "draw_svg"]) {
      const res = await runInTab(tab, `StudioTeam.executeTool(${JSON.stringify(badTool)}, { code: "1" })`);
      assert.equal(res.ok, false);
      assert.equal(res.denied, true);
    }
    assert.equal(gw.state.toolCalls.length, 0, "disallowed tools never called gateway");

    // Allowed tool sends X-Splash-Studio: 1
    const okRes = await runInTab(tab, `StudioTeam.executeTool("find_urls", { queries: ["test"] })`);
    assert.equal(okRes.ok, true);
    assert.equal(gw.state.toolCalls.length, 1);
    assert.equal(gw.state.toolCalls[0].headers["X-Splash-Studio"], "1");

    // Permission loss mid-run fails closed
    runInTab(tab, "S.search = false;");
    const lostRes = await runInTab(tab, `StudioTeam.executeTool("find_urls", { queries: ["test2"] })`);
    assert.equal(lostRes.denied, true);
    assert.equal(lostRes.permissionLost, true);
    assert.equal(gw.state.toolCalls.length, 1);

    // 64K window clamping and overflow rejection
    gw.state.nextPromptTokens = 64000;
    const clamped = await runInTab(tab, `(async () => {
      const b = { model: model.id, messages: [{ role: "user", content: "x" }], max_tokens: 8192 };
      const info = await StudioTeam.enforceWindow(b, { desiredMaxTokens: 8192, minGenTokens: 512 });
      return { max: b.max_tokens, info };
    })()`);
    assert.equal(clamped.max, 1536, "clamped to 65536 - 64000");
    assert.equal(clamped.info.total, 65536);

    gw.state.nextPromptTokens = 65200;
    await assert.rejects(
      () => runInTab(tab, `StudioTeam.enforceWindow({ model: model.id, messages: [{ role: "user", content: "x" }] }, { minGenTokens: 512 })`),
      /64K window exceeded/
    );
  } finally {
    tab.destroy();
  }
}

async function testPersistenceAbortReloadLockDeletionAndLegacy() {
  const backing = createBrowserBacking();
  const gw = createMockGateway();
  const tab1 = await createTab(backing, gw);
  let tab2 = null;
  let reloadedTab = null;

  try {
    runInTab(tab1, "S.search = true; S.perm = 'auto'; S.apiKey = 'SECRET_API_KEY_123'; syncPills();");

    // Hold stageHook open so we test active state, cross-tab lock, abort, and reload!
    let releaseStage;
    const stagePromise = new Promise((res) => { releaseStage = res; });
    runInTab(tab1, `StudioTeam.setStageHook(() => window.__holdStage)`);
    tab1.ctx.__holdStage = stagePromise;

    tab1.pressKey("D", { metaKey: true, shiftKey: true });
    tab1.$("#input").value = "Analyze solid-state battery progress.";
    const runPromise = runInTab(tab1, "send()");
    await tab1.tick(30);

    // Armed state must be one-shot (cleared once submitted!)
    assert.equal(tab1.team.isArmed(), false, "armed state cleared after valid submission");
    const chatId = runInTab(tab1, "chat.id");
    const runId = runInTab(tab1, "chat.msgs[1]._teamRunId");
    assert.ok(chatId && runId, "saved chat and runId created");
    assert.equal(runInTab(tab1, "busy?.team"), true, "foreground busy owned by team run");

    // Persisted IndexedDB record must NOT contain apiKey or secrets
    const persisted = await tab1.team.store.getRun(runId);
    assert.ok(persisted, "run persisted in IndexedDB");
    assert.equal(persisted.state, "methodology");
    assert.equal(JSON.stringify(persisted).includes("SECRET_API_KEY_123"), false, "no apiKey persisted");

    // Tab 2 cannot start/resume in the same chat while Tab 1 holds the lock
    tab2 = await createTab(backing, gw);
    runInTab(tab2, `S.search = true; S.perm = 'auto'; openChat(${JSON.stringify(chatId)});`);
    await tab2.tick(30);
    const pfTab2 = await runInTab(tab2, `StudioTeam.preflight({ targetChatId: ${JSON.stringify(chatId)} })`);
    assert.equal(pfTab2.ok, false, "cross-tab lock blocks Tab 2");
    assert.ok(pfTab2.blockers.some((b) => b.code === "duplicate_tab_lock"));
    tab2.destroy();
    tab2 = null;

    // Simulate page reload while in-flight: pageHide releases lock, IndexedDB keeps in-flight until boot normalizes to paused
    tab1.pageHide();
    releaseStage();
    await runPromise.catch(() => {});
    tab1.destroy();

    // Force an in-flight status in IndexedDB as if browser died mid-request before cleanup
    const rawStore = backing.idb.get("studio-research-team").stores.get("runs").rows;
    const curRow = rawStore.get(runId);
    curRow.state = "researching";
    curRow.inFlight = true;
    rawStore.set(runId, curRow);

    reloadedTab = await createTab(backing, gw);
    runInTab(reloadedTab, `S.search = true; S.perm = 'auto'; openChat(${JSON.stringify(chatId)});`);
    await reloadedTab.tick(40);

    const afterReload = await reloadedTab.team.store.getRun(runId);
    assert.equal(afterReload.state, "paused", "in-flight run normalized to paused on reload");
    assert.equal(afterReload.stopReason, "interrupted_reload");
    assert.equal(afterReload.inFlight, false);
    assert.equal(runInTab(reloadedTab, "busy"), null, "reload does NOT auto-resume");

    // Resume requires preflight recheck: turn search OFF, Resume must block!
    runInTab(reloadedTab, "S.search = false; syncPills();");
    const blockedResume = await reloadedTab.team.resumeRun(runId);
    assert.equal(blockedResume, null, "resume blocked when search disabled");

    // Re-enable search and test Stop/Abort via Pause
    runInTab(reloadedTab, "S.search = true; syncPills();");
    let releaseStage2;
    reloadedTab.ctx.__holdStage2 = new Promise((r) => { releaseStage2 = r; });
    runInTab(reloadedTab, `StudioTeam.setStageHook(() => window.__holdStage2)`);
    const resumeP = reloadedTab.team.resumeRun(runId);
    await reloadedTab.tick(30);
    assert.equal(runInTab(reloadedTab, "busy?.team"), true, "resumed run owns busy");

    // Press Stop (#send while busy)
    await runInTab(reloadedTab, "stop()");
    releaseStage2();
    await resumeP;
    const pausedAgain = await reloadedTab.team.store.getRun(runId);
    assert.equal(pausedAgain.state, "paused");
    assert.equal(pausedAgain.stopReason, "user_stopped");
    assert.equal(runInTab(reloadedTab, "busy"), null);

    // Forking chat isolates runId (does not leak _teamRunId)
    runInTab(reloadedTab, `(() => {
      const btn = document.querySelector('.msg.asst button[data-act="fork"]');
      if (btn) btn.click();
    })()`);
    await reloadedTab.tick(20);
    const forkedChatId = runInTab(reloadedTab, "chat.id");
    assert.notEqual(forkedChatId, chatId);
    assert.equal(runInTab(reloadedTab, "chat.msgs.some(m => !!m._teamRunId)"), false, "fork strips _teamRunId");

    // Deleting original chat removes IndexedDB run and lock
    runInTab(reloadedTab, `delChat(${JSON.stringify(chatId)})`);
    await reloadedTab.tick(30);
    assert.equal(await reloadedTab.team.store.getRun(runId), null, "delChat deleted IndexedDB run");
    assert.equal(backing.localStorageData.has("studio.team.lock." + chatId), false, "delChat cleared lock");

    // Storage write failure surfaces explicit TeamStorageError
    backing.failIdbWrite = true;
    await assert.rejects(
      () => reloadedTab.team.store.saveRun({ runId: "tr_fail", chatId: "c_fail", generation: 1, state: "paused" }),
      /TeamStorageError|IndexedDB write failed/
    );
    backing.failIdbWrite = false;

    // deleteAllChats clears all IndexedDB runs and lock keys
    await reloadedTab.team.store.saveRun({ runId: "tr_extra", chatId: "c_extra", generation: 1, state: "paused" });
    backing.localStorageData.set("studio.team.lock.c_extra", JSON.stringify({ tabId: "other", updatedAt: Date.now() }));
    await reloadedTab.team.deleteAllChats();
    assert.equal(backing.idb.get("studio-research-team").stores.get("runs").rows.size, 0, "deleteAllChats cleared IndexedDB");
    assert.equal(backing.localStorageData.has("studio.team.lock.c_extra"), false, "deleteAllChats cleared lock keys");

    // Normal legacy unarmed chat still works unchanged (including quickAnswer limits)
    runInTab(reloadedTab, "newChat(); S.quickAnswer = true; syncPills();");
    reloadedTab.$("#input").value = "What is 2+2?";
    await runInTab(reloadedTab, "send()");
    assert.equal(gw.state.completionRequests.length, 1, "unarmed send hits /v1/chat/completions");
    assert.equal(gw.state.completionRequests[0].thinking_token_budget, 32, "legacy quickAnswer preserved");
    assert.match(reloadedTab.$("#thread").textContent, /Normal answer\./);
  } finally {
    tab1.destroy();
    if (tab2) tab2.destroy();
    if (reloadedTab) reloadedTab.destroy();
  }
}

async function main() {
  const tests = [
    ["T2.1-T2.2 Mode controls, Cmd+Shift+D & preflight blockers", testModeControlsAndPreflight],
    ["T2.3 Request builder, tool whitelist, permission-loss & 64K budget", testToolIsolationAndWindowBudget],
    ["T2.4-T2.6 Persistence, cross-tab lock, abort, reload/resume, fork/delete & legacy path", testPersistenceAbortReloadLockDeletionAndLegacy]
  ];
  for (const [name, fn] of tests) {
    await fn();
    console.log("PASS:", name);
  }
  console.log(`ALL_PASS (${tests.length}/${tests.length}) html=${HTML_PATH}`);
}

main().catch((err) => {
  console.error("TEST_FAILED:", err);
  process.exit(1);
});
