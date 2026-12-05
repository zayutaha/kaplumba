/* Compatibility shims for older Kindle/Silk browsers. ES5 syntax only. */
(function () {
  var def = function (obj, name, value) {
    try { Object.defineProperty(obj, name, { value: value, writable: true, configurable: true }); }
    catch (e) { obj[name] = value; }
  };
  if (!Array.prototype.at) def(Array.prototype, "at", function (n) {
    n = Number(n) || 0; if (n < 0) n += this.length; return this[n];
  });
  if (!String.prototype.at) def(String.prototype, "at", function (n) {
    n = Number(n) || 0; if (n < 0) n += this.length; return n >= 0 && n < this.length ? this.charAt(n) : undefined;
  });
  if (!Array.prototype.flat) def(Array.prototype, "flat", function (depth) {
    var d = depth === undefined ? 1 : Number(depth), out = [];
    (function walk(a, level) {
      for (var i = 0; i < a.length; i++) {
        if (Array.isArray(a[i]) && level > 0) walk(a[i], level - 1); else out.push(a[i]);
      }
    })(this, d);
    return out;
  });
  if (!Array.prototype.flatMap) def(Array.prototype, "flatMap", function (fn, thisArg) {
    return Array.prototype.map.call(this, fn, thisArg).flat(1);
  });
  if (!String.prototype.replaceAll) def(String.prototype, "replaceAll", function (find, rep) {
    if (find instanceof RegExp) return this.replace(find, rep);
    return this.split(String(find)).join(String(rep));
  });
  if (!Object.fromEntries) def(Object, "fromEntries", function (entries) {
    var o = {};
    for (var i = 0; i < entries.length; i++) o[entries[i][0]] = entries[i][1];
    return o;
  });
  if (!Object.hasOwn) def(Object, "hasOwn", function (o, k) {
    return Object.prototype.hasOwnProperty.call(o, k);
  });
  if (!Array.prototype.includes) def(Array.prototype, "includes", function (v, from) {
    return this.indexOf(v, from || 0) !== -1;
  });
  if (!String.prototype.includes) def(String.prototype, "includes", function (s, from) {
    return this.indexOf(s, from || 0) !== -1;
  });
  if (!String.prototype.startsWith) def(String.prototype, "startsWith", function (s, from) {
    return this.substr(from || 0, s.length) === s;
  });
  if (!String.prototype.endsWith) def(String.prototype, "endsWith", function (s) {
    return this.slice(-s.length) === s;
  });
  if (!Promise.prototype.finally) def(Promise.prototype, "finally", function (fn) {
    var P = this.constructor;
    return this.then(function (v) { return P.resolve(fn()).then(function () { return v; }); },
                     function (e) { return P.resolve(fn()).then(function () { throw e; }); });
  });
  if (!Promise.allSettled) def(Promise, "allSettled", function (list) {
    return Promise.all(list.map(function (p) {
      return Promise.resolve(p).then(function (v) { return { status: "fulfilled", value: v }; },
                                     function (r) { return { status: "rejected", reason: r }; });
    }));
  });
  if (!window.globalThis) window.globalThis = window;
  if (!document.documentElement.append) {
    var append = function () {
      for (var i = 0; i < arguments.length; i++) {
        var n = arguments[i]; this.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
      }
      return this;
    };
    def(Element.prototype, "append", append);
    def(DocumentFragment.prototype, "append", append);
  }
  if (!Element.prototype.remove) def(Element.prototype, "remove", function () {
    if (this.parentNode) this.parentNode.removeChild(this);
  });
  if (!Element.prototype.matches) def(Element.prototype, "matches",
    Element.prototype.msMatchesSelector || Element.prototype.webkitMatchesSelector);
  if (!Element.prototype.closest) def(Element.prototype, "closest", function (sel) {
    var el = this;
    while (el && el.nodeType === 1) { if (el.matches(sel)) return el; el = el.parentElement; }
    return null;
  });
  if (!window.NodeList || !NodeList.prototype.forEach) {
    if (window.NodeList) def(NodeList.prototype, "forEach", Array.prototype.forEach);
  }
  if (!window.AbortController) {
    window.AbortController = function () {
      var self = this;
      this.signal = { aborted: false, onabort: null, addEventListener: function () {}, removeEventListener: function () {} };
      this.abort = function () {
        self.signal.aborted = true;
        if (typeof self.signal.onabort === "function") self.signal.onabort();
      };
    };
  }
  /* ParentNode.replaceChildren (Chrome 86+). Without this, rendering the first
     chat throws and the first message/reply never appears. */
  function clearAndAppend() {
    while (this.firstChild) this.removeChild(this.firstChild);
    for (var i = 0; i < arguments.length; i++) {
      var n = arguments[i];
      this.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
    }
  }
  if (!Element.prototype.replaceChildren) def(Element.prototype, "replaceChildren", clearAndAppend);
  if (!Document.prototype.replaceChildren) def(Document.prototype, "replaceChildren", clearAndAppend);
  if (window.DocumentFragment && !DocumentFragment.prototype.replaceChildren) def(DocumentFragment.prototype, "replaceChildren", clearAndAppend);
  if (!Element.prototype.replaceWith) def(Element.prototype, "replaceWith", function () {
    var p = this.parentNode; if (!p) return;
    var f = document.createDocumentFragment();
    for (var i = 0; i < arguments.length; i++) {
      var n = arguments[i];
      f.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
    }
    p.replaceChild(f, this);
  });
  if (!Element.prototype.prepend) def(Element.prototype, "prepend", function () {
    var f = document.createDocumentFragment();
    for (var i = 0; i < arguments.length; i++) {
      var n = arguments[i];
      f.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
    }
    this.insertBefore(f, this.firstChild);
  });
  if (!Element.prototype.before) def(Element.prototype, "before", function () {
    var p = this.parentNode; if (!p) return;
    var f = document.createDocumentFragment();
    for (var i = 0; i < arguments.length; i++) {
      var n = arguments[i];
      f.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
    }
    p.insertBefore(f, this);
  });
  if (!Element.prototype.after) def(Element.prototype, "after", function () {
    var p = this.parentNode; if (!p) return;
    var f = document.createDocumentFragment();
    for (var i = 0; i < arguments.length; i++) {
      var n = arguments[i];
      f.appendChild(typeof n === "string" ? document.createTextNode(n) : n);
    }
    p.insertBefore(f, this.nextSibling);
  });
  /* Array.findLast / findLastIndex (Chrome 97+). */
  if (!Array.prototype.findLast) def(Array.prototype, "findLast", function (fn, thisArg) {
    for (var i = this.length - 1; i >= 0; i--) if (fn.call(thisArg, this[i], i, this)) return this[i];
    return void 0;
  });
  if (!Array.prototype.findLastIndex) def(Array.prototype, "findLastIndex", function (fn, thisArg) {
    for (var i = this.length - 1; i >= 0; i--) if (fn.call(thisArg, this[i], i, this)) return i;
    return -1;
  });
  /* String.matchAll (Chrome 73+), trimStart/trimEnd (66+), toggleAttribute (69+). */
  if (!String.prototype.matchAll) def(String.prototype, "matchAll", function (re) {
    var s = String(this), flags = re.flags || (re.global ? "g" : "");
    if (flags.indexOf("g") < 0) flags += "g";
    var rx = new RegExp(re.source, flags), out = [], m;
    while ((m = rx.exec(s))) { out.push(m); if (m[0] === "") rx.lastIndex++; }
    return out;
  });
  if (!String.prototype.trimStart) def(String.prototype, "trimStart", function () { return this.replace(/^\s+/, ""); });
  if (!String.prototype.trimEnd) def(String.prototype, "trimEnd", function () { return this.replace(/\s+$/, ""); });
  if (!Element.prototype.toggleAttribute) def(Element.prototype, "toggleAttribute", function (name, force) {
    var on = this.hasAttribute(name);
    if (force === void 0) force = !on;
    if (force) this.setAttribute(name, ""); else this.removeAttribute(name);
    return force;
  });
  if (!window.structuredClone) window.structuredClone = function (v) { return JSON.parse(JSON.stringify(v)); };
  if (!Promise.any) def(Promise, "any", function (list) {
    return new Promise(function (resolve, reject) {
      var n = 0, errs = [];
      if (!list.length) return reject(new Error("All promises were rejected"));
      for (var i = 0; i < list.length; i++) (function (i) {
        Promise.resolve(list[i]).then(resolve, function (e) { errs[i] = e; n++; if (n === list.length) reject(new Error("All promises were rejected")); });
      })(i);
    });
  });
  /* AbortSignal.timeout / any (Chrome 103/116+). */
  if (window.AbortSignal) {
    if (!AbortSignal.timeout) AbortSignal.timeout = function (ms) {
      var c = new AbortController();
      setTimeout(function () { c.abort(); }, ms);
      return c.signal;
    };
    if (!AbortSignal.any) AbortSignal.any = function (list) {
      var c = new AbortController();
      function onAbort() { c.abort(); }
      for (var i = 0; i < list.length; i++) {
        var s = list[i];
        if (!s) continue;
        if (s.aborted) { c.abort(); break; }
        if (s.addEventListener) s.addEventListener("abort", onAbort);
      }
      return c.signal;
    };
  }
  /* TextDecoder / TextEncoder (Chrome 38+; shim in case a WebKit build lacks them). */
  if (!window.TextDecoder) {
    window.TextDecoder = function () { this._left = []; };
    window.TextDecoder.prototype.decode = function (input, opts) {
      var bytes = this._left.slice(), i, out = "";
      if (input) for (i = 0; i < input.length; i++) bytes.push(input[i] & 255);
      var stream = !!(opts && opts.stream);
      i = 0;
      while (i < bytes.length) {
        var b = bytes[i], need = 0, cp = 0;
        if (b < 128) { out += String.fromCharCode(b); i++; continue; }
        else if ((b & 224) === 192) { need = 1; cp = b & 31; }
        else if ((b & 240) === 224) { need = 2; cp = b & 15; }
        else if ((b & 248) === 240) { need = 3; cp = b & 7; }
        else { out += "\uFFFD"; i++; continue; }
        if (i + need >= bytes.length) { if (stream) break; out += "\uFFFD"; break; }
        var ok = true;
        for (var j = 1; j <= need; j++) {
          var c = bytes[i + j];
          if ((c & 192) !== 128) { ok = false; break; }
          cp = (cp << 6) | (c & 63);
        }
        if (!ok) { out += "\uFFFD"; i++; continue; }
        if (cp > 65535) { cp -= 65536; out += String.fromCharCode(55296 + (cp >> 10), 56320 + (cp & 1023)); }
        else out += String.fromCharCode(cp);
        i += need + 1;
      }
      this._left = stream ? bytes.slice(i) : [];
      return out;
    };
  }
  if (!window.TextEncoder) {
    window.TextEncoder = function () {};
    window.TextEncoder.prototype.encode = function (str) {
      str = String(str);
      var out = [];
      for (var i = 0; i < str.length; i++) {
        var c = str.charCodeAt(i);
        if (c >= 55296 && c <= 56319 && i + 1 < str.length) {
          var d = str.charCodeAt(i + 1);
          if (d >= 56320 && d <= 57343) { c = 65536 + ((c - 55296) << 10) + (d - 56320); i++; }
        }
        if (c < 128) out.push(c);
        else if (c < 2048) out.push(192 | (c >> 6), 128 | (c & 63));
        else if (c < 65536) out.push(224 | (c >> 12), 128 | ((c >> 6) & 63), 128 | (c & 63));
        else out.push(240 | (c >> 18), 128 | ((c >> 12) & 63), 128 | ((c >> 6) & 63), 128 | (c & 63));
      }
      return new Uint8Array(out);
    };
  }
  if (!window.URLSearchParams) {    window.URLSearchParams = function (q) {
      this._p = [];
      var s = String(q || "").replace(/^\?/, "");
      if (s) {
        var parts = s.split("&");
        for (var i = 0; i < parts.length; i++) {
          var kv = parts[i].split("=");
          this._p.push([decodeURIComponent(kv[0] || ""), decodeURIComponent(kv[1] || "")]);
        }
      }
    };
    window.URLSearchParams.prototype.get = function (k) {
      for (var i = 0; i < this._p.length; i++) if (this._p[i][0] === k) return this._p[i][1];
      return null;
    };
    window.URLSearchParams.prototype.toString = function () {
      var out = [];
      for (var i = 0; i < this._p.length; i++) out.push(encodeURIComponent(this._p[i][0]) + "=" + encodeURIComponent(this._p[i][1]));
      return out.join("&");
    };
  }
})();
