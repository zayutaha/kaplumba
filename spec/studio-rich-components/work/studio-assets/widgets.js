var __defProp = Object.defineProperty;
var __defProps = Object.defineProperties;
var __getOwnPropDescs = Object.getOwnPropertyDescriptors;
var __getOwnPropSymbols = Object.getOwnPropertySymbols;
var __hasOwnProp = Object.prototype.hasOwnProperty;
var __propIsEnum = Object.prototype.propertyIsEnumerable;
var __defNormalProp = (obj, key, value) => key in obj ? __defProp(obj, key, { enumerable: true, configurable: true, writable: true, value }) : obj[key] = value;
var __spreadValues = (a, b) => {
  for (var prop in b || (b = {}))
    if (__hasOwnProp.call(b, prop))
      __defNormalProp(a, prop, b[prop]);
  if (__getOwnPropSymbols)
    for (var prop of __getOwnPropSymbols(b)) {
      if (__propIsEnum.call(b, prop))
        __defNormalProp(a, prop, b[prop]);
    }
  return a;
};
var __spreadProps = (a, b) => __defProps(a, __getOwnPropDescs(b));
(() => {
  "use strict";
  const NAMES = /* @__PURE__ */ new Set(["render_component", "render_widget", "draw_chart"]);
  const BASE = (document.currentScript && document.currentScript.src || "/studio-assets/widgets.js").replace(/[^/]*$/, "");
  let SCHEMA = window.__RC_SCHEMA || null;
  {
    const l = document.createElement("link");
    l.rel = "stylesheet";
    l.href = BASE + "widgets.css";
    document.head.append(l);
  }
  const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/;
  const clen = (s) => {
    let n = 0;
    for (const _ of s) n++;
    return n;
  };
  function ctext(v, path, spec, numOk) {
    if (numOk && typeof v === "number") {
      if (!Number.isFinite(v) || Math.abs(v) > 1e15) throw new Error(path);
      return v;
    }
    if (typeof v !== "string") throw new Error(path + " must be text");
    if (CONTROL.test(v)) throw new Error(path + " has control characters");
    const lo = spec.min === void 0 ? 1 : spec.min, n = clen(v);
    if (n > spec.max) throw new Error(path + " too long");
    if (n < lo || lo >= 1 && !v.trim()) throw new Error(path + " empty");
    return v;
  }
  function curl(v, path, spec) {
    ctext(v, path, spec);
    if (/\s/.test(v)) throw new Error(path + " spaces");
    let u;
    try {
      u = new URL(v);
    } catch (e) {
      throw new Error(path + " bad url");
    }
    if (!/^https?:$/.test(u.protocol) || !u.hostname) throw new Error(path + " scheme");
    if (u.username || u.password) throw new Error(path + " credentials");
    return v;
  }
  const MS = 864e5;
  function cdate(v, path) {
    const m = typeof v === "string" && /^(\d{4})-(\d{2})-(\d{2})$/.exec(v);
    if (!m) throw new Error(path + " date");
    const dt = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
    if (dt.getUTCFullYear() !== +m[1] || dt.getUTCMonth() !== +m[2] - 1 || dt.getUTCDate() !== +m[3]) throw new Error(path + " not a real date");
    return v;
  }
  const day = (s) => {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(s);
    return Date.UTC(+m[1], +m[2] - 1, +m[3]);
  };
  const ROLES = ["primary", "success", "warning", "danger", "neutral"];
  const TREE_FIELDS = { label: { type: "str", max: 40 }, sub: { type: "str", max: 60, optional: true }, role: { type: "enum", values: ROLES, optional: true } };
  function ctree(v, path, depth) {
    if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error(path + " object");
    const rest = {};
    for (const k of Object.keys(v)) if (k !== "children") rest[k] = v[k];
    const out = cobj(TREE_FIELDS, rest, path);
    if (Object.prototype.hasOwnProperty.call(v, "children")) {
      if (!Array.isArray(v.children) || v.children.length > 8) throw new Error(path + " children");
      if (v.children.length && depth >= 4) throw new Error(path + " too deep");
      out.children = v.children.map((k, i) => ctree(k, path + ".children[" + i + "]", depth + 1));
    }
    return out;
  }
  function check(spec, v, path) {
    var _a, _b;
    switch (spec.type) {
      case "str":
        return ctext(v, path, spec);
      case "strnum":
        return ctext(v, path, spec, true);
      case "url":
        return curl(v, path, spec);
      case "num":
        if (typeof v !== "number" || !Number.isFinite(v) || Math.abs(v) > 1e15 || v < (spec.min === void 0 ? -1e15 : spec.min) || v > (spec.max === void 0 ? 1e15 : spec.max)) throw new Error(path + " number");
        return v;
      case "bool":
        if (typeof v !== "boolean") throw new Error(path + " bool");
        return v;
      case "id":
        if (typeof v !== "string" || !/^[A-Za-z0-9_-]{1,16}$/.test(v)) throw new Error(path + " id");
        return v;
      case "date":
        return cdate(v, path);
      case "treenode":
        return ctree(v, path, 0);
      case "int":
        if (!Number.isInteger(v) || v < ((_a = spec.min) != null ? _a : 0) || v > ((_b = spec.max) != null ? _b : 1e9)) throw new Error(path + " int");
        return v;
      case "enum":
        if (typeof v !== "string" || !spec.values.includes(v)) throw new Error(path + " enum");
        return v;
      case "list":
        if (!Array.isArray(v) || v.length < spec.min || v.length > spec.max) throw new Error(path + " list size");
        return v.map((x, i) => check(spec.item, x, path + "[" + i + "]"));
      case "obj":
        return cobj(spec.fields, v, path);
    }
    throw new Error("schema type");
  }
  function cobj(fields, v, path) {
    if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error(path + " object");
    for (const k of Object.keys(v)) if (!Object.prototype.hasOwnProperty.call(fields, k)) throw new Error(path + " unknown field " + k);
    const out = {};
    for (const [k, spec] of Object.entries(fields)) {
      if (!Object.prototype.hasOwnProperty.call(v, k)) {
        if (!spec.optional) throw new Error(path + "." + k + " required");
        continue;
      }
      out[k] = check(spec, v[k], path + "." + k);
    }
    return out;
  }
  function custom(name, d, path) {
    if (name === "table") {
      const cols = d.columns.length;
      d.rows.forEach((r, i) => {
        if (r.length !== cols) throw new Error(path + ".rows[" + i + "] width");
      });
      if ("highlight" in d && d.highlight >= cols) throw new Error("highlight");
      if ("align" in d && d.align.length !== cols) throw new Error("align");
    } else if (name === "progress") {
      d.items.forEach((it, i) => {
        const top = "max" in it ? it.max : 100;
        if (top <= 0 || it.value < 0 || it.value > top) throw new Error(path + ".items[" + i + "] range");
      });
    } else if (name === "graph" || name === "state") {
      const nk = name === "graph" ? "nodes" : "states", ek = name === "graph" ? "edges" : "transitions", ids = /* @__PURE__ */ new Set();
      d[nk].forEach((n) => {
        if (ids.has(n.id)) throw new Error("dup id");
        ids.add(n.id);
        if (!("label" in n) && !(name === "state" && (n.kind === "start" || n.kind === "end"))) throw new Error("label required");
      });
      d[ek].forEach((e) => {
        if (!ids.has(e.from) || !ids.has(e.to)) throw new Error("edge endpoint");
      });
    } else if (name === "sequence") {
      const ids = /* @__PURE__ */ new Set();
      d.participants.forEach((p) => {
        if (ids.has(p.id)) throw new Error("dup id");
        ids.add(p.id);
      });
      d.steps.forEach((st) => {
        if ("note" in st || "over" in st) {
          if (!("note" in st) || !("over" in st) || ["from", "to", "text", "reply", "activate"].some((k) => k in st) || !ids.has(st.over)) throw new Error("note");
          return;
        }
        for (const k of ["from", "to", "text"]) if (!(k in st)) throw new Error("message " + k);
        if (!ids.has(st.from) || !ids.has(st.to)) throw new Error("participant");
      });
    } else if (name === "tree") {
      let n = 0;
      const walk = (x) => {
        n++;
        (x.children || []).forEach(walk);
      };
      walk(d.root);
      if (n > 40) throw new Error("tree too big");
    } else if (name === "architecture") {
      const g = /* @__PURE__ */ new Set(), ids = /* @__PURE__ */ new Set();
      d.groups.forEach((x) => {
        if (g.has(x.id)) throw new Error("dup group");
        g.add(x.id);
        x.nodes.forEach((n) => {
          if (ids.has(n.id)) throw new Error("dup node");
          ids.add(n.id);
        });
      });
      d.links.forEach((l) => {
        if (!ids.has(l.from) || !ids.has(l.to)) throw new Error("link endpoint");
      });
    } else if (name === "gantt") {
      const seen = /* @__PURE__ */ new Set();
      d.tasks.forEach((t) => {
        if ("id" in t) {
          if (seen.has(t.id)) throw new Error("dup id");
          seen.add(t.id);
        }
      });
      const sp = ganttResolve(d.tasks);
      const lo = Math.min(...sp.map((x) => x[0])), hi = Math.max(...sp.map((x) => x[1]));
      if ((hi - lo) / MS > 3650) throw new Error("span");
    } else if (name === "chart") {
      customChart(d);
    } else if (name === "timeline") {
      d.events.forEach((e) => {
        const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(e.when);
        if (m) {
          const dt = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3]));
          if (dt.getUTCFullYear() !== +m[1] || dt.getUTCMonth() !== +m[2] - 1 || dt.getUTCDate() !== +m[3]) throw new Error("date");
        }
      });
    }
  }
  function ganttResolve(tasks) {
    const ids = /* @__PURE__ */ new Map();
    tasks.forEach((t, i) => {
      if ("id" in t) ids.set(t.id, i);
    });
    const out = /* @__PURE__ */ new Map(), st = /* @__PURE__ */ new Map();
    const go = (i) => {
      if (out.has(i)) return out.get(i);
      if (st.get(i) === 1) throw new Error("gantt loop");
      st.set(i, 1);
      const t = tasks[i];
      let start, end;
      if ("start" in t) start = day(t.start);
      else if ("after" in t) {
        if (!ids.has(t.after)) throw new Error("after");
        start = go(ids.get(t.after))[1];
      } else throw new Error("needs start or after");
      if ("end" in t) end = day(t.end);
      else if ("days" in t) end = start + t.days * MS;
      else throw new Error("needs end or days");
      if (end < start) throw new Error("ends before start");
      const r = [start, end];
      out.set(i, r);
      st.set(i, 2);
      return r;
    };
    return tasks.map((_, i) => go(i));
  }
  function customChart(d) {
    const t = d.type, S = d.series, L = d.labels;
    const total = S.reduce((a, s) => a + (s.values ? s.values.length : 0) + (s.points ? s.points.length : 0), 0);
    if (total > 200) throw new Error("points");
    for (const s of S) {
      if (t === "scatter") {
        if (!s.points || s.values) throw new Error("scatter points");
      } else if (!s.values || s.points) throw new Error("values");
    }
    if (t === "scatter") {
      if (S.length > 3 || L) throw new Error("scatter");
    } else if (t === "histogram") {
      if (S.length !== 1 || S[0].values.length < 2) throw new Error("histogram");
    } else if (t === "gauge") {
      const top = "max" in d ? d.max : 100;
      if (S.length !== 1 || S[0].values.length !== 1 || top <= 0 || S[0].values[0] < 0 || S[0].values[0] > top) throw new Error("gauge");
    } else {
      if (!L) throw new Error("labels");
      for (const s of S) if (s.values.length !== L.length) throw new Error("series length");
      const nonneg = S.every((s) => s.values.every((v) => v >= 0));
      if (t === "pie" || t === "donut") {
        if (S.length !== 1 || L.length < 2 || L.length > 8 || !nonneg || !S[0].values.some((v) => v > 0)) throw new Error("pie");
      }
      if (t === "radar" && (L.length < 3 || L.length > 8 || !nonneg)) throw new Error("radar");
      if (t === "stacked" && !nonneg) throw new Error("stacked");
      if (t === "heatmap" && (L.length < 2 || L.length > 12)) throw new Error("heatmap");
    }
  }
  function validate(args) {
    if (!SCHEMA) throw new Error("schema not loaded");
    if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("args");
    const comps = SCHEMA.components, name = args.component;
    if (typeof name !== "string" || !Object.prototype.hasOwnProperty.call(comps, name)) throw new Error("component");
    for (const k of Object.keys(args)) if (!["component", "title", "data"].includes(k)) throw new Error("unknown " + k);
    if (!("data" in args)) throw new Error("data");
    const out = { component: name };
    if ("title" in args) {
      const t = ctext(args.title, "title", { max: SCHEMA.title_max, min: 0 });
      if (t.trim()) out.title = t;
    }
    const data = cobj(comps[name].fields, args.data, name);
    if (comps[name].custom) custom(comps[name].custom, data, name);
    if (JSON.stringify(data).length > (comps[name].max_chars || SCHEMA.max_data_chars)) throw new Error("too large");
    out.data = data;
    return out;
  }
  function legacy(a) {
    if (!a || typeof a !== "object") return a;
    const t = a.title ? { title: a.title } : {};
    if (a.kind === "metric") return __spreadProps(__spreadValues({ component: "stats" }, t), { data: { items: [__spreadValues({ label: a.label, value: a.value }, a.detail ? { note: a.detail } : {})] } });
    if (a.kind === "comparison" && Array.isArray(a.items)) return __spreadProps(__spreadValues({ component: "stats" }, t), { data: { items: a.items.map((i) => __spreadValues({ label: i && i.label, value: i && i.value }, i && i.description ? { note: i.description } : {})) } });
    if (a.kind === "timeline" && Array.isArray(a.events)) return __spreadProps(__spreadValues({ component: "timeline" }, t), { data: { events: a.events.map((e) => __spreadValues({ when: e && e.date, title: e && e.title }, e && e.detail ? { text: e.detail } : {})) } });
    return a;
  }
  function legacyChart(a) {
    if (!a || typeof a !== "object" || !Array.isArray(a.data) || !["bar", "line", "scatter"].includes(a.kind)) return a;
    const pts = a.data.filter((p) => p && typeof p === "object"), d = { type: a.kind };
    if (typeof a.x_label === "string" && a.x_label) d.x_label = a.x_label.slice(0, 40);
    if (typeof a.y_label === "string" && a.y_label) d.y_label = a.y_label.slice(0, 40);
    if (a.kind === "scatter") d.series = [{ name: "Points", points: pts.map((p, i) => [p.x === void 0 ? i + 1 : p.x, p.y]) }];
    else {
      d.labels = pts.map((p, i) => String(p.label === void 0 ? p.x === void 0 ? i + 1 : p.x : p.label).slice(0, 24) || "-");
      d.series = [{ name: String(a.y_label || "Value").slice(0, 30), values: pts.map((p) => p.y) }];
    }
    return __spreadProps(__spreadValues({ component: "chart" }, a.title ? { title: a.title } : {}), { data: d });
  }
  function callOf(p) {
    let a;
    try {
      a = JSON.parse(p.args || "");
    } catch (e) {
      return null;
    }
    if (p.name === "render_widget") a = legacy(a);
    else if (p.name === "draw_chart") a = legacyChart(a);
    try {
      return validate(a);
    } catch (e) {
      return null;
    }
  }
  const TONE = { info: "Note", success: "Done", warning: "Warning", danger: "Danger" };
  function fallback(c) {
    const d = c.data, L = [];
    const t = c.title ? "**" + c.title + "**\n" : "";
    const v = (x) => String(x);
    switch (c.component) {
      case "callout":
        return t + "> **" + (d.title || TONE[d.tone]) + ":** " + d.text;
      case "stats":
        return t + d.items.map((i) => "- " + i.label + ": " + v(i.value) + (i.unit ? " " + i.unit : "") + (i.delta ? " (" + i.delta + ")" : "") + (i.note ? " - " + i.note : "")).join("\n");
      case "cards":
        return t + d.items.map((i) => "- **" + i.title + "**" + (i.badge ? " (" + i.badge + ")" : "") + (i.text ? ": " + i.text : "") + (i.facts ? "; " + i.facts.map((f) => f.k + ": " + f.v).join("; ") : "")).join("\n");
      case "tabs":
        return t + d.tabs.map((x) => "### " + x.label + "\n" + x.text + (x.code ? "\n```" + (x.language || "") + "\n" + x.code + "\n```" : "")).join("\n\n");
      case "accordion":
        return t + d.items.map((i) => "**" + i.title + "**\n" + i.text).join("\n\n");
      case "timeline":
        return t + d.events.map((e) => "- " + e.when + " - " + e.title + (e.text ? ": " + e.text : "")).join("\n");
      case "proscons":
        L.push(t + "**Pros**", ...d.pros.map((x) => "- " + x), "**Cons**", ...d.cons.map((x) => "- " + x));
        if (d.verdict) L.push("**Verdict:** " + d.verdict);
        return L.join("\n");
      case "progress":
        return t + d.items.map((i) => {
          const m = "max" in i ? i.max : 100;
          return "- " + i.label + ": " + i.value + "/" + m + " (" + Math.round(100 * i.value / m) + "%)" + (i.note ? " - " + i.note : "");
        }).join("\n");
      case "links":
        return t + d.items.map((i) => "- [" + i.title + "](" + i.url + ")" + (i.text ? " - " + i.text : "")).join("\n");
      case "kv":
        return t + d.items.map((i) => "- **" + i.k + ":** " + i.v).join("\n");
      case "table": {
        const row = (r) => "| " + r.map((x) => String(x).replace(/\|/g, "\\|")).join(" | ") + " |";
        return t + row(d.columns) + "\n" + row(d.columns.map(() => "---")) + "\n" + d.rows.map(row).join("\n");
      }
      case "steps":
        return t + d.steps.map((s, i) => i + 1 + ". " + s.title + (s.text ? " - " + s.text : "")).join("\n");
    }
    return FB[c.component] ? t + FB[c.component](d, c) : "";
  }
  const h = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = String(text);
    return e;
  };
  const num = (x) => typeof x === "number";
  let uid = 0;
  const nid = (p) => "rc" + p + ++uid;
  const host = (u) => {
    try {
      return new URL(u).hostname.replace(/^www\./, "");
    } catch (e) {
      return "";
    }
  };
  const GLYPH = { info: "i", success: "\u2713", warning: "!", danger: "\xD7" };
  const SVGNS = "http://www.w3.org/2000/svg";
  const sv = (tag, attrs, text) => {
    const e = document.createElementNS(SVGNS, tag);
    if (attrs) for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = String(text);
    return e;
  };
  function sparkline(vals, trend) {
    const W = 100, H = 26, lo = Math.min(...vals), hi = Math.max(...vals), sp = hi - lo || 1, n = vals.length;
    const pts = vals.map((v, i) => [i / (n - 1) * (W - 4) + 2, H - 3 - (v - lo) / sp * (H - 6)]);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}`, class: "rc-spark-svg", preserveAspectRatio: "none" });
    svg.append(sv("polyline", { points: pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" "), class: "rc-spark-line trend-" + (trend || "flat"), fill: "none" }));
    const l = pts[n - 1];
    svg.append(sv("circle", { cx: l[0].toFixed(1), cy: l[1].toFixed(1), r: "2.5", class: "rc-spark-dot trend-" + (trend || "flat") }));
    return svg;
  }
  let _ctx = null;
  function tw(text, font) {
    if (!_ctx) {
      _ctx = document.createElement("canvas").getContext("2d");
    }
    _ctx.font = font || "13px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
    return _ctx.measureText(String(text)).width;
  }
  function wrap(text, maxW, font, maxLines) {
    const words = String(text).split(/\s+/).filter(Boolean), lines = [];
    let cur = "";
    const push = (l) => lines.push(l);
    for (let w of words) {
      while (tw(w, font) > maxW) {
        let k = w.length;
        while (k > 1 && tw(w.slice(0, k), font) > maxW) k--;
        if (cur) {
          push(cur);
          cur = "";
        }
        push(w.slice(0, k));
        w = w.slice(k);
      }
      const t = cur ? cur + " " + w : w;
      if (tw(t, font) <= maxW) cur = t;
      else {
        push(cur);
        cur = w;
      }
    }
    if (cur) push(cur);
    if (maxLines && lines.length > maxLines) {
      lines.length = maxLines;
      let l = lines[maxLines - 1];
      while (l.length > 1 && tw(l + "\u2026", font) > maxW) l = l.slice(0, -1);
      lines[maxLines - 1] = l + "\u2026";
    }
    return lines;
  }
  function onResize(el, cb) {
    let last = -1, raf = 0;
    const run = () => {
      raf = 0;
      const w = Math.round(el.getBoundingClientRect().width);
      if (w && w !== last) {
        last = w;
        cb(w);
      }
    };
    if (window.ResizeObserver) {
      const ro = new ResizeObserver(() => {
        if (!raf) raf = requestAnimationFrame(run);
      });
      ro.observe(el);
    }
    run();
  }
  function makeTip(host2) {
    const t = h("div", "rc-tip");
    t.setAttribute("role", "tooltip");
    t.hidden = true;
    host2.append(t);
    return {
      show(target, title, lines, at) {
        t.replaceChildren();
        if (title) t.append(h("strong", "", title));
        for (const l of lines || []) if (l) t.append(h("span", "", l));
        t.hidden = false;
        const hb = host2.getBoundingClientRect(), r = at ? { left: at[0] + hb.left, right: at[0] + hb.left, top: at[1] + hb.top, bottom: at[1] + hb.top, width: 0 } : target.getBoundingClientRect();
        const tb = t.getBoundingClientRect();
        const sx = host2.scrollLeft || 0, sy = host2.scrollTop || 0;
        let x = r.left - hb.left + sx + r.width / 2 - tb.width / 2, y = r.top - hb.top + sy - tb.height - 8;
        if (y < sy) y = r.bottom - hb.top + sy + 8;
        x = Math.max(sx, Math.min(x, sx + hb.width - tb.width));
        t.style.left = Math.round(x) + "px";
        t.style.top = Math.round(y) + "px";
      },
      hide() {
        t.hidden = true;
      }
    };
  }
  function bindTip(tip, target, title, lines) {
    target.addEventListener("pointerenter", () => tip.show(target, title, lines));
    target.addEventListener("pointerleave", () => tip.hide());
    target.addEventListener("focus", () => tip.show(target, title, lines));
    target.addEventListener("blur", () => tip.hide());
  }
  const R = {};
  Object.assign(R, {
    callout(d) {
      const el = h("aside", "rc-callout tone-" + d.tone);
      el.setAttribute("role", d.tone === "danger" ? "alert" : "status");
      const ic = h("span", "rc-icon", GLYPH[d.tone]);
      ic.setAttribute("aria-hidden", "true");
      const b = h("div", "rc-callout-body");
      b.append(h("strong", "rc-callout-title", d.title || TONE[d.tone]), h("p", "", d.text));
      el.append(ic, b);
      return el;
    },
    stats(d) {
      const dl = h("dl", "rc-stats");
      for (const i of d.items) {
        const box = h("div", "rc-stat"), dd = h("dd", "rc-stat-value", i.value);
        if (i.unit) dd.append(h("span", "rc-stat-unit", " " + i.unit));
        box.append(h("dt", "rc-stat-label", i.label), dd);
        if (i.delta) {
          const t = i.trend || "flat", dl2 = h("dd", "rc-delta trend-" + t);
          dl2.append(h("span", "rc-arrow", t === "up" ? "\u25B2" : t === "down" ? "\u25BC" : "\u2013"), h("span", "", i.delta));
          dl2.setAttribute("aria-label", (t === "up" ? "up " : t === "down" ? "down " : "") + i.delta);
          box.append(dl2);
        }
        if (i.note) box.append(h("dd", "rc-stat-note", i.note));
        if (i.spark) {
          const sp = h("dd", "rc-spark");
          sp.setAttribute("aria-hidden", "true");
          sp.append(sparkline(i.spark, i.trend));
          box.append(sp);
        }
        dl.append(box);
      }
      return dl;
    },
    cards(d) {
      const ul = h("ul", "rc-cards");
      for (const i of d.items) {
        const li = h("li", "rc-card"), top = h("div", "rc-card-top");
        top.append(h("strong", "rc-card-title", i.title));
        if (i.badge) top.append(h("span", "rc-badge", i.badge));
        li.append(top);
        if (i.text) li.append(h("p", "rc-card-text", i.text));
        if (i.facts && i.facts.length) {
          const dl = h("dl", "rc-facts");
          for (const f of i.facts) {
            const r = h("div");
            r.append(h("dt", "", f.k), h("dd", "", f.v));
            dl.append(r);
          }
          li.append(dl);
        }
        ul.append(li);
      }
      return ul;
    },
    tabs(d) {
      const root = h("div", "rc-tabs"), list = h("div", "rc-tablist"), panels = h("div", "rc-tabpanels"), base = nid("t");
      list.setAttribute("role", "tablist");
      const tabs = [], pans = [];
      const select = (k, focus) => {
        tabs.forEach((t, j) => {
          const on = j === k;
          t.setAttribute("aria-selected", on);
          t.tabIndex = on ? 0 : -1;
          pans[j].classList.toggle("rc-on", on);
          pans[j].toggleAttribute("inert", !on);
          pans[j].setAttribute("aria-hidden", on ? "false" : "true");
        });
        if (focus) tabs[k].focus();
      };
      d.tabs.forEach((x, i) => {
        const t = h("button", "rc-tab", x.label);
        t.type = "button";
        t.id = base + "-t" + i;
        t.setAttribute("role", "tab");
        t.setAttribute("aria-controls", base + "-p" + i);
        t.addEventListener("click", () => select(i));
        t.addEventListener("keydown", (e) => {
          const n = tabs.length;
          let k = null;
          if (e.key === "ArrowRight") k = (i + 1) % n;
          else if (e.key === "ArrowLeft") k = (i + n - 1) % n;
          else if (e.key === "Home") k = 0;
          else if (e.key === "End") k = n - 1;
          if (k != null) {
            e.preventDefault();
            select(k, true);
          }
        });
        const p = h("div", "rc-tabpanel");
        p.id = base + "-p" + i;
        p.setAttribute("role", "tabpanel");
        p.setAttribute("aria-labelledby", t.id);
        p.tabIndex = 0;
        p.append(h("p", "", x.text));
        if (x.code) {
          const box = h("div", "rc-code"), pre = h("pre"), code = h("code", "", x.code);
          if (x.language) code.setAttribute("data-lang", x.language);
          pre.append(code);
          const cp = h("button", "rc-copy", "Copy");
          cp.type = "button";
          cp.setAttribute("aria-label", "Copy code for " + x.label);
          cp.addEventListener("click", () => {
            try {
              navigator.clipboard.writeText(x.code).then(() => {
                cp.textContent = "Copied";
                setTimeout(() => cp.textContent = "Copy", 1200);
              });
            } catch (e) {
            }
          });
          box.append(cp, pre);
          p.append(box);
        }
        tabs.push(t);
        pans.push(p);
        list.append(t);
        panels.append(p);
      });
      root.append(list, panels);
      select(0);
      return root;
    },
    accordion(d) {
      const root = h("div", "rc-acc"), base = nid("a");
      d.items.forEach((x, i) => {
        const item = h("div", "rc-acc-item"), hd = h("h4", "rc-acc-h"), b = h("button", "rc-acc-btn");
        b.type = "button";
        b.setAttribute("aria-expanded", "false");
        b.setAttribute("aria-controls", base + "-" + i);
        b.id = base + "-b" + i;
        b.append(h("span", "", x.title), h("span", "rc-chev", "\u25BE"));
        b.lastChild.setAttribute("aria-hidden", "true");
        const p = h("div", "rc-acc-panel");
        p.id = base + "-" + i;
        p.setAttribute("role", "region");
        p.setAttribute("aria-labelledby", b.id);
        p.hidden = true;
        p.append(h("p", "", x.text));
        b.addEventListener("click", () => {
          const o = b.getAttribute("aria-expanded") !== "true";
          b.setAttribute("aria-expanded", o);
          p.hidden = !o;
          item.classList.toggle("rc-open", o);
        });
        hd.append(b);
        item.append(hd, p);
        root.append(item);
      });
      return root;
    },
    timeline(d) {
      const ol = h("ol", "rc-timeline");
      for (const e of d.events) {
        const li = h("li"), t = h("time", "", e.when);
        li.append(t, h("strong", "rc-tl-title", e.title));
        if (e.text) li.append(h("p", "rc-tl-text", e.text));
        ol.append(li);
      }
      return ol;
    },
    proscons(d) {
      const root = h("div", "rc-pc");
      const col = (cls, label, glyph, items) => {
        const s = h("section", "rc-pc-col " + cls);
        s.append(h("h4", "rc-pc-h", label));
        const ul = h("ul");
        for (const x of items) {
          const li = h("li");
          const g = h("span", "rc-pc-g", glyph);
          g.setAttribute("aria-hidden", "true");
          li.append(g, h("span", "", x));
          ul.append(li);
        }
        s.append(ul);
        return s;
      };
      root.append(col("rc-pros", "Pros", "\u2713", d.pros), col("rc-cons", "Cons", "\xD7", d.cons));
      if (d.verdict) {
        const v = h("p", "rc-verdict");
        v.append(h("strong", "", "Verdict: "), document.createTextNode(d.verdict));
        root.append(v);
      }
      return root;
    },
    progress(d) {
      const root = h("div", "rc-progress");
      for (const i of d.items) {
        const top = "max" in i ? i.max : 100, pct = Math.max(0, Math.min(100, 100 * i.value / top)), row = h("div", "rc-prog-row"), hd = h("div", "rc-prog-head");
        const lbl = h("span", "rc-prog-label", i.label), val = h("span", "rc-prog-val", "max" in i ? i.value + " / " + top : Math.round(i.value * 10) / 10 + "%");
        hd.append(lbl, val);
        const bar = h("div", "rc-bar");
        bar.setAttribute("role", "progressbar");
        bar.setAttribute("aria-label", i.label);
        bar.setAttribute("aria-valuemin", "0");
        bar.setAttribute("aria-valuemax", top);
        bar.setAttribute("aria-valuenow", i.value);
        const fill2 = h("div", "rc-bar-fill");
        fill2.style.width = pct + "%";
        bar.append(fill2);
        row.append(hd, bar);
        if (i.note) row.append(h("div", "rc-prog-note", i.note));
        root.append(row);
      }
      return root;
    },
    links(d) {
      const ul = h("ul", "rc-links");
      for (const i of d.items) {
        const li = h("li"), a = h("a", "rc-link");
        a.href = new URL(i.url).href;
        a.target = "_blank";
        a.rel = "noopener noreferrer nofollow";
        a.append(h("span", "rc-link-title", i.title), h("span", "rc-link-site", host(i.url)));
        if (i.text) a.append(h("span", "rc-link-text", i.text));
        li.append(a);
        ul.append(li);
      }
      return ul;
    },
    kv(d) {
      const dl = h("dl", "rc-kv");
      for (const i of d.items) {
        const r = h("div", "rc-kv-row");
        r.append(h("dt", "", i.k), h("dd", "", i.v));
        dl.append(r);
      }
      return dl;
    },
    table(d) {
      const wrap2 = h("div", "rc-table-wrap");
      wrap2.tabIndex = 0;
      wrap2.setAttribute("role", "region");
      wrap2.setAttribute("aria-label", "Table");
      const t = h("table", "rc-table"), th = h("thead"), hr = h("tr"), tb = h("tbody");
      const numCol = (i) => d.rows.every((r) => num(r[i]));
      const al = (i) => (d.align ? d.align[i] === "right" : numCol(i)) ? " rc-right" : "";
      d.columns.forEach((c, i) => {
        const e = h("th", "rc-col" + al(i) + (d.highlight === i ? " rc-hl" : ""), c);
        e.scope = "col";
        hr.append(e);
      });
      th.append(hr);
      for (const r of d.rows) {
        const tr = h("tr");
        r.forEach((c, i) => {
          const e = i === 0 ? h("th", "rc-rowh", c) : h("td", al(i).trim() + (d.highlight === i ? " rc-hl" : ""), c);
          if (i === 0) e.scope = "row";
          tr.append(e);
        });
        tb.append(tr);
      }
      t.append(th, tb);
      wrap2.append(t);
      return wrap2;
    },
    steps(d) {
      const ol = h("ol", "rc-steps");
      for (const s of d.steps) {
        const li = h("li"), b = h("div", "rc-step-body");
        b.append(h("strong", "rc-step-title", s.title));
        if (s.text) b.append(h("p", "rc-step-text", s.text));
        li.append(b);
        ol.append(li);
      }
      return ol;
    }
  });
  const NORAW = /* @__PURE__ */ new Set();
  const MODS = { flowchart: "graph", state: "graph", sequence: "graph", tree: "graph", architecture: "graph", cycle: "graph", matrix: "graph", venn: "graph", gantt: "graph", chart: "viz" };
  const FB = {}, LOADED = {};
  function need(name) {
    if (R[name]) return true;
    const m = MODS[name];
    if (!m || LOADED[m]) return false;
    LOADED[m] = 1;
    const e = document.createElement("script");
    e.src = BASE + "widgets-" + m + ".js";
    e.onload = () => refreshAll();
    e.onerror = () => {
      LOADED[m] = 0;
    };
    document.head.append(e);
    return false;
  }
  const SKEL = { flowchart: 280, state: 280, sequence: 260, tree: 220, architecture: 300, cycle: 400, matrix: 380, venn: 320, gantt: 260, chart: 300, callout: 90, stats: 120, cards: 150, tabs: 150, accordion: 150, timeline: 210, proscons: 160, progress: 120, links: 150, kv: 170, table: 200, steps: 210 };
  function render(c) {
    const root = h("section", "rc rcw rcw-" + c.component + (c.component === "callout" ? " rc-bare" : ""));
    root.setAttribute("role", "group");
    root.setAttribute("aria-label", c.title || { callout: "Callout", stats: "Statistics", cards: "Cards", tabs: "Tabs", accordion: "Accordion", timeline: "Timeline", proscons: "Pros and cons", progress: "Progress", links: "Links", kv: "Details", table: "Table", steps: "Steps", flowchart: "Flowchart", state: "State diagram", sequence: "Sequence diagram", tree: "Tree", architecture: "Architecture diagram", cycle: "Cycle", matrix: "Matrix", venn: "Venn diagram", gantt: "Gantt chart", chart: "Chart" }[c.component]);
    if (c.title) root.append(h("h3", "rc-title", c.title));
    root.append(R[c.component](c.data, c));
    if (!NORAW.has(c.component)) {
      const raw = h("details", "rc-raw"), sm = h("summary", "", "Show data");
      raw.append(sm, h("pre", "", JSON.stringify(c.data, null, 1)));
      root.append(raw);
    }
    return root;
  }
  function estimate(name, args) {
    const base = SKEL[name] || 120, count = (re) => (args.match(re) || []).length, titled = /^\{\s*"component"[^}]*?"title"/.test(args) || /"title"\s*:\s*"[^"]*"\s*,\s*"data"/.test(args) ? 32 : 0;
    const objs = Math.max(0, count(/\{/g) - 1);
    switch (name) {
      case "table":
        return Math.max(base, titled + 56 + 37 * (count(/\]\s*,\s*\[/g) + 1));
      case "steps":
        return Math.max(base, titled + 40 + 54 * objs);
      case "timeline":
        return Math.max(base, titled + 40 + 60 * objs);
      case "kv":
        return Math.max(base, titled + 36 + 38 * objs);
      case "accordion":
        return Math.max(base, titled + 36 + 46 * objs);
      case "links":
        return Math.max(base, titled + 36 + 76 * objs);
      case "progress":
        return Math.max(base, titled + 36 + 48 * objs);
      case "cards":
        return Math.max(base, titled + 40 + 138 * Math.ceil(Math.max(1, count(/\{\s*"title"/g)) / 2));
      case "stats":
        return Math.max(base, titled + 140 + (args.includes('"note"') ? 20 : 0));
      case "proscons":
        return Math.max(base, titled + 80 + 26 * Math.ceil(((args.match(/"\s*,\s*"/g) || []).length + 2) / 2));
      case "tabs": {
        let m = 0;
        for (const x of args.matchAll(/"(?:text|code)"\s*:\s*"((?:[^"\\]|\\.)*)"/g)) m = Math.max(m, x[1].length);
        return Math.max(base, titled + 90 + 21 * Math.ceil(m / 90) + (args.includes('"code"') ? 64 : 0));
      }
    }
    return base;
  }
  function skeleton(name) {
    const e = h("div", "rc rc-skel");
    e.setAttribute("aria-busy", "true");
    e.setAttribute("role", "status");
    e.setAttribute("aria-label", "Preparing " + (name || "component"));
    e.style.minHeight = (SKEL[name] || 120) + "px";
    for (let i = 0; i < 3; i++) e.append(h("span", "rc-skel-line"));
    return e;
  }
  function reset(n) {
    n._rcWait = false;
    n._rcKey = null;
    n._rcDrawn = null;
    n._rcSkel = false;
    n.classList.remove("rc-tool");
  }
  function fill(n, p) {
    if (!NAMES.has(p.name)) return false;
    if (p.status === "error" || p.status === "denied" || p.off) {
      reset(n);
      return false;
    }
    const args = p.args || "", key = args + "|" + (SCHEMA ? 1 : 0) + "|" + (p.status === "done" ? 1 : 0);
    if (n._rcKey === key) return true;
    let c = SCHEMA && args.endsWith("}") ? callOf(p) : null;
    if (c && n._rcDrawn === args) {
      n._rcKey = key;
      return true;
    }
    if (c && !need(c.component)) {
      c = null;
      n._rcWait = true;
    }
    if (!c && p.status === "done" && SCHEMA && !n._rcWait) {
      reset(n);
      return false;
    }
    n._rcKey = key;
    n.classList.add("rc-tool");
    n._toolHead = null;
    const m = /"component"\s*:\s*"([a-z]+)"/.exec(args), name = m && m[1];
    if (!c && n._rcSkel && n._rcName === name && n.firstChild) {
      n.firstChild.style.minHeight = estimate(name, args) + "px";
      return true;
    }
    n._rcSkel = !c;
    n._rcName = name;
    n._rcDrawn = c ? args : null;
    n.replaceChildren(c ? render(c) : skeleton(name));
    if (!c) n.firstChild.style.minHeight = estimate(name, args) + "px";
    return true;
  }
  function textFor(p) {
    const c = SCHEMA && NAMES.has(p.name) && p.status === "done" ? callOf(p) : null;
    return c ? fallback(c) : null;
  }
  function refreshAll() {
    document.querySelectorAll(".tool").forEach((n) => {
      if (n._p && NAMES.has(n._p.name)) {
        n._rcKey = null;
        fill(n, n._p);
      }
    });
  }
  const ready = SCHEMA ? Promise.resolve() : fetch(BASE + "component-schemas.json").then((r) => r.json()).then((j) => {
    SCHEMA = j;
    refreshAll();
  }).catch(() => {
  });
  window.StudioWidgets = {
    handles: (n) => NAMES.has(n),
    fill,
    textFor,
    fallback,
    validate,
    render,
    legacy,
    ready,
    get schema() {
      return SCHEMA;
    },
    register(name, def) {
      R[name] = def.render;
      if (def.fallback) FB[name] = def.fallback;
      if (def.noRaw) NORAW.add(name);
    },
    whenReady(name) {
      need(name);
      return new Promise((ok) => {
        const t = setInterval(() => {
          if (R[name]) {
            clearInterval(t);
            ok();
          }
        }, 25);
        setTimeout(() => {
          clearInterval(t);
          ok();
        }, 6e3);
      });
    },
    u: { h, sv, tw, wrap, onResize, makeTip, bindTip, ganttResolve, day, MS, ROLES },
    need,
    get R() {
      return R;
    }
  };
})();
