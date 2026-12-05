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
  const SW = window.StudioWidgets, { h, sv, tw, wrap, onResize, makeTip, bindTip, ganttResolve, day, MS } = SW.u;
  const FONT = () => "13px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
  const FONTB = () => "600 13px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
  const F11 = () => "11.5px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
  const role = (r) => "rc-role-" + (r || "none");
  const col = (i) => "var(--rc-s" + (i % 8 + 1) + ")";
  const trunc = (t, w, font) => {
    if (tw(t, font) <= w) return t;
    while (t.length > 1 && tw(t + "\u2026", font) > w) t = t.slice(0, -1);
    return t + "\u2026";
  };
  const fmtD = (ms) => {
    const d = new Date(ms);
    return d.toLocaleString("en-US", { month: "short", day: "numeric", timeZone: "UTC" });
  };
  const fmtFull = (ms) => new Date(ms).toISOString().slice(0, 10);
  const scroller = () => {
    const s = h("div", "rc-scroll");
    s.tabIndex = 0;
    s.setAttribute("role", "region");
    return s;
  };
  function autoFit(sc, canvas, W, H, minS) {
    const outer = h("div", "rc-fitwrap");
    outer.style.cssText = `position:relative;margin:0 auto;width:${W}px;height:${H}px`;
    canvas.style.transformOrigin = "0 0";
    outer.append(canvas);
    sc.prepend(outer);
    onResize(sc, (w) => {
      const s = Math.max(minS, Math.min(1, (w - 2) / W));
      canvas.style.transform = s < 1 ? `scale(${s})` : "";
      outer.style.width = Math.round(W * s) + "px";
      outer.style.height = Math.round(H * s) + "px";
    });
  }
  function sizeNode(n, dir) {
    const f = FONT(), fb = FONTB(), shape = n.shape;
    if (shape === "dot") return { w: 18, h: 18, lines: [], sub: null };
    if (shape === "enddot") return { w: 24, h: 24, lines: [], sub: null };
    const maxW = shape === "decision" ? 112 : shape === "io" ? 140 : 156;
    const lines = wrap(n.label || "", maxW, fb, shape === "decision" ? 3 : 2), sub = n.sub ? trunc(n.sub, shape === "decision" ? 112 : 156, f) : null;
    const lw = Math.max(...lines.map((l) => tw(l, fb)), sub ? tw(sub, f) : 0);
    let w = Math.max(shape === "start" || shape === "end" ? 96 : 120, Math.ceil(lw) + (shape === "decision" ? 72 : shape === "io" ? 52 : 36)), hh = lines.length * 18 + (sub ? 17 : 0) + (shape === "decision" ? 40 : 22);
    if (shape === "start" || shape === "end") hh = Math.max(44, hh);
    if (shape === "decision") {
      hh = Math.max(76, hh);
      w = Math.max(150, w);
    }
    hh = Math.max(48, hh);
    return { w: Math.min(w, shape === "decision" ? 220 : 200), h: hh, lines, sub };
  }
  function layered(nodes, edges, dir) {
    const N = nodes.length, idx = new Map(nodes.map((n, i) => [n.id, i])), LR = dir === "LR";
    const main = (n) => LR ? n.w : n.h, cross = (n) => LR ? n.h : n.w;
    const es = edges.filter((e) => e.from !== e.to).map((e) => __spreadProps(__spreadValues({}, e), { a: idx.get(e.from), b: idx.get(e.to) }));
    const out = Array.from({ length: N }, () => []);
    es.forEach((e) => out[e.a].push(e));
    const state = new Array(N).fill(0);
    const dfs = (u) => {
      state[u] = 1;
      for (const e of out[u]) {
        if (state[e.b] === 1) e.rev = true;
        else if (state[e.b] === 0) dfs(e.b);
      }
      state[u] = 2;
    };
    for (let i = 0; i < N; i++) if (!state[i]) dfs(i);
    es.forEach((e) => {
      e.u = e.rev ? e.b : e.a;
      e.v = e.rev ? e.a : e.b;
    });
    const indeg = new Array(N).fill(0), dag = Array.from({ length: N }, () => []);
    es.forEach((e) => {
      dag[e.u].push(e);
      indeg[e.v]++;
    });
    const rank = new Array(N).fill(0), q = [];
    indeg.forEach((d, i) => {
      if (!d) q.push(i);
    });
    for (let k = 0; k < q.length; k++) {
      const u = q[k];
      for (const e of dag[u]) {
        rank[e.v] = Math.max(rank[e.v], rank[u] + 1);
        if (--indeg[e.v] === 0) q.push(e.v);
      }
    }
    const exOf = (n) => n.loop ? LR ? 56 : 86 : 0;
    const all = nodes.map((n, i) => ({ id: n.id, real: true, i, rank: rank[i], m: main(n), c: cross(n) + exOf(n), ex: exOf(n) }));
    es.forEach((e) => {
      e.chain = [e.u];
      for (let r = rank[e.u] + 1; r < rank[e.v]; r++) {
        all.push({ real: false, rank: r, m: 0, c: 12 });
        e.chain.push(all.length - 1);
      }
      e.chain.push(e.v);
    });
    const R = Math.max(0, ...rank) + 1, layers = Array.from({ length: R }, () => []);
    all.forEach((n, i) => layers[n.rank].push(i));
    const nb = Array.from({ length: all.length }, () => ({ up: [], dn: [] }));
    es.forEach((e) => {
      for (let k = 0; k < e.chain.length - 1; k++) {
        nb[e.chain[k]].dn.push(e.chain[k + 1]);
        nb[e.chain[k + 1]].up.push(e.chain[k]);
      }
    });
    const pos = new Array(all.length);
    const reindex = () => layers.forEach((L) => L.forEach((v, k) => pos[v] = k));
    reindex();
    const sweep = (down) => {
      const order = down ? layers.map((_, r) => r).slice(1) : layers.map((_, r) => r).slice(0, -1).reverse();
      for (const r of order) {
        const L = layers[r], key = /* @__PURE__ */ new Map();
        L.forEach((v) => {
          const ns = down ? nb[v].up : nb[v].dn;
          key.set(v, ns.length ? ns.reduce((a, x) => a + pos[x], 0) / ns.length : pos[v]);
        });
        L.sort((x, y) => key.get(x) - key.get(y) || pos[x] - pos[y]);
        L.forEach((v, k) => pos[v] = k);
      }
    };
    for (let it = 0; it < 8; it++) {
      sweep(true);
      sweep(false);
    }
    const GAP = 34, cx = new Array(all.length).fill(0);
    layers.forEach((L) => {
      let x = 0;
      L.forEach((v) => {
        cx[v] = x + all[v].c / 2;
        x += all[v].c + GAP;
      });
    });
    const place = (L, want) => {
      const f = [], b = [];
      let x = -1e9;
      L.forEach((v, k) => {
        x = Math.max(want[k] - all[v].c / 2, x === -1e9 ? -1e9 : x + GAP);
        f[k] = x + all[v].c / 2;
        x += all[v].c;
      });
      x = 1e9;
      for (let k = L.length - 1; k >= 0; k--) {
        const v = L[k];
        x = Math.min(want[k] + all[v].c / 2, x === 1e9 ? 1e9 : x - GAP);
        b[k] = x - all[v].c / 2;
        x -= all[v].c;
      }
      L.forEach((v, k) => cx[v] = (f[k] + b[k]) / 2);
    };
    for (let it = 0; it < 10; it++) {
      const down = it % 2 === 0;
      const order = down ? layers.map((_, r) => r).slice(1) : layers.map((_, r) => r).slice(0, -1).reverse();
      for (const r of order) {
        const L = layers[r];
        place(L, L.map((v) => {
          const ns = down ? nb[v].up : nb[v].dn;
          const o = down ? nb[v].dn : nb[v].up;
          const use = ns.length ? ns : o;
          return use.length ? use.reduce((a, x) => a + cx[x], 0) / use.length : cx[v];
        }));
      }
    }
    let minC = Infinity;
    all.forEach((n, i) => {
      minC = Math.min(minC, cx[i] - n.c / 2);
    });
    const RG = LR ? 74 : 58, bandSize = layers.map((L) => Math.max(0, ...L.map((v) => all[v].m)));
    const mpos = [];
    let acc = 0;
    layers.forEach((L, r) => {
      mpos[r] = acc + bandSize[r] / 2;
      acc += bandSize[r] + RG;
    });
    const total = acc - RG;
    const place2 = (i) => {
      const c = cx[i] - minC - (all[i].ex || 0) / 2, m = mpos[all[i].rank];
      return LR ? { x: m, y: c } : { x: c, y: m };
    };
    const centres = all.map((_, i) => place2(i));
    let maxC = 0;
    all.forEach((n, i) => {
      maxC = Math.max(maxC, cx[i] - minC + n.c / 2);
    });
    return { es, all, centres, R, mainTotal: total, crossTotal: maxC, loops: edges.filter((e) => e.from === e.to) };
  }
  function routes(L, nodes, dir, idx) {
    const LR = dir === "LR", P = (i) => L.centres[i], nodeAt = (i) => nodes[i];
    const portsOut = nodes.map(() => []), portsIn = nodes.map(() => []);
    L.es.forEach((e) => {
      portsOut[e.u].push(e);
      portsIn[e.v].push(e);
    });
    const crossOf = (i) => LR ? P(i).y : P(i).x;
    const assign = (list, sel, key) => list.forEach((arr, n) => {
      arr.sort((p, q) => crossOf(p.chain[key(p)]) - crossOf(q.chain[key(q)]));
      arr.forEach((e, k) => {
        e[sel] = (k + 1) / (arr.length + 1) - 0.5;
        e[sel + "n"] = arr.length;
      });
    });
    assign(portsOut, "po", (e) => 1);
    assign(portsIn, "pi", (e) => e.chain.length - 2);
    for (const e of L.es) {
      const A = nodeAt(e.u), B = nodeAt(e.v), pa = P(e.u), pb = P(e.v), span = (n) => LR ? n.h : n.w;
      const spread = (n, off, cnt) => n.shape === "decision" || n.shape === "dot" || n.shape === "enddot" || cnt < 2 ? 0 : off * Math.min(span(n) - 30, cnt * 26);
      const pts = [];
      const s = LR ? { x: pa.x + A.w / 2, y: pa.y + spread(A, e.po, e.pon) } : { x: pa.x + spread(A, e.po, e.pon), y: pa.y + A.h / 2 };
      const t = LR ? { x: pb.x - B.w / 2, y: pb.y + spread(B, e.pi, e.pin) } : { x: pb.x + spread(B, e.pi, e.pin), y: pb.y - B.h / 2 };
      pts.push(s);
      for (let k2 = 1; k2 < e.chain.length - 1; k2++) pts.push(P(e.chain[k2]));
      pts.push(t);
      e.pts = pts;
      let d = `M${pts[0].x.toFixed(1)},${pts[0].y.toFixed(1)}`;
      for (let k2 = 1; k2 < pts.length; k2++) {
        const p2 = pts[k2 - 1], q2 = pts[k2];
        if (LR) {
          const mx = (p2.x + q2.x) / 2;
          d += `C${mx.toFixed(1)},${p2.y.toFixed(1)} ${mx.toFixed(1)},${q2.y.toFixed(1)} ${q2.x.toFixed(1)},${q2.y.toFixed(1)}`;
        } else {
          const my = (p2.y + q2.y) / 2;
          d += `C${p2.x.toFixed(1)},${my.toFixed(1)} ${q2.x.toFixed(1)},${my.toFixed(1)} ${q2.x.toFixed(1)},${q2.y.toFixed(1)}`;
        }
      }
      e.d = d;
      const k = Math.floor((pts.length - 1) / 2), p = pts[k], q = pts[k + 1];
      e.mid = { x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 };
    }
  }
  function drawGraph(nodesIn, edgesIn, dir, kindState) {
    const LRdir = dir === "LR" ? "LR" : "TB";
    const nodes = nodesIn.map((n) => __spreadValues(__spreadValues({}, n), sizeNode(n, LRdir)));
    edgesIn.forEach((e) => {
      if (e.from === e.to) {
        const n = nodes.find((x) => x.id === e.from);
        if (n) n.loop = true;
      }
    });
    const L = layered(nodes, edgesIn, LRdir);
    routes(L, nodes, LRdir);
    const loopsOf = /* @__PURE__ */ new Map();
    L.loops.forEach((e) => {
      const i = nodes.findIndex((n) => n.id === e.from);
      loopsOf.set(i, e);
    });
    const PAD = 26, loopRoom = 0;
    const f11 = F11();
    const mt = L.mainTotal, ct = L.crossTotal;
    const W = Math.ceil((LRdir === "LR" ? mt : ct) + PAD * 2 + (LRdir === "LR" ? 0 : loopRoom)), Hh = Math.ceil((LRdir === "LR" ? ct : mt) + PAD * 2 + (LRdir === "LR" ? loopRoom / 2 : 0));
    const off = { x: PAD, y: PAD };
    const wrapEl = scroller(), canvas = h("div", "rc-canvas");
    canvas.style.width = W + "px";
    canvas.style.height = Hh + "px";
    const tip = makeTip(wrapEl);
    const svg = sv("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, class: "rc-gsvg", "aria-hidden": "true" });
    const defs = sv("defs");
    const mk = (id) => {
      const m = sv("marker", { id, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse", markerUnits: "userSpaceOnUse" });
      m.append(sv("path", { d: "M1,1.5L8.5,5L1,8.5Z", class: "rc-arrow" }));
      return m;
    };
    const mid = "rcm" + Math.random().toString(36).slice(2, 8);
    defs.append(mk(mid));
    svg.append(defs);
    const edgeLayer = sv("g"), nodeLayer = sv("g"), labelLayer = sv("g");
    svg.append(edgeLayer, nodeLayer, labelLayer);
    canvas.append(svg);
    const ctr = (i) => ({ x: L.centres[i].x + off.x + (LRdir === "LR" ? 0 : 0), y: L.centres[i].y + off.y });
    const outInfo = nodes.map(() => []);
    const idToNode = new Map(nodes.map((n, i) => [n.id, i]));
    edgesIn.forEach((e) => outInfo[idToNode.get(e.from)].push(e));
    nodes.forEach((n, i) => {
      const c = ctr(i), x = c.x - n.w / 2, y = c.y - n.h / 2, g = sv("g", { class: "rc-fn " + role(n.role) + " shape-" + (n.shape || "process") });
      let shape;
      if (n.shape === "decision") shape = sv("polygon", { points: `${c.x},${y} ${x + n.w},${c.y} ${c.x},${y + n.h} ${x},${c.y}` });
      else if (n.shape === "start" || n.shape === "end") shape = sv("rect", { x, y, width: n.w, height: n.h, rx: n.h / 2 });
      else if (n.shape === "io") {
        const k = 14;
        shape = sv("polygon", { points: `${x + k},${y} ${x + n.w},${y} ${x + n.w - k},${y + n.h} ${x},${y + n.h}` });
      } else if (n.shape === "dot") shape = sv("circle", { cx: c.x, cy: c.y, r: 9 });
      else if (n.shape === "enddot") {
        g.append(sv("circle", { cx: c.x, cy: c.y, r: 12, class: "rc-ring2" }));
        shape = sv("circle", { cx: c.x, cy: c.y, r: 6 });
      } else shape = sv("rect", { x, y, width: n.w, height: n.h, rx: 12 });
      shape.setAttribute("class", "rc-fshape");
      g.append(shape);
      nodeLayer.append(g);
      const box = h("div", "rc-fnode " + role(n.role) + " shape-" + (n.shape || "process"));
      box.style.cssText = `left:${x}px;top:${y}px;width:${n.w}px;height:${n.h}px`;
      const label = n.label || (n.shape === "dot" ? "Start" : n.shape === "enddot" ? "End" : "");
      box.tabIndex = 0;
      box.setAttribute("role", "group");
      box.setAttribute("aria-label", label + (n.sub ? ", " + n.sub : "") + (n.shape && n.shape !== "process" ? " (" + n.shape.replace("dot", "") + ")" : ""));
      if (n.shape !== "dot" && n.shape !== "enddot") {
        const inner = h("div", "rc-fin");
        if (n.glyph) {
          const gl = h("span", "rc-glyph", n.glyph);
          gl.setAttribute("aria-hidden", "true");
          inner.append(gl);
        }
        const tl = h("div", "rc-ftxt");
        n.lines.forEach((l) => tl.append(h("span", "rc-fl", l)));
        if (n.sub) tl.append(h("span", "rc-fsub", n.sub));
        inner.append(tl);
        box.append(inner);
      }
      const lines = [];
      if (n.sub) lines.push(n.sub);
      outInfo[i].slice(0, 5).forEach((e) => lines.push("\u2192 " + (e.label ? e.label + ": " : "") + nodes[idToNode.get(e.to)].label));
      if (n.label && n.lines.join(" ").replace(/…/g, "") !== n.label) lines.unshift(n.label);
      const showTitle = n.label || label;
      bindTip(tip, box, showTitle, lines);
      box.addEventListener("pointerenter", () => g.classList.add("hv"));
      box.addEventListener("pointerleave", () => g.classList.remove("hv"));
      box.addEventListener("focus", () => g.classList.add("hv"));
      box.addEventListener("blur", () => g.classList.remove("hv"));
      canvas.append(box);
    });
    const pill = (x, y, t, cls) => {
      const w = tw(t, f11) + 14, g = sv("g", { class: "rc-elabel " + (cls || "") });
      g.append(sv("rect", { x: x - w / 2, y: y - 10, width: w, height: 20, rx: 10 }), sv("text", { x, y: y + 4, "text-anchor": "middle" }, t));
      labelLayer.append(g);
    };
    L.es.forEach((e) => {
      const d = e.d.replace(/(-?\d+\.?\d*),(-?\d+\.?\d*)/g, (m, a, b) => (+a + off.x).toFixed(1) + "," + (+b + off.y).toFixed(1));
      const p = sv("path", { d, class: "rc-edge" + (e.rev ? " rev" : "") });
      if (e.rev) p.setAttribute("marker-start", "url(#" + mid + ")");
      else p.setAttribute("marker-end", "url(#" + mid + ")");
      edgeLayer.append(p);
      if (e.label) pill(e.mid.x + off.x, e.mid.y + off.y, e.label);
    });
    L.loops.forEach((e) => {
      const i = idToNode.get(e.from), n = nodes[i], c = ctr(i), x = c.x + n.w / 2, r = 26;
      const d = LRdir === "LR" ? `M${c.x + n.w * 0.15},${c.y + n.h / 2}C${c.x + n.w * 0.15},${c.y + n.h / 2 + r + 8} ${c.x - n.w * 0.15},${c.y + n.h / 2 + r + 8} ${c.x - n.w * 0.15},${c.y + n.h / 2 + 3}` : `M${x},${c.y - n.h * 0.18}C${x + r + 14},${c.y - n.h * 0.4} ${x + r + 14},${c.y + n.h * 0.4} ${x + 2},${c.y + n.h * 0.18}`;
      const p = sv("path", { d, class: "rc-edge" });
      p.setAttribute("marker-end", "url(#" + mid + ")");
      edgeLayer.append(p);
      if (e.label) pill(LRdir === "LR" ? c.x : x + r + 36, LRdir === "LR" ? c.y + n.h / 2 + r + 16 : c.y, e.label);
    });
    autoFit(wrapEl, canvas, W, Hh, 0.62);
    return { el: wrapEl, W, H: Hh };
  }
  const nodeArr = (d, state) => state ? d.states.map((s) => ({ id: s.id, label: s.label, sub: s.sub, role: s.role, shape: s.kind === "start" ? "dot" : s.kind === "end" ? "enddot" : "state" })) : d.nodes;
  function flowHost(nodes, edges, dir) {
    const root = h("div", "rc-flow");
    let cur = null;
    const build = (w) => {
      const want = dir === "LR" && w < 520 ? "TB" : dir || "TB";
      if (want === cur) return;
      cur = want;
      root.replaceChildren(drawGraph(nodes, edges, want).el);
    };
    build(0);
    onResize(root, build);
    return root;
  }
  function renderFlow(d, c) {
    return flowHost(d.nodes, d.edges, d.direction);
  }
  function renderState(d, c) {
    const nodes = d.states.map((s) => ({ id: s.id, label: s.label, sub: s.sub, role: s.role, shape: s.kind === "start" ? "dot" : s.kind === "end" ? "enddot" : "process" }));
    return flowHost(nodes, d.transitions, d.direction);
  }
  const nameOf = (arr, id, k) => {
    const n = arr.find((x) => x.id === id);
    return n ? n.label || (n.kind === "start" ? "Start" : n.kind === "end" ? "End" : id) : id;
  };
  SW.register("flowchart", { render: renderFlow, noRaw: false, fallback: (d) => "Flow (" + (d.direction || "TB") + "):\n" + d.edges.map((e) => "- " + nameOf(d.nodes, e.from) + " -> " + nameOf(d.nodes, e.to) + (e.label ? " (" + e.label + ")" : "")).join("\n") + d.nodes.filter((n) => !d.edges.some((e) => e.from === n.id || e.to === n.id)).map((n) => "\n- " + n.label + " (not connected)").join("") });
  SW.register("state", { render: renderState, fallback: (d) => "States:\n" + d.transitions.map((e) => "- " + nameOf(d.states, e.from) + " -> " + nameOf(d.states, e.to) + (e.label ? " (" + e.label + ")" : "")).join("\n") });
  function renderSequence(d, c) {
    const root = h("div", "rc-seq"), sc = scroller(), tip = makeTip(sc), f = FONT(), fb = FONTB(), f11 = F11();
    const n = d.participants.length, idx = new Map(d.participants.map((p, i) => [p.id, i]));
    const colW = Math.max(124, Math.min(190, Math.floor(660 / n))), W = colW * n + 16, X = (i) => 8 + colW * (i + 0.5);
    const head = 44;
    let y = head + 14;
    const items = [];
    d.steps.forEach((st, si) => {
      if ("note" in st) {
        const w = Math.min(colW * 1.7, Math.max(110, tw(st.note, f) + 20)), lines2 = wrap(st.note, w - 18, f, 4), hh = lines2.length * 16 + 14;
        items.push({ t: "note", st, y, hh, lines: lines2, w, x: Math.max(4, Math.min(W - w - 4, X(idx.get(st.over)) - w / 2)) });
        y += hh + 14;
        return;
      }
      const a = idx.get(st.from), b = idx.get(st.to);
      if (a === b) {
        const lines2 = wrap(st.text, colW - 60, f, 3);
        items.push({ t: "self", st, a, y, lines: lines2 });
        y += Math.max(34, lines2.length * 16 + 16) + 10;
        return;
      }
      const span = Math.abs(X(b) - X(a)) - 16, lines = wrap(st.text, Math.max(90, span), f, 3);
      items.push({ t: "msg", st, a, b, y: y + lines.length * 16 + 6, lines });
      y += lines.length * 16 + 30;
    });
    const H = y + 10;
    const svg = sv("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "rc-gsvg", "aria-hidden": "true" }), mid = "rcs" + Math.random().toString(36).slice(2, 8);
    const defs = sv("defs"), m = sv("marker", { id: mid, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "8", markerHeight: "8", orient: "auto", markerUnits: "userSpaceOnUse" });
    m.append(sv("path", { d: "M1,1.5L8.5,5L1,8.5Z", class: "rc-arrow" }));
    defs.append(m);
    svg.append(defs);
    d.participants.forEach((p, i) => svg.append(sv("line", { x1: X(i), x2: X(i), y1: head, y2: H - 6, class: "rc-life" })));
    const bars = [];
    items.forEach((it, k) => {
      if (it.t === "msg" && it.st.activate) {
        let end = H - 14;
        for (let j = k + 1; j < items.length; j++) {
          const o = items[j];
          if (o.t === "msg" && o.st.reply && o.a === it.b) {
            end = o.y;
            break;
          }
        }
        bars.push({ i: it.b, y0: it.y, y1: end });
      }
    });
    const depth = /* @__PURE__ */ new Map();
    bars.forEach((b) => {
      const dpt = bars.filter((o) => o !== b && o.i === b.i && o.y0 < b.y0 && o.y1 > b.y0).length;
      svg.append(sv("rect", { x: X(b.i) - 4 + dpt * 5, y: b.y0, width: 8, height: Math.max(10, b.y1 - b.y0), rx: 2, class: "rc-act " + role(d.participants[b.i].role) }));
    });
    const items2 = h("div", "rc-seqhtml");
    items2.style.cssText = `position:absolute;left:0;top:0;width:${W}px;height:${H}px`;
    const hits = [];
    items.forEach((it) => {
      if (it.t === "note") {
        const g = sv("g", { class: "rc-note" });
        g.append(sv("rect", { x: it.x, y: it.y, width: it.w, height: it.hh, rx: 8 }));
        it.lines.forEach((l, k) => g.append(sv("text", { x: it.x + 9, y: it.y + 17 + k * 16 }, l)));
        svg.append(g);
        const hot2 = h("div", "rc-hot");
        hot2.style.cssText = `left:${it.x}px;top:${it.y}px;width:${it.w}px;height:${it.hh}px`;
        hot2.tabIndex = 0;
        hot2.setAttribute("role", "note");
        hot2.setAttribute("aria-label", "Note over " + nameOf(d.participants, it.st.over) + ": " + it.st.note);
        bindTip(tip, hot2, "Note", [it.st.note]);
        items2.append(hot2);
        return;
      }
      const dash = it.st.reply ? " rc-dashed" : "";
      if (it.t === "self") {
        const x = X(it.a) + (depthAt(bars, it.a, it.y) ? 5 : 0) + 4, yy = it.y, hh = Math.max(20, it.lines.length * 16);
        const p2 = sv("path", { d: `M${x},${yy}h30v${hh}h-30`, class: "rc-edge" + dash, fill: "none" });
        p2.setAttribute("marker-end", "url(#" + mid + ")");
        svg.append(p2);
        it.lines.forEach((l, k) => svg.append(sv("text", { x: x + 38, y: yy + 14 + k * 16, class: "rc-seqt" }, l)));
        const hot2 = h("div", "rc-hot");
        hot2.style.cssText = `left:${x - 4}px;top:${yy - 6}px;width:${colW - 20}px;height:${hh + 12}px`;
        hot2.tabIndex = 0;
        hot2.setAttribute("role", "img");
        hot2.setAttribute("aria-label", nameOf(d.participants, it.st.from) + " to itself: " + it.st.text);
        bindTip(tip, hot2, nameOf(d.participants, it.st.from) + " (itself)", [it.st.text]);
        items2.append(hot2);
        return;
      }
      const dirn = X(it.b) > X(it.a) ? 1 : -1, x1 = X(it.a) + dirn * (depthAt(bars, it.a, it.y) ? 5 : 0) + dirn * 0, x2 = X(it.b) - dirn * (4 + (barAt(bars, it.b, it.y) ? 4 : 0));
      const p = sv("path", { d: `M${x1},${it.y}H${x2}`, class: "rc-edge" + dash });
      p.setAttribute("marker-end", "url(#" + mid + ")");
      svg.append(p);
      const cx = (x1 + x2) / 2;
      it.lines.forEach((l, k) => svg.append(sv("text", { x: cx, y: it.y - 8 - (it.lines.length - 1 - k) * 16, "text-anchor": "middle", class: "rc-seqt" }, l)));
      const hot = h("div", "rc-hot");
      hot.style.cssText = `left:${Math.min(x1, x2)}px;top:${it.y - it.lines.length * 16 - 8}px;width:${Math.abs(x2 - x1)}px;height:${it.lines.length * 16 + 16}px`;
      hot.tabIndex = 0;
      hot.setAttribute("role", "img");
      hot.setAttribute("aria-label", nameOf(d.participants, it.st.from) + (it.st.reply ? " replies to " : " to ") + nameOf(d.participants, it.st.to) + ": " + it.st.text);
      bindTip(tip, hot, nameOf(d.participants, it.st.from) + " \u2192 " + nameOf(d.participants, it.st.to), [it.st.text, it.st.reply ? "reply" : ""]);
      items2.append(hot);
    });
    d.participants.forEach((p, i) => {
      const bw = Math.min(colW - 14, Math.max(88, tw(p.label, fb) + 28)), box = h("div", "rc-fnode rc-phead " + role(p.role), p.label);
      box.style.cssText = `left:${X(i) - bw / 2}px;top:4px;width:${bw}px;height:36px`;
      box.tabIndex = 0;
      box.setAttribute("role", "group");
      box.setAttribute("aria-label", "Participant " + p.label);
      items2.append(box);
    });
    const canvas = h("div", "rc-canvas");
    canvas.style.width = W + "px";
    canvas.style.height = H + "px";
    canvas.append(svg, items2);
    autoFit(sc, canvas, W, H, 0.75);
    root.append(sc);
    return root;
  }
  const barAt = (bars, i, y) => bars.some((b) => b.i === i && b.y0 <= y && b.y1 >= y);
  const depthAt = (bars, i, y) => bars.some((b) => b.i === i && b.y0 < y && b.y1 >= y);
  SW.register("sequence", { render: renderSequence, fallback: (d) => d.steps.map((s, i) => "note" in s ? "- Note over " + nameOf(d.participants, s.over) + ": " + s.note : i + 1 + ". " + nameOf(d.participants, s.from) + (s.reply ? " --> " : " -> ") + nameOf(d.participants, s.to) + ": " + s.text).join("\n") });
  function renderTree(d, c) {
    const root = h("ul", "rc-tree");
    root.setAttribute("role", "tree");
    const build = (n, level, parent) => {
      const li = h("li", "rc-tli");
      li.setAttribute("role", "none");
      const hasKids = n.children && n.children.length;
      const b = h("div", "rc-tnode " + role(n.role));
      b.tabIndex = 0;
      b.setAttribute("role", "treeitem");
      b.setAttribute("aria-level", level + 1);
      const txt = h("span", "rc-ttxt");
      txt.append(h("span", "rc-tl", n.label));
      if (n.sub) txt.append(h("span", "rc-tsub", n.sub));
      if (hasKids) {
        const car = h("span", "rc-tcar", "\u25BE");
        car.setAttribute("aria-hidden", "true");
        b.append(car);
        b.setAttribute("aria-expanded", "true");
      }
      b.append(txt);
      if (hasKids) b.append(h("span", "rc-tcount", String(n.children.length)));
      li.append(b);
      if (hasKids) {
        const ul = h("ul", "rc-tkids");
        ul.setAttribute("role", "group");
        n.children.forEach((k) => build(k, level + 1, ul));
        li.append(ul);
        const tog = () => {
          const o = b.getAttribute("aria-expanded") !== "true";
          b.setAttribute("aria-expanded", o);
          ul.hidden = !o;
          li.classList.toggle("rc-collapsed", !o);
        };
        b.addEventListener("click", tog);
        b.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            tog();
          } else if (e.key === "ArrowRight" && b.getAttribute("aria-expanded") === "false") {
            tog();
          } else if (e.key === "ArrowLeft" && b.getAttribute("aria-expanded") === "true") {
            tog();
          }
        });
      }
      parent.append(li);
    };
    build(d.root, 0, root);
    return root;
  }
  SW.register("tree", { render: renderTree, fallback: (d) => {
    const o = [];
    const w = (n, l) => {
      o.push("  ".repeat(l) + "- " + n.label + (n.sub ? " (" + n.sub + ")" : ""));
      (n.children || []).forEach((k) => w(k, l + 1));
    };
    w(d.root, 0);
    return o.join("\n");
  } });
  function renderArch(d, c) {
    const LR = d.direction === "LR", root = h("div", "rc-arch" + (LR ? " lr" : "")), inner = h("div", "rc-arch-in"), tip = makeTip(root);
    const nodes = /* @__PURE__ */ new Map();
    d.groups.forEach((g) => {
      const sec = h("section", "rc-agrp " + role(g.role));
      sec.setAttribute("aria-label", "Layer " + g.label);
      sec.append(h("h4", "rc-agl", g.label));
      const row = h("div", "rc-arow");
      g.nodes.forEach((n) => {
        const b = h("div", "rc-anode");
        b.tabIndex = 0;
        b.setAttribute("role", "group");
        b.setAttribute("aria-label", n.label + (n.sub ? ", " + n.sub : "") + ", in " + g.label);
        if (n.glyph) {
          const gl = h("span", "rc-glyph", n.glyph);
          gl.setAttribute("aria-hidden", "true");
          b.append(gl);
        }
        const t = h("span", "rc-ttxt");
        t.append(h("span", "rc-tl", n.label));
        if (n.sub) t.append(h("span", "rc-tsub", n.sub));
        b.append(t);
        row.append(b);
        nodes.set(n.id, { el: b, n, g });
      });
      sec.append(row);
      inner.append(sec);
    });
    const svg = sv("svg", { class: "rc-asvg", "aria-hidden": "true" }), mid = "rca" + Math.random().toString(36).slice(2, 8);
    const defs = sv("defs"), m = sv("marker", { id: mid, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto", markerUnits: "userSpaceOnUse" });
    m.append(sv("path", { d: "M1,1.5L8.5,5L1,8.5Z", class: "rc-arrow" }));
    defs.append(m);
    svg.append(defs);
    const linksOf = (id) => d.links.filter((l) => l.from === id || l.to === id);
    nodes.forEach((o, id) => {
      const ls = linksOf(id).slice(0, 6).map((l) => (l.from === id ? "\u2192 " : "\u2190 ") + (l.label ? l.label + ": " : "") + nodes.get(l.from === id ? l.to : l.from).n.label);
      bindTip(tip, o.el, o.n.label, [o.n.sub, o.g.label, ...ls]);
    });
    root.append(inner, svg);
    const draw = () => {
      for (const k of [...svg.children]) if (k.tagName !== "defs") k.remove();
      const rb = root.getBoundingClientRect();
      svg.setAttribute("width", rb.width);
      svg.setAttribute("height", rb.height);
      svg.setAttribute("viewBox", `0 0 ${rb.width} ${rb.height}`);
      const R = (id) => {
        const r = nodes.get(id).el.getBoundingClientRect();
        return { x: r.left - rb.left, y: r.top - rb.top, w: r.width, h: r.height };
      };
      const out = /* @__PURE__ */ new Map(), inn = /* @__PURE__ */ new Map();
      d.links.forEach((l, i) => {
        (out.get(l.from) || out.set(l.from, []).get(l.from)).push(i);
        (inn.get(l.to) || inn.set(l.to, []).get(l.to)).push(i);
      });
      const slot = (map, id, i, size) => {
        const a = map.get(id), k = a.indexOf(i);
        return a.length < 2 ? 0 : ((k + 1) / (a.length + 1) - 0.5) * Math.min(size - 24, a.length * 22);
      };
      const labels = [];
      d.links.forEach((l, i) => {
        const a = R(l.from), b = R(l.to);
        let p, q, dd;
        if (!LR && Math.abs(a.y + a.h / 2 - (b.y + b.h / 2)) < 8) {
          const rightward = b.x > a.x;
          p = { x: rightward ? a.x + a.w : a.x, y: a.y + a.h / 2 };
          q = { x: rightward ? b.x : b.x + b.w, y: b.y + b.h / 2 };
          dd = `M${p.x},${p.y}L${q.x},${q.y}`;
        } else if (!LR) {
          const down = b.y > a.y;
          p = { x: a.x + a.w / 2 + slot(out, l.from, i, a.w), y: down ? a.y + a.h : a.y };
          q = { x: b.x + b.w / 2 + slot(inn, l.to, i, b.w), y: down ? b.y : b.y + b.h };
          const my = (p.y + q.y) / 2;
          dd = `M${p.x},${p.y}C${p.x},${my} ${q.x},${my} ${q.x},${q.y}`;
        } else {
          const right = b.x > a.x;
          p = { x: right ? a.x + a.w : a.x, y: a.y + a.h / 2 + slot(out, l.from, i, a.h) };
          q = { x: right ? b.x : b.x + b.w, y: b.y + b.h / 2 + slot(inn, l.to, i, b.h) };
          const mx = (p.x + q.x) / 2;
          dd = `M${p.x},${p.y}C${mx},${p.y} ${mx},${q.y} ${q.x},${q.y}`;
        }
        let lx = (p.x + q.x) / 2, ly = (p.y + q.y) / 2;
        if (!LR) {
          const others = [...nodes.keys()].filter((k) => k !== l.from && k !== l.to).map(R);
          let hitNode = false;
          for (let t = 0.1; t <= 0.9 && !hitNode; t += 0.1) {
            const y = p.y + (q.y - p.y) * t, x = p.x + (q.x - p.x) * (3 * t * t - 2 * t * t * t);
            hitNode = others.some((o) => x > o.x - 3 && x < o.x + o.w + 3 && y > o.y - 3 && y < o.y + o.h + 3);
          }
          if (hitNode) {
            const gx = (p.x + q.x) / 2 < rb.width / 2 ? 6 : rb.width - 6, dy = q.y > p.y ? 24 : -24;
            dd = `M${p.x},${p.y}C${p.x},${p.y + dy} ${gx},${p.y + dy} ${gx},${(p.y + q.y) / 2}C${gx},${q.y - dy} ${q.x},${q.y - dy} ${q.x},${q.y}`;
            lx = gx;
            ly = (p.y + q.y) / 2;
          }
        }
        const path = sv("path", { d: dd, class: "rc-edge" });
        path.setAttribute("marker-end", "url(#" + mid + ")");
        svg.append(path);
        if (l.label) labels.push({ x: Math.max(30, Math.min(rb.width - 30, lx)), y: ly, t: l.label });
      });
      const f11 = F11();
      labels.forEach((o) => {
        const w = tw(o.t, f11) + 14, g = sv("g", { class: "rc-elabel" });
        g.append(sv("rect", { x: o.x - w / 2, y: o.y - 10, width: w, height: 20, rx: 10 }), sv("text", { x: o.x, y: o.y + 4, "text-anchor": "middle" }, o.t));
        svg.append(g);
      });
    };
    requestAnimationFrame(() => {
      draw();
      onResize(root, () => requestAnimationFrame(draw));
    });
    return root;
  }
  SW.register("architecture", { render: renderArch, fallback: (d) => d.groups.map((g) => "**" + g.label + "**: " + g.nodes.map((n) => n.label + (n.sub ? " (" + n.sub + ")" : "")).join(", ")).join("\n") + (d.links.length ? "\nLinks:\n" + d.links.map((l) => {
    const nm = (id) => {
      for (const g of d.groups) {
        const n = g.nodes.find((x) => x.id === id);
        if (n) return n.label;
      }
      return id;
    };
    return "- " + nm(l.from) + " -> " + nm(l.to) + (l.label ? " (" + l.label + ")" : "");
  }).join("\n") : "") });
  function fitBox(W, H, build) {
    const outer = h("div", "rc-fit"), inner = h("div", "rc-fit-in");
    inner.style.width = W + "px";
    inner.style.height = H + "px";
    outer.append(inner);
    build(inner);
    outer.style.height = H + "px";
    onResize(outer, (w) => {
      const s = Math.min(1, w / W);
      inner.style.transform = s < 1 ? `scale(${s})` : "";
      outer.style.height = Math.round(H * s) + "px";
    });
    return outer;
  }
  function renderCycle(d, c) {
    const n = d.steps.length, W = 480, Hh = 420, cx = W / 2, cy = Hh / 2, R = 148, tip = null;
    return fitBox(W, Hh, (inner) => {
      const svg = sv("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, class: "rc-gsvg", "aria-hidden": "true" }), mid = "rcc" + Math.random().toString(36).slice(2, 8);
      const defs = sv("defs"), m = sv("marker", { id: mid, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "8", markerHeight: "8", orient: "auto", markerUnits: "userSpaceOnUse" });
      m.append(sv("path", { d: "M1,1.5L8.5,5L1,8.5Z", class: "rc-arrow" }));
      defs.append(m);
      svg.append(defs);
      const BW = 140, fb = FONTB(), f = FONT();
      const info = d.steps.map((s) => ({ lines: wrap(s.label, BW - 60, fb, 2), sub: s.sub ? wrap(s.sub, BW - 60, f, 2) : [] }));
      const BH = Math.max(46, ...info.map((o) => o.lines.length * 18 + o.sub.length * 16 + 18)), ang = (i) => -Math.PI / 2 + i * 2 * Math.PI / n, P = (a) => ({ x: cx + R * Math.cos(a) * 1.25, y: cy + R * Math.sin(a) });
      const rects = d.steps.map((s, i) => {
        const p = P(ang(i));
        return { x: p.x - BW / 2, y: p.y - BH / 2, w: BW, h: BH, cx: p.x, cy: p.y };
      });
      const inside = (pt, r, pad) => pt.x > r.x - pad && pt.x < r.x + r.w + pad && pt.y > r.y - pad && pt.y < r.y + r.h + pad;
      for (let i = 0; i < n; i++) {
        const a0 = ang(i), a1 = ang((i + 1) % n) + (i === n - 1 ? 2 * Math.PI : 0);
        let s = a0, e = a1;
        while (s < e && inside(P(s), rects[i], 7)) s += 0.01;
        while (e > s && inside(P(e), rects[(i + 1) % n], 10)) e -= 0.01;
        if (e - s < 0.05) continue;
        const A = P(s), B = P(e), big = e - s > Math.PI ? 1 : 0;
        const p = sv("path", { d: `M${A.x.toFixed(1)},${A.y.toFixed(1)}A${R * 1.25},${R} 0 ${big} 1 ${B.x.toFixed(1)},${B.y.toFixed(1)}`, class: "rc-edge" });
        p.setAttribute("marker-end", "url(#" + mid + ")");
        svg.append(p);
      }
      inner.append(svg);
      d.steps.forEach((s, i) => {
        const r = rects[i], b = h("div", "rc-cnode " + role(i === 0 ? "primary" : null));
        b.style.cssText = `left:${r.x}px;top:${r.y}px;width:${BW}px;height:${BH}px`;
        b.tabIndex = 0;
        b.setAttribute("role", "group");
        b.setAttribute("aria-label", "Step " + (i + 1) + ": " + s.label + (s.sub ? ", " + s.sub : ""));
        const bd = h("span", "rc-badge2", s.glyph || String(i + 1));
        bd.setAttribute("aria-hidden", "true");
        b.append(bd);
        const t = h("span", "rc-ttxt");
        info[i].lines.forEach((l) => t.append(h("span", "rc-tl", l)));
        info[i].sub.forEach((l) => t.append(h("span", "rc-tsub", l)));
        b.append(t);
        inner.append(b);
      });
      if (d.center) {
        const ct = h("div", "rc-ccenter", d.center);
        ct.style.cssText = `left:${cx - 70}px;top:${cy - 24}px;width:140px;height:48px`;
        inner.append(ct);
      }
    });
  }
  SW.register("cycle", { render: renderCycle, fallback: (d) => (d.center ? d.center + " (repeats):\n" : "Cycle (repeats):\n") + d.steps.map((s, i) => i + 1 + ". " + s.label + (s.sub ? " - " + s.sub : "")).join("\n") + "\n(then back to step 1)" });
  function renderMatrix(d, c) {
    const host = h("div", "rc-matrix");
    let lastW = 0;
    const draw = (w) => {
      const W = Math.max(300, Math.min(560, w));
      if (W === lastW) return;
      lastW = W;
      host.replaceChildren(matrixAt(d, c, W));
    };
    draw(host.getBoundingClientRect().width || 480);
    onResize(host, draw);
    return host;
  }
  function matrixAt(d, c, W) {
    const Hh = Math.round(W * 0.86) + 10, L = 58, T = 18, PW = W - L - 14, PH = Hh - T - 62, Q = d.quadrants;
    return fitBox(W, Hh, (inner) => {
      const svg = sv("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, class: "rc-gsvg", role: "img", "aria-label": (c.title || "Matrix") + ": " + d.items.length + " items" }), f = FONT(), f11 = F11(), tip = makeTip(inner);
      const qs = [[0, 0], [1, 0], [0, 1], [1, 1]];
      qs.forEach(([qx, qy], k) => svg.append(sv("rect", { x: L + qx * PW / 2 + (qx ? 1 : 0), y: T + qy * PH / 2 + (qy ? 1 : 0), width: PW / 2 - 1, height: PH / 2 - 1, rx: 10, class: "rc-quad" })));
      if (Q) qs.forEach(([qx, qy], k) => svg.append(sv("text", { x: L + qx * PW / 2 + (qx ? PW / 2 - 10 : 10), y: T + qy * PH / 2 + (qy ? PH / 2 - 10 : 20), "text-anchor": qx ? "end" : "start", class: "rc-qname" }, Q[k])));
      svg.append(sv("line", { x1: L, y1: T + PH + 8, x2: L + PW, y2: T + PH + 8, class: "rc-axisl" }), sv("line", { x1: L - 8, y1: T, x2: L - 8, y2: T + PH, class: "rc-axisl" }));
      svg.append(sv("text", { x: L + PW / 2, y: Hh - 14, "text-anchor": "middle", class: "rc-axl" }, d.x_label + " \u2192"));
      svg.append(sv("text", { x: 0, y: 0, "text-anchor": "middle", class: "rc-axl", transform: `translate(14,${T + PH / 2}) rotate(-90)` }, d.y_label + " \u2192"));
      if (d.x_low) svg.append(sv("text", { x: L, y: Hh - 14 - 18 + 2, class: "rc-axt" }, d.x_low));
      if (d.x_high) svg.append(sv("text", { x: L + PW, y: Hh - 14 - 18 + 2, "text-anchor": "end", class: "rc-axt" }, d.x_high));
      if (d.y_high) svg.append(sv("text", { x: L - 14, y: T + 10, "text-anchor": "end", class: "rc-axt" }, d.y_high));
      if (d.y_low) svg.append(sv("text", { x: L - 14, y: T + PH, "text-anchor": "end", class: "rc-axt" }, d.y_low));
      const placed = [];
      const overlap = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;
      const dots = d.items.map((it) => ({ it, x: L + it.x / 100 * PW, y: T + (1 - it.y / 100) * PH }));
      dots.forEach((o) => placed.push({ x: o.x - 8, y: o.y - 8, w: 16, h: 16 }));
      dots.forEach((o) => {
        const lw = Math.ceil(tw(o.it.label, f)) + 4, opts = [[10, 0], [-10 - lw, 0], [-lw / 2, -16], [-lw / 2, 18], [10, -14], [10, 16], [-10 - lw, -14], [-10 - lw, 16]];
        let best = null;
        for (const [dx, dy] of opts) {
          const r = { x: o.x + dx, y: o.y + dy - 11, w: lw, h: 16 };
          if (r.x < L - 4 || r.x + r.w > W - 2 || r.y < T - 2 || r.y + r.h > T + PH + 2) continue;
          if (!placed.some((p) => overlap(p, r))) {
            best = [dx, dy, r];
            break;
          }
        }
        if (!best) best = [10, 0, { x: o.x + 10, y: o.y - 11, w: lw, h: 16 }];
        placed.push(best[2]);
        const g = sv("g", { class: "rc-mpt " + role(o.it.role) });
        g.tabIndex = 0;
        g.setAttribute("role", "img");
        g.setAttribute("aria-label", `${o.it.label}: ${d.x_label} ${o.it.x}, ${d.y_label} ${o.it.y}`);
        g.append(sv("circle", { cx: o.x, cy: o.y, r: 13, class: "rc-ptbox" }), sv("circle", { cx: o.x, cy: o.y, r: 7, class: "rc-mdot" }), sv("text", { x: o.x + best[0], y: o.y + best[1] + 4, class: "rc-mlab" }, o.it.label));
        bindTip(tip, g, o.it.label, [d.x_label + ": " + o.it.x, d.y_label + ": " + o.it.y]);
        svg.append(g);
      });
      inner.prepend(svg);
    });
  }
  SW.register("matrix", { render: renderMatrix, fallback: (d) => "Matrix (" + d.x_label + " across, " + d.y_label + " up):\n" + d.items.map((i) => "- " + i.label + ": " + d.x_label + " " + i.x + ", " + d.y_label + " " + i.y).join("\n") });
  function renderVenn(d, c) {
    const n = d.sets.length, W = 480, Hh = n === 3 ? 370 : 310;
    return fitBox(W, Hh, (inner) => {
      const svg = sv("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, class: "rc-gsvg", role: "img", "aria-label": (c.title || "Venn diagram") + ": " + d.sets.map((s) => s.label).join(", ") }), f = FONT(), fb = FONTB();
      const R = n === 3 ? 108 : 118, C = n === 3 ? [[190, 128], [290, 128], [240, 214]] : [[190, 150], [290, 150]];
      const T = n === 3 ? [[140, 96, "end"], [340, 96, "start"], [240, 296, "middle"]] : [[128, 130, "middle"], [352, 130, "middle"]];
      d.sets.forEach((s, i) => svg.append(sv("circle", { cx: C[i][0], cy: C[i][1], r: R, class: "rc-vc", style: `fill:${col(i)};stroke:${col(i)}` })));
      const txt = (x, y, label, items, anchor, bold) => {
        const g = sv("g");
        g.append(sv("text", { x, y, "text-anchor": anchor, class: "rc-vl" }, label));
        (items || []).forEach((it, k) => g.append(sv("text", { x, y: y + 19 + k * 16, "text-anchor": anchor, class: "rc-vi" }, trunc(it, 120, f))));
        svg.append(g);
      };
      d.sets.forEach((s, i) => txt(T[i][0], T[i][1] - (n === 3 ? 0 : 30), trunc(s.label, 130, fb), s.items, T[i][2]));
      if (d.overlap) {
        const x = 240, y = n === 3 ? 150 : 128;
        txt(x, y - (d.overlap.items ? d.overlap.items.length * 8 : 0), trunc(d.overlap.label || "", 90, fb), d.overlap.items, "middle");
      }
      inner.append(svg);
    });
  }
  SW.register("venn", { render: renderVenn, fallback: (d) => d.sets.map((s) => "- " + s.label + (s.items && s.items.length ? ": " + s.items.join(", ") : "")).join("\n") + (d.overlap ? "\n- Overlap" + (d.overlap.label ? " (" + d.overlap.label + ")" : "") + (d.overlap.items && d.overlap.items.length ? ": " + d.overlap.items.join(", ") : "") : "") });
  function renderGantt(d, c) {
    const sp = ganttResolve(d.tasks), f = FONT(), f11 = F11(), n = d.tasks.length;
    const lo = Math.min(...sp.map((s) => s[0])), hi = Math.max(...sp.map((s) => s[1])), D = Math.max(1, Math.round((hi - lo) / MS));
    const sc = scroller(), tip = makeTip(sc);
    const lw = Math.min(190, Math.max(90, Math.max(...d.tasks.map((t) => tw(t.name, f))) + 22)), rowH = 36, top = 42, id2i = /* @__PURE__ */ new Map();
    d.tasks.forEach((t, i) => {
      if ("id" in t) id2i.set(t.id, i);
    });
    const draw = (avail) => {
      var _a;
      (_a = sc.querySelector(".rc-canvas")) == null ? void 0 : _a.remove();
      const tlw = Math.max(300, avail - lw - 24), px = tlw / D, W = lw + tlw + 24, H = top + n * rowH + 10, X = (ms) => lw + (ms - lo) / MS * px;
      const svg = sv("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "rc-gsvg", "aria-hidden": "true" }), mid = "rcg" + Math.random().toString(36).slice(2, 8);
      const defs = sv("defs"), m = sv("marker", { id: mid, viewBox: "0 0 10 10", refX: "8.5", refY: "5", markerWidth: "6", markerHeight: "6", orient: "auto", markerUnits: "userSpaceOnUse" });
      m.append(sv("path", { d: "M1,1.5L8.5,5L1,8.5Z", class: "rc-arrow" }));
      defs.append(m);
      svg.append(defs);
      const ticks = [];
      const unit = D <= 16 ? "day" : D <= 75 ? "week" : D <= 420 ? "month" : "year";
      const start = new Date(lo);
      if (unit === "day") {
        for (let t = lo; t <= hi; t += MS) ticks.push([t, fmtD(t)]);
      } else if (unit === "week") {
        let t = lo;
        const wd = new Date(t).getUTCDay();
        t += (8 - wd) % 7 * MS;
        for (; t <= hi; t += 7 * MS) ticks.push([t, fmtD(t)]);
      } else if (unit === "month") {
        let y = start.getUTCFullYear(), mo = start.getUTCMonth() + 1;
        for (; ; mo++) {
          const t = Date.UTC(y, mo, 1);
          if (t > hi) break;
          ticks.push([t, new Date(t).toLocaleString("en-US", { month: "short", timeZone: "UTC" })]);
        }
      } else {
        for (let y = start.getUTCFullYear() + 1; Date.UTC(y, 0, 1) <= hi; y++) ticks.push([Date.UTC(y, 0, 1), String(y)]);
      }
      let lastX = -99;
      ticks.forEach(([t, l]) => {
        const x = X(t);
        svg.append(sv("line", { x1: x, x2: x, y1: top - 6, y2: H - 6, class: "rc-grid" }));
        if (x - lastX > tw(l, f11) + 10) {
          svg.append(sv("text", { x, y: top - 10, "text-anchor": "middle", class: "rc-axt" }, l));
          lastX = x;
        }
      });
      svg.append(sv("line", { x1: lw, x2: lw, y1: top - 6, y2: H - 6, class: "rc-base" }));
      const today = d.today ? day(d.today) : Date.now();
      const tdy = Math.floor(today / MS) * MS;
      d.tasks.forEach((t, i) => {
        const y = top + i * rowH, [s, e] = sp[i], x1 = X(s), x2 = Math.max(X(e), x1 + 6);
        if (i % 2 === 0) svg.append(sv("rect", { x: 0, y, width: W, height: rowH, class: "rc-zebra" }));
        svg.append(sv("text", { x: 12, y: y + rowH / 2 + 4, class: "rc-gname" }, trunc(t.name, lw - 20, f)));
        const g = sv("g", { class: "rc-gbar " + role(t.role || "primary") });
        g.tabIndex = 0;
        g.setAttribute("role", "img");
        const dur = Math.round((e - s) / MS), after = t.after ? d.tasks[id2i.get(t.after)].name : null;
        g.setAttribute("aria-label", `${t.name}: ${fmtFull(s)} to ${fmtFull(e)}, ${dur} days`);
        g.append(sv("rect", { x: x1, y: y + 8, width: x2 - x1, height: rowH - 16, rx: 6, class: "rc-gfillbar" }));
        const lab = dur + "d";
        if (x2 - x1 > tw(lab, f11) + 14) g.append(sv("text", { x: x1 + (x2 - x1) / 2, y: y + rowH / 2 + 4, "text-anchor": "middle", class: "rc-gdur" }, lab));
        tip && bindTip(tip, g, t.name, [fmtFull(s) + " to " + fmtFull(e) + " (" + dur + " days)", after ? "after " + after : ""]);
        svg.append(g);
      });
      d.tasks.forEach((t, j) => {
        if (!("after" in t) || "start" in t) return;
        const i = id2i.get(t.after), y1 = top + i * rowH + rowH / 2, y2 = top + j * rowH + rowH / 2, xa = X(sp[i][1]), xb = X(sp[j][0]);
        const p = sv("path", { d: xb > xa + 14 ? `M${xa},${y1}H${xa + 8}V${y2}H${xb - 1}` : `M${xa - 1},${y1 + 10}V${y2 - 9}`, class: "rc-edge rc-dep" });
        p.setAttribute("marker-end", "url(#" + mid + ")");
        svg.append(p);
      });
      if (tdy >= lo && tdy <= hi) {
        const x = X(tdy);
        svg.append(sv("line", { x1: x, x2: x, y1: top - 4, y2: H - 6, class: "rc-today" }));
        const w = tw("Today", f11) + 12;
        const g = sv("g", { class: "rc-todaychip" });
        g.append(sv("rect", { x: x - w / 2, y: 2, width: w, height: 17, rx: 8.5 }), sv("text", { x, y: 14, "text-anchor": "middle" }, "Today"));
        svg.append(g);
      }
      const canvas = h("div", "rc-canvas");
      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      canvas.append(svg);
      sc.prepend(canvas);
    };
    const root = h("div", "rc-gantt");
    root.append(sc);
    draw(720);
    onResize(sc, (w) => draw(w));
    return root;
  }
  SW.register("gantt", { render: renderGantt, fallback: (d) => {
    const sp = ganttResolve(d.tasks);
    return d.tasks.map((t, i) => "- " + t.name + ": " + fmtFull(sp[i][0]) + " to " + fmtFull(sp[i][1]) + (t.after ? " (after " + t.after + ")" : "")).join("\n");
  } });
})();
