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
  const SW = window.StudioWidgets, { h, sv, tw, onResize, makeTip, bindTip } = SW.u;
  const col = (i) => "var(--rc-s" + (i % 8 + 1) + ")";
  const F12 = "12px " + (getComputedStyle(document.body).fontFamily || "sans-serif");
  const fmt = (v) => typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 3 }) : String(v);
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  function nice(lo, hi, n) {
    if (lo === hi) {
      hi = lo + 1;
    }
    const step0 = (hi - lo) / (n || 5), mag = Math.pow(10, Math.floor(Math.log10(step0))), r = step0 / mag;
    const step = (r <= 1 ? 1 : r <= 2 ? 2 : r <= 2.5 ? 2.5 : r <= 5 ? 5 : 10) * mag;
    const a = Math.floor(lo / step + 1e-9) * step, b = Math.ceil(hi / step - 1e-9) * step, ticks = [];
    for (let v = a; v <= b + step / 2; v += step) ticks.push(+v.toFixed(10));
    return { lo: a, hi: b, ticks };
  }
  function barPath(x, y, w, hh, r, dir) {
    r = Math.max(0, Math.min(r, w / 2, hh / 2));
    if (r < 0.5 || dir === "none") return `M${x},${y}h${w}v${hh}h${-w}Z`;
    if (dir === "up") return `M${x},${y + hh}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + hh}Z`;
    if (dir === "down") return `M${x},${y}V${y + hh - r}Q${x},${y + hh} ${x + r},${y + hh}H${x + w - r}Q${x + w},${y + hh} ${x + w},${y + hh - r}V${y}Z`;
    if (dir === "right") return `M${x},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + hh - r}Q${x + w},${y + hh} ${x + w - r},${y + hh}H${x}Z`;
    return `M${x + w},${y}H${x + r}Q${x},${y} ${x},${y + r}V${y + hh - r}Q${x},${y + hh} ${x + r},${y + hh}H${x + w}Z`;
  }
  const text = (x, y, t, cls, anchor, extra) => sv("text", __spreadValues({ x, y, class: cls, "text-anchor": anchor || "start" }, extra || {}), t);
  const withUnit = (v, c) => fmt(v) + (c.data.unit ? " " + c.data.unit : "");
  function svgRoot(W, H, c, kind) {
    const s = sv("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, class: "rc-svg", role: "img", "aria-label": (c.title ? c.title + ": " : "") + kind + " chart" });
    return s;
  }
  function axisTitles(svg, g, d, W, H) {
    if (d.x_label) svg.append(text(g.l + (W - g.l - g.r) / 2, H - 4, d.x_label, "rc-axl", "middle"));
    if (d.y_label) svg.append(text(0, 0, d.y_label, "rc-axl", "middle", { transform: `translate(12,${g.t + (H - g.t - g.b) / 2}) rotate(-90)` }));
  }
  function margins(d, ticks, fmtTick, hasX) {
    const lw = Math.max(...ticks.map((t) => tw(fmtTick(t), F12)));
    return { l: Math.ceil(lw) + 10 + (d.y_label ? 18 : 0), r: 14, t: 12, b: (hasX === false ? 10 : 24) + (d.x_label ? 18 : 0) };
  }
  function hit(layer, attrs, tip, title, lines, focusable, label) {
    const r = sv("rect", __spreadProps(__spreadValues({}, attrs), { class: "rc-hit" }));
    if (focusable) {
      r.setAttribute("tabindex", "0");
      r.setAttribute("role", "img");
      r.setAttribute("aria-label", title + ": " + lines.join(", "));
    }
    bindTip(tip, r, title, lines);
    layer.append(r);
    return r;
  }
  function grid(svg, g, W, H, y, ticks, fmtTick) {
    for (const t of ticks) {
      svg.append(sv("line", { x1: g.l, x2: W - g.r, y1: y(t), y2: y(t), class: "rc-grid" }));
      svg.append(text(g.l - 6, y(t) + 4, fmtTick(t), "rc-axt", "end"));
    }
  }
  function xLabels(svg, labels, g, band, H) {
    const maxW = Math.max(...labels.map((l) => tw(l, F12))), step = Math.max(1, Math.ceil((maxW + 10) / band));
    labels.forEach((l, i) => {
      if (i % step) return;
      let t = l;
      const lim = band * step - 6;
      while (t.length > 1 && tw(t, F12) > lim) t = t.slice(0, -1);
      svg.append(text(g.l + band * (i + 0.5), H - g.b + 16, t + (t.length < l.length ? "\u2026" : ""), "rc-axt", "middle"));
    });
  }
  function drawBars(st, W, d, c, tip, stacked) {
    const L = d.labels, S = d.series, n = L.length, H = 270;
    const sums = L.map((_, i) => sum(S.map((s) => stacked ? s.values[i] : 0)));
    const all = S.flatMap((s) => s.values);
    const mx = stacked ? Math.max(...sums) : Math.max(...all), mn = stacked ? 0 : Math.min(0, ...all);
    const nt = nice(Math.min(0, mn), Math.max(0, mx), 5), g = margins(d, nt.ticks, fmt);
    const iw = W - g.l - g.r, ih = H - g.t - g.b, band = iw / n, y = (v) => g.t + (nt.hi - v) / (nt.hi - nt.lo) * ih;
    const svg = svgRoot(W, H, c, stacked ? "stacked bar" : "bar");
    grid(svg, g, W, H, y, nt.ticks, fmt);
    svg.append(sv("line", { x1: g.l, x2: W - g.r, y1: y(0), y2: y(0), class: "rc-base" }));
    const bars = sv("g"), hits = sv("g");
    const gw = Math.min(band * 0.78, stacked ? 64 : S.length * 44), gap = 2, bw = stacked ? gw : (gw - gap * (S.length - 1)) / S.length;
    L.forEach((_, i) => {
      const cx = g.l + band * (i + 0.5);
      if (stacked) {
        let acc = 0;
        S.forEach((s, k) => {
          const v = s.values[i];
          if (!v) return;
          const y1 = y(acc + v), y0 = y(acc), top = k === S.map((q, j) => q.values[i] > 0 ? j : -1).filter((j) => j >= 0).pop();
          const e = sv("path", { d: barPath(cx - bw / 2, y1, bw, Math.max(1, y0 - y1), 4, top ? "up" : "none"), class: "rc-mark", style: "fill:" + col(k) });
          bars.append(e);
          acc += v;
        });
      } else S.forEach((s, k) => {
        const v = s.values[i], x0 = cx - gw / 2 + k * (bw + gap), yy = y(Math.max(v, 0)), hh = Math.max(1, Math.abs(y(v) - y(0)));
        bars.append(sv("path", { d: barPath(x0, yy, bw, hh, 4, v >= 0 ? "up" : "down"), class: "rc-mark", style: "fill:" + col(k) }));
      });
      const lines = S.map((s) => s.name + ": " + withUnit(s.values[i], c)).concat(stacked && S.length > 1 ? ["Total: " + withUnit(sums[i], c)] : []);
      hit(hits, { x: g.l + band * i, y: g.t, width: band, height: ih }, tip, L[i], lines, n * S.length <= 30);
    });
    svg.append(bars);
    xLabels(svg, L, g, band, H);
    axisTitles(svg, g, d, W, H);
    svg.append(hits);
    return svg;
  }
  function drawLine(st, W, d, c, tip, area) {
    const L = d.labels, S = d.series, n = L.length, H = 270, all = S.flatMap((s) => s.values);
    let mn = Math.min(...all), mx = Math.max(...all);
    if (area || mn >= 0 && mn < mx * 0.6) mn = Math.min(0, mn);
    if (area) mx = Math.max(0, mx);
    const nt = nice(mn, mx, 5), g = margins(d, nt.ticks, fmt), iw = W - g.l - g.r, ih = H - g.t - g.b, band = iw / n, y = (v) => g.t + (nt.hi - v) / (nt.hi - nt.lo) * ih, x = (i) => g.l + band * (i + 0.5);
    const svg = svgRoot(W, H, c, area ? "area" : "line");
    grid(svg, g, W, H, y, nt.ticks, fmt);
    if (nt.lo < 0) svg.append(sv("line", { x1: g.l, x2: W - g.r, y1: y(0), y2: y(0), class: "rc-base" }));
    const cross = sv("line", { y1: g.t, y2: g.t + ih, class: "rc-cross" });
    cross.style.display = "none";
    svg.append(cross);
    const dots = S.map(() => []);
    S.forEach((s, k) => {
      const pts = s.values.map((v, i) => [x(i), y(v)]), dd = pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
      if (area) svg.append(sv("path", { d: dd + `L${pts[n - 1][0]},${y(Math.max(nt.lo, 0))}L${pts[0][0]},${y(Math.max(nt.lo, 0))}Z`, class: "rc-area", style: "fill:" + col(k) }));
      svg.append(sv("path", { d: dd, class: "rc-line", style: "stroke:" + col(k) }));
      if (n <= 30 || n === 1) pts.forEach((p) => {
        const m = sv("circle", { cx: p[0], cy: p[1], r: 3.5, class: "rc-dot", style: "fill:" + col(k) });
        svg.append(m);
        dots[k].push(m);
      });
    });
    xLabels(svg, L, g, band, H);
    axisTitles(svg, g, d, W, H);
    const hits = sv("g");
    L.forEach((_, i) => {
      const r = hit(hits, { x: g.l + band * i, y: g.t, width: band, height: ih }, tip, L[i], S.map((s) => s.name + ": " + withUnit(s.values[i], c)), n <= 30);
      const on = () => {
        cross.setAttribute("x1", x(i));
        cross.setAttribute("x2", x(i));
        cross.style.display = "";
        dots.forEach((a) => a[i] && a[i].classList.add("on"));
      };
      const off = () => {
        cross.style.display = "none";
        dots.forEach((a) => a[i] && a[i].classList.remove("on"));
      };
      r.addEventListener("pointerenter", on);
      r.addEventListener("pointerleave", off);
      r.addEventListener("focus", on);
      r.addEventListener("blur", off);
    });
    svg.append(hits);
    return svg;
  }
  function drawHBar(st, W, d, c, tip) {
    const L = d.labels, S = d.series, n = L.length, all = S.flatMap((s) => s.values), nt = nice(Math.min(0, ...all), Math.max(0, ...all), 5);
    const lw = Math.min(Math.max(...L.map((l) => tw(l, F12))) + 12, W * 0.38), g = { l: lw + 8, r: 20, t: 8, b: 24 + (d.x_label ? 18 : 0) };
    const rowH = S.length * 16 + 12, H = g.t + g.b + n * rowH, iw = W - g.l - g.r, x = (v) => g.l + (v - nt.lo) / (nt.hi - nt.lo) * iw;
    const svg = svgRoot(W, H, c, "horizontal bar");
    for (const t of nt.ticks) {
      svg.append(sv("line", { x1: x(t), x2: x(t), y1: g.t, y2: H - g.b, class: "rc-grid" }));
      svg.append(text(x(t), H - g.b + 16, fmt(t), "rc-axt", "middle"));
    }
    svg.append(sv("line", { x1: x(0), x2: x(0), y1: g.t, y2: H - g.b, class: "rc-base" }));
    const hits = sv("g");
    L.forEach((l, i) => {
      const y0 = g.t + i * rowH + 6;
      let t = l;
      while (t.length > 1 && tw(t, F12) > lw - 10) t = t.slice(0, -1);
      svg.append(text(g.l - 8, y0 + S.length * 16 / 2 + 4 - 1, t + (t.length < l.length ? "\u2026" : ""), "rc-axt", "end"));
      S.forEach((s, k) => {
        const v = s.values[i], xa = x(Math.min(0, v)), wv = Math.max(1, Math.abs(x(v) - x(0)));
        svg.append(sv("path", { d: barPath(xa, y0 + k * 16, wv, 14, 4, v >= 0 ? "right" : "left"), class: "rc-mark", style: "fill:" + col(k) }));
      });
      hit(hits, { x: g.l, y: g.t + i * rowH, width: iw, height: rowH }, tip, l, S.map((s) => s.name + ": " + withUnit(s.values[i], c)), n <= 30);
    });
    if (d.x_label) svg.append(text(g.l + iw / 2, H - 4, d.x_label, "rc-axl", "middle"));
    svg.append(hits);
    return svg;
  }
  function drawScatter(st, W, d, c, tip) {
    const S = d.series, H = 290, xs = S.flatMap((s) => s.points.map((p) => p[0])), ys = S.flatMap((s) => s.points.map((p) => p[1]));
    const nx = nice(Math.min(...xs), Math.max(...xs), 6), ny = nice(Math.min(...ys), Math.max(...ys), 5), g = margins(d, ny.ticks, fmt);
    const iw = W - g.l - g.r, ih = H - g.t - g.b, X = (v) => g.l + (v - nx.lo) / (nx.hi - nx.lo) * iw, Y = (v) => g.t + (ny.hi - v) / (ny.hi - ny.lo) * ih;
    const svg = svgRoot(W, H, c, "scatter");
    grid(svg, g, W, H, Y, ny.ticks, fmt);
    for (const t of nx.ticks) {
      svg.append(sv("line", { x1: X(t), x2: X(t), y1: g.t, y2: g.t + ih, class: "rc-grid rc-grid-v" }));
      svg.append(text(X(t), H - g.b + 16, fmt(t), "rc-axt", "middle"));
    }
    axisTitles(svg, g, d, W, H);
    const many = S.reduce((a, s) => a + s.points.length, 0) > 30;
    S.forEach((s, k) => s.points.forEach((p) => {
      const grp = sv("g", { class: "rc-pt" });
      grp.append(sv("circle", { cx: X(p[0]), cy: Y(p[1]), r: 11, class: "rc-ptbox" }), sv("circle", { cx: X(p[0]), cy: Y(p[1]), r: many ? 3.5 : 5, class: "rc-dot", style: "fill:" + col(k) }));
      if (!many) {
        grp.setAttribute("tabindex", "0");
        grp.setAttribute("role", "img");
        grp.setAttribute("aria-label", `${s.name}: ${fmt(p[0])}, ${fmt(p[1])}`);
      }
      bindTip(tip, grp, s.name, [(d.x_label || "x") + ": " + fmt(p[0]), (d.y_label || "y") + ": " + fmt(p[1])]);
      svg.append(grp);
    }));
    return svg;
  }
  function bins(d) {
    const v = d.series[0].values, n = v.length, k = d.bins || Math.max(4, Math.min(12, Math.ceil(Math.log2(n) + 1)));
    let lo = Math.min(...v), hi = Math.max(...v);
    if (lo === hi) hi = lo + 1;
    const w = (hi - lo) / k, cnt = new Array(k).fill(0);
    for (const x of v) cnt[Math.min(k - 1, Math.floor((x - lo) / w))]++;
    return { lo, hi, w, k, cnt };
  }
  function drawHist(st, W, d, c, tip) {
    const b = bins(d), H = 270, nt = nice(0, Math.max(...b.cnt), 5), g = margins(d, nt.ticks, fmt), iw = W - g.l - g.r, ih = H - g.t - g.b, bw = iw / b.k, y = (v) => g.t + (nt.hi - v) / (nt.hi - nt.lo) * ih;
    const svg = svgRoot(W, H, c, "histogram");
    grid(svg, g, W, H, y, nt.ticks, fmt);
    svg.append(sv("line", { x1: g.l, x2: W - g.r, y1: y(0), y2: y(0), class: "rc-base" }));
    const hits = sv("g"), step = Math.max(1, Math.ceil((tw(fmt(b.hi), F12) + 10) / bw));
    b.cnt.forEach((n, i) => {
      const a = b.lo + i * b.w, e = a + b.w;
      if (n) svg.append(sv("path", { d: barPath(g.l + bw * i + 1, y(n), bw - 2, Math.max(1, y(0) - y(n)), 4, "up"), class: "rc-mark", style: "fill:" + col(0) }));
      hit(hits, { x: g.l + bw * i, y: g.t, width: bw, height: ih }, tip, fmt(a) + " to " + fmt(e), [n + (n === 1 ? " value" : " values")], b.k <= 30);
    });
    for (let i = 0; i <= b.k; i += step) svg.append(text(g.l + bw * i, H - g.b + 16, fmt(+(b.lo + i * b.w).toPrecision(4)), "rc-axt", "middle"));
    axisTitles(svg, g, d, W, H);
    svg.append(hits);
    return svg;
  }
  function arc(cx, cy, r0, r1, a0, a1) {
    const p = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)], big = a1 - a0 > Math.PI ? 1 : 0, A = p(r1, a0), B = p(r1, a1), C = p(r0, a1), D = p(r0, a0), f = (n) => n.toFixed(2);
    if (r0 <= 0) return `M${f(cx)},${f(cy)}L${f(A[0])},${f(A[1])}A${r1},${r1} 0 ${big} 1 ${f(B[0])},${f(B[1])}Z`;
    return `M${f(A[0])},${f(A[1])}A${r1},${r1} 0 ${big} 1 ${f(B[0])},${f(B[1])}L${f(C[0])},${f(C[1])}A${r0},${r0} 0 ${big} 0 ${f(D[0])},${f(D[1])}Z`;
  }
  function drawPie(st, W, d, c, tip, donut) {
    const L = d.labels, v = d.series[0].values, tot = sum(v), H = 230, R = Math.min(W / 2 - 16, 100), cx = W / 2, cy = H / 2;
    const svg = svgRoot(W, H, c, donut ? "donut" : "pie");
    let a = -Math.PI / 2;
    const live = v.filter((x) => x > 0).length;
    v.forEach((x, i) => {
      if (x <= 0) return;
      const a1 = a + x / tot * Math.PI * 2;
      const e = live === 1 ? sv("path", { d: arc(cx, cy, donut ? R * 0.58 : 0, R, -Math.PI / 2, Math.PI * 1.5 - 1e-4) }) : sv("path", { d: arc(cx, cy, donut ? R * 0.58 : 0, R, a, a1) });
      e.setAttribute("class", "rc-slice");
      e.style.fill = col(i);
      e.setAttribute("tabindex", "0");
      e.setAttribute("role", "img");
      const pct = (100 * x / tot).toFixed(x / tot < 0.1 ? 1 : 0) + "%";
      e.setAttribute("aria-label", `${L[i]}: ${withUnit(x, c)} (${pct})`);
      bindTip(tip, e, L[i], [withUnit(x, c), pct]);
      svg.append(e);
      a = a1;
    });
    if (donut) {
      svg.append(text(cx, cy + 2, fmt(tot), "rc-donut-n", "middle"));
      svg.append(text(cx, cy + 20, "total", "rc-axt", "middle"));
    }
    return svg;
  }
  function drawRadar(st, W, d, c, tip) {
    const L = d.labels, S = d.series, n = L.length, H = 330, all = S.flatMap((s) => s.values), top = d.max || nice(0, Math.max(...all), 4).hi, R = Math.min(W / 2 - 80, 130), cx = W / 2, cy = H / 2 + 4;
    const svg = svgRoot(W, H, c, "radar"), ang = (i) => -Math.PI / 2 + i * 2 * Math.PI / n, P = (i, v) => [cx + R * (v / top) * Math.cos(ang(i)), cy + R * (v / top) * Math.sin(ang(i))];
    for (let r = 1; r <= 4; r++) {
      svg.append(sv("polygon", { points: L.map((_, i) => P(i, top * r / 4).map((q) => q.toFixed(1)).join(",")).join(" "), class: "rc-ring" }));
    }
    L.forEach((l, i) => {
      const e = P(i, top);
      svg.append(sv("line", { x1: cx, y1: cy, x2: e[0], y2: e[1], class: "rc-grid" }));
      const q = P(i, top * 1.13), an = Math.abs(Math.cos(ang(i))) < 0.2 ? "middle" : Math.cos(ang(i)) > 0 ? "start" : "end";
      let t = l;
      const lim = an === "middle" ? 120 : Math.max(40, (an === "start" ? W - q[0] : q[0]) - 4);
      while (t.length > 1 && tw(t, F12) > lim) t = t.slice(0, -1);
      svg.append(text(q[0], q[1] + 4, t + (t.length < l.length ? "\u2026" : ""), "rc-axt", an));
    });
    S.forEach((s, k) => {
      svg.append(sv("polygon", { points: s.values.map((v, i) => P(i, Math.min(v, top)).map((q) => q.toFixed(1)).join(",")).join(" "), class: "rc-radar", style: "fill:" + col(k) + ";stroke:" + col(k) }));
      s.values.forEach((v, i) => {
        const p = P(i, Math.min(v, top)), m = sv("circle", { cx: p[0], cy: p[1], r: 4, class: "rc-dot", style: "fill:" + col(k) });
        if (n * S.length <= 30) {
          m.setAttribute("tabindex", "0");
          m.setAttribute("role", "img");
          m.setAttribute("aria-label", `${s.name}, ${L[i]}: ${fmt(v)}`);
        }
        bindTip(tip, m, L[i], [s.name + ": " + withUnit(v, c)]);
        svg.append(m);
      });
    });
    return svg;
  }
  function drawGauge(st, W, d, c, tip) {
    const v = d.series[0].values[0], top = d.max || 100, H = 170, R = Math.min(W / 2 - 24, 120), cx = W / 2, cy = H - 34, f = Math.max(0, Math.min(1, v / top));
    const svg = svgRoot(W, H, c, "gauge");
    svg.setAttribute("role", "meter");
    svg.setAttribute("aria-valuenow", v);
    svg.setAttribute("aria-valuemin", "0");
    svg.setAttribute("aria-valuemax", top);
    svg.setAttribute("aria-label", (d.series[0].name || "Value") + ": " + withUnit(v, c) + " of " + fmt(top));
    const pt = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)], arcP = (a0, a1) => {
      const A = pt(R, a0), B = pt(R, a1);
      return `M${A[0].toFixed(2)},${A[1].toFixed(2)}A${R},${R} 0 ${a1 - a0 > Math.PI ? 1 : 0} 1 ${B[0].toFixed(2)},${B[1].toFixed(2)}`;
    };
    svg.append(sv("path", { d: arcP(Math.PI, 2 * Math.PI - 1e-4), class: "rc-gtrack" }));
    if (f > 0) svg.append(sv("path", { d: arcP(Math.PI, Math.PI + f * Math.PI - (f >= 1 ? 1e-4 : 0)), class: "rc-gfill", style: "stroke:" + col(0) }));
    svg.append(text(cx, cy - 4, fmt(v) + (d.unit ? " " + d.unit : ""), "rc-gnum", "middle"));
    svg.append(text(cx - R, cy + 22, "0", "rc-axt", "middle"), text(cx + R, cy + 22, fmt(top), "rc-axt", "middle"));
    if (d.series[0].name) svg.append(text(cx, cy + 22, d.series[0].name, "rc-axt", "middle"));
    return svg;
  }
  function drawHeat(st, W, d, c, tip) {
    const L = d.labels, S = d.series, n = L.length, all = S.flatMap((s) => s.values), mn = Math.min(...all), mx = Math.max(...all), sp = mx - mn || 1;
    const lw = Math.min(Math.max(...S.map((s) => tw(s.name, F12))) + 12, W * 0.3), top = 28 + 0, ch = 34, H = top + S.length * ch + (d.x_label ? 22 : 6), cw = (W - lw - 10) / n;
    const svg = svgRoot(W, H, c, "heat map"), hits = sv("g");
    L.forEach((l, i) => {
      let t = l;
      while (t.length > 1 && tw(t, F12) > cw - 4) t = t.slice(0, -1);
      svg.append(text(lw + cw * (i + 0.5), top - 9, t + (t.length < l.length ? "\u2026" : ""), "rc-axt", "middle"));
    });
    S.forEach((s, r) => {
      let t = s.name;
      while (t.length > 1 && tw(t, F12) > lw - 12) t = t.slice(0, -1);
      svg.append(text(lw - 8, top + r * ch + ch / 2 + 4, t + (t.length < s.name.length ? "\u2026" : ""), "rc-axt", "end"));
      s.values.forEach((v, i) => {
        const k = (v - mn) / sp, x = lw + cw * i + 1, y = top + r * ch + 1;
        const cell = sv("rect", { x, y, width: Math.max(1, cw - 2), height: ch - 2, rx: 5, class: "rc-cell", style: "fill:" + col(0) + ";fill-opacity:" + (0.1 + 0.9 * k).toFixed(2) });
        cell.setAttribute("tabindex", "0");
        cell.setAttribute("role", "img");
        cell.setAttribute("aria-label", `${s.name}, ${L[i]}: ${fmt(v)}`);
        bindTip(tip, cell, s.name + ", " + L[i], [withUnit(v, c)]);
        svg.append(cell);
        if (cw >= 30) svg.append(text(x + (cw - 2) / 2, y + (ch - 2) / 2 + 4, fmt(v), "rc-celln" + (k > 0.55 ? " hi" : ""), "middle"));
      });
    });
    if (d.x_label) svg.append(text(lw + (W - lw) / 2, H - 4, d.x_label, "rc-axl", "middle"));
    return svg;
  }
  function rowsOf(d) {
    if (d.type === "scatter") return [["Series", "x", "y"], d.series.flatMap((s) => s.points.map((p) => [s.name, p[0], p[1]]))];
    if (d.type === "histogram") {
      const b = bins(d);
      return [["Range", "Count"], b.cnt.map((n, i) => [fmt(+(b.lo + i * b.w).toPrecision(4)) + " to " + fmt(+(b.lo + (i + 1) * b.w).toPrecision(4)), n])];
    }
    if (d.type === "gauge") return [["Name", "Value", "Max"], [[d.series[0].name, d.series[0].values[0], d.max || 100]]];
    if (d.type === "pie" || d.type === "donut") return [["Label", d.series[0].name], d.labels.map((l, i) => [l, d.series[0].values[i]])];
    if (d.type === "heatmap") return [["", ...d.labels], d.series.map((s) => [s.name, ...s.values])];
    return [["", ...d.series.map((s) => s.name)], d.labels.map((l, i) => [l, ...d.series.map((s) => s.values[i])])];
  }
  function tableView(d) {
    const [head, rows] = rowsOf(d), det = h("details", "rc-raw"), wrap = h("div", "rc-table-wrap rc-tv");
    det.append(h("summary", "", "Show table"));
    const t = h("table", "rc-table"), hr = h("tr"), tb = h("tbody");
    head.forEach((x) => {
      const e = h("th", "rc-col", x);
      e.scope = "col";
      hr.append(e);
    });
    const thd = h("thead");
    thd.append(hr);
    t.append(thd);
    rows.forEach((r) => {
      const tr = h("tr");
      r.forEach((x, i) => {
        const e = i === 0 ? h("th", "rc-rowh", x) : h("td", typeof x === "number" ? "rc-right" : "", typeof x === "number" ? fmt(x) : x);
        if (i === 0) e.scope = "row";
        tr.append(e);
      });
      tb.append(tr);
    });
    t.append(tb);
    wrap.append(t);
    wrap.tabIndex = 0;
    wrap.setAttribute("role", "region");
    wrap.setAttribute("aria-label", "Chart data table");
    det.append(wrap);
    return det;
  }
  function legend(d, c) {
    const pie = d.type === "pie" || d.type === "donut";
    if (d.type === "gauge" || d.type === "histogram") return null;
    if (d.type === "heatmap") {
      const l = h("div", "rc-legend rc-heatlegend"), all = d.series.flatMap((s) => s.values);
      l.append(h("span", "", fmt(Math.min(...all))), h("span", "rc-ramp"), h("span", "", fmt(Math.max(...all))));
      return l;
    }
    if (!pie && d.series.length < 2) return null;
    const ul = h("ul", "rc-legend"), tot = pie ? sum(d.series[0].values) : 0;
    (pie ? d.labels : d.series.map((s) => s.name)).forEach((nm, i) => {
      const li = h("li"), sw = h("span", "rc-sw");
      sw.style.background = col(i);
      sw.setAttribute("aria-hidden", "true");
      li.append(sw, h("span", "rc-lg-name", nm));
      if (pie) {
        const v = d.series[0].values[i];
        li.append(h("span", "rc-lg-val", Math.abs(tot - 100) < 1e-9 && !c.data.unit ? fmt(v) + "%" : withUnit(v, c) + " \xB7 " + (100 * v / tot).toFixed(v / tot < 0.1 ? 1 : 0) + "%"));
      }
      ul.append(li);
    });
    return ul;
  }
  const HEIGHT = { bar: 270, stacked: 270, line: 270, area: 270, hbar: 200, scatter: 290, histogram: 270, pie: 230, donut: 230, radar: 330, gauge: 170, heatmap: 210 };
  function render(d, c) {
    const root = h("div", "rc-chart"), stage = h("div", "rc-chart-stage");
    stage.style.minHeight = (HEIGHT[d.type] || 250) + "px";
    const tip = makeTip(stage);
    root.append(stage);
    const fn = {
      bar: (...a) => drawBars(...a, false),
      stacked: (...a) => drawBars(...a, true),
      line: (...a) => drawLine(...a, false),
      area: (...a) => drawLine(...a, true),
      hbar: drawHBar,
      scatter: drawScatter,
      histogram: drawHist,
      pie: (...a) => drawPie(...a, false),
      donut: (...a) => drawPie(...a, true),
      radar: drawRadar,
      gauge: drawGauge,
      heatmap: drawHeat
    }[d.type];
    const draw = (w) => {
      tip.hide();
      const old = stage.querySelector("svg");
      const s = fn(stage, Math.max(240, w), d, c, tip);
      if (old) old.replaceWith(s);
      else stage.prepend(s);
      stage.style.minHeight = "";
    };
    draw(stage.getBoundingClientRect().width || 560);
    onResize(stage, draw);
    const lg = legend(d, c);
    if (lg) root.append(lg);
    root.append(tableView(d));
    return root;
  }
  function fallback(d, c) {
    const [head, rows] = rowsOf(d);
    if (d.type === "pie" || d.type === "donut") {
      const t = sum(d.series[0].values);
      return d.labels.map((l, i) => "- " + l + ": " + fmt(d.series[0].values[i]) + (d.unit ? " " + d.unit : "") + " (" + Math.round(100 * d.series[0].values[i] / t) + "%)").join("\n");
    }
    if (d.type === "gauge") return "- " + (d.series[0].name || "Value") + ": " + fmt(d.series[0].values[0]) + (d.unit ? " " + d.unit : "") + " of " + fmt(d.max || 100);
    const row = (r) => "| " + r.map((x) => String(typeof x === "number" ? fmt(x) : x).replace(/\|/g, "\\|")).join(" | ") + " |";
    return d.type + " chart" + (d.x_label || d.y_label ? " (" + [d.x_label && "x: " + d.x_label, d.y_label && "y: " + d.y_label].filter(Boolean).join(", ") + ")" : "") + "\n" + row(head) + "\n" + row(head.map(() => "---")) + "\n" + rows.map(row).join("\n");
  }
  SW.register("chart", { render, fallback, noRaw: true });
})();
