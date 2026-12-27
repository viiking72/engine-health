// Small SVG charts drawn at their container's pixel width. No dependencies.
// Each function fills `el` and returns handles for the parts that move (cursor, window).

export const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export function ticks(min, max, n = 5) {
  const span = max - min;
  if (!(span > 0)) return [min];
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const r = raw / mag;
  const step = (r >= 7.5 ? 10 : r >= 3.5 ? 5 : r >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(min / step - 1e-9) * step; v <= max + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

export const width = (el) => Math.max(260, Math.floor(el.clientWidth || 640));
const n1 = (v) => v.toFixed(1);

// o: { height, left, label, x: {domain, label}, y: {domain, ticks}, series: [{points: [[x, y]], cls}],
//      zones: [{y0, y1, cls}], vlines: [{x, label}], window: true, onPick(x) }
export function lineChart(el, o) {
  const m = { l: o.left || 44, r: 14, t: 12, b: o.x.label ? 40 : 24 };
  const W = width(el);
  const H = o.height || 240;
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const [x0, x1] = o.x.domain;
  const [y0, y1] = o.y.domain;
  const sx = (v) => m.l + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * iw;
  const sy = (v) => m.t + ih - ((v - y0) / (y1 - y0)) * ih;
  const xt = ticks(x0, x1, Math.max(2, Math.floor(iw / 70)));
  const yt = o.y.ticks || ticks(y0, y1, 4);

  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label || "")}">`;
  for (const z of o.zones || []) {
    s += `<rect class="zone ${z.cls}" x="${m.l}" y="${n1(sy(z.y1))}" width="${iw}" height="${n1(sy(z.y0) - sy(z.y1))}"/>`;
  }
  for (const v of yt) {
    s += `<line class="grid" x1="${m.l}" x2="${m.l + iw}" y1="${n1(sy(v))}" y2="${n1(sy(v))}"/>`;
    s += `<text class="tick" x="${m.l - 8}" y="${n1(sy(v) + 4)}" text-anchor="end">${v}</text>`;
  }
  for (const v of xt) s += `<text class="tick" x="${n1(sx(v))}" y="${m.t + ih + 16}" text-anchor="middle">${v}</text>`;
  s += `<line class="axis" x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}"/>`;
  if (o.x.label) s += `<text class="label" x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${esc(o.x.label)}</text>`;
  if (o.window) s += `<rect class="window" x="${m.l}" y="${m.t}" width="0" height="${ih}"/>`;
  for (const v of o.vlines || []) {
    const x = sx(v.x);
    const end = x > m.l + iw - 90;
    s += `<line class="vline" x1="${n1(x)}" x2="${n1(x)}" y1="${m.t}" y2="${m.t + ih}"/>`;
    s += `<text class="tick" x="${n1(x + (end ? -6 : 6))}" y="${m.t + 10}" text-anchor="${end ? "end" : "start"}">${esc(v.label)}</text>`;
  }
  for (const se of o.series) {
    const d = se.points.map((p, i) => `${i ? "L" : "M"}${n1(sx(p[0]))},${n1(sy(p[1]))}`).join("");
    s += `<path class="line ${se.cls}" d="${d}"/>`;
  }
  s += `<line class="cursor" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" visibility="hidden"/>`;
  s += `<rect class="hit" x="${m.l}" y="${m.t}" width="${iw}" height="${ih}"/></svg>`;
  el.innerHTML = s;

  const svg = el.firstElementChild;
  const cursor = svg.querySelector(".cursor");
  const win = svg.querySelector(".window");
  if (o.onPick) {
    const hit = svg.querySelector(".hit");
    let down = false;
    const pick = (e) => {
      const x = x0 + ((e.clientX - svg.getBoundingClientRect().left - m.l) / iw) * (x1 - x0);
      o.onPick(Math.min(x1, Math.max(x0, x)));
    };
    hit.classList.add("pickable");
    hit.addEventListener("pointerdown", (e) => {
      down = true;
      hit.setPointerCapture(e.pointerId);
      pick(e);
    });
    hit.addEventListener("pointermove", (e) => down && pick(e));
    hit.addEventListener("pointerup", () => (down = false));
    hit.addEventListener("pointercancel", () => (down = false));
  }
  return {
    setCursor(x) {
      cursor.setAttribute("visibility", "visible");
      cursor.setAttribute("transform", `translate(${n1(sx(x))},0)`);
    },
    setWindow(a, b) {
      if (!win) return;
      win.setAttribute("x", n1(sx(a)));
      win.setAttribute("width", n1(Math.max(1, sx(b) - sx(a))));
    },
  };
}

// o: { height, label, items: [{label, value, title, cls}], ref: {value, label}, max, format(v), onPick(i) }
// max keeps the axis still while the values change (a chart redrawn on every cycle).
export function barChart(el, o) {
  const m = { l: 44, r: 10, t: 16, b: 24 };
  const W = width(el);
  const H = o.height || 200;
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const vals = o.items.map((d) => d.value);
  let lo = Math.min(0, ...vals);
  let hi = Math.max(0, ...vals, o.ref ? o.ref.value : 0, o.max || 0);
  if (hi === lo) hi = lo + 1;
  const pad = (hi - lo) * 0.1;
  if (hi > 0) hi += pad;
  if (lo < 0) lo -= pad;
  const sy = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;
  const band = iw / o.items.length;
  const bw = Math.min(36, band * 0.66);
  const fmt = o.format || ((v) => v);

  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label || "")}">`;
  for (const v of ticks(lo, hi, 4)) {
    s += `<line class="grid" x1="${m.l}" x2="${m.l + iw}" y1="${n1(sy(v))}" y2="${n1(sy(v))}"/>`;
    s += `<text class="tick" x="${m.l - 8}" y="${n1(sy(v) + 4)}" text-anchor="end">${fmt(v)}</text>`;
  }
  o.items.forEach((d, i) => {
    const x = m.l + i * band + (band - bw) / 2;
    const top = sy(Math.max(d.value, 0));
    const h = Math.max(1, Math.abs(sy(d.value) - sy(0)));
    s += `<g class="bar ${d.cls || ""}" data-i="${i}"><title>${esc(d.title || "")}</title>`;
    s += `<rect class="slot" x="${n1(m.l + i * band)}" y="${m.t}" width="${n1(band)}" height="${ih + m.b}"/>`;
    s += `<rect class="fill" x="${n1(x)}" y="${n1(top)}" width="${n1(bw)}" height="${n1(h)}" rx="2"/>`;
    s += `<text class="tick${band < 24 ? " small" : ""}" x="${n1(x + bw / 2)}" y="${m.t + ih + 16}" text-anchor="middle">${esc(d.label)}</text></g>`;
  });
  s += `<line class="axis" x1="${m.l}" x2="${m.l + iw}" y1="${n1(sy(0))}" y2="${n1(sy(0))}"/>`;
  if (o.ref) {
    s += `<line class="ref" x1="${m.l}" x2="${m.l + iw}" y1="${n1(sy(o.ref.value))}" y2="${n1(sy(o.ref.value))}"/>`;
    s += `<text class="tick halo" x="${m.l + iw}" y="${n1(sy(o.ref.value) - 5)}" text-anchor="end">${esc(o.ref.label)}</text>`;
  }
  el.innerHTML = s + "</svg>";
  if (o.onPick) {
    el.firstElementChild.classList.add("pickable");
    el.firstElementChild.addEventListener("click", (e) => {
      const g = e.target.closest(".bar");
      if (g) o.onPick(+g.dataset.i);
    });
  }
}

function heat(v, center, max) {
  if (v == null) return ["var(--line)", 0];
  if (v >= center) {
    const p = Math.min(1, (v - center) / Math.max(1e-9, max - center));
    return [`color-mix(in srgb, var(--hot) ${Math.round(p * 100)}%, var(--cell))`, p];
  }
  const p = Math.min(1, (center - v) / center);
  return [`color-mix(in srgb, var(--cold) ${Math.round(p * 70)}%, var(--cell))`, p * 0.7];
}

// o: { label, left, rows: [label], values[row][col], center, max, cellH, colTicks: [{i, label}], xLabel,
//      title(r, c, v), annot(v), onPickCol(c), onPickRow(r) }
export function heatmap(el, o) {
  const nR = o.rows.length;
  const nC = o.values[0].length;
  const m = { l: o.left || 40, r: 8, t: 4, b: o.colTicks ? (o.xLabel ? 40 : 22) : 4 };
  const W = width(el);
  const iw = W - m.l - m.r;
  const cw = iw / nC;
  const ch = o.cellH || 18;
  const ih = ch * nR;
  const H = m.t + ih + m.b;
  const gap = cw > 5 ? 1 : 0;

  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label || "")}">`;
  for (let r = 0; r < nR; r++) {
    const y = m.t + r * ch;
    s += `<text class="tick rowlabel" data-r="${r}" x="${m.l - 6}" y="${n1(y + ch / 2 + 4)}" text-anchor="end">${esc(o.rows[r])}</text>`;
    for (let c = 0; c < nC; c++) {
      const v = o.values[r][c];
      const [fill, p] = heat(v, o.center, o.max);
      const x = m.l + c * cw;
      s += `<rect data-r="${r}" data-c="${c}" x="${n1(x)}" y="${y}" width="${n1(Math.max(0.5, cw - gap))}" height="${ch - 1}" style="fill:${fill}">`;
      s += o.title ? `<title>${esc(o.title(r, c, v))}</title></rect>` : "</rect>";
      if (o.annot && v != null) {
        s += `<text class="annot${p > 0.55 ? " inv" : ""}${cw < 24 ? " small" : ""}" x="${n1(x + cw / 2)}" y="${n1(y + ch / 2 + 4)}" text-anchor="middle">${esc(o.annot(v))}</text>`;
      }
    }
  }
  for (const t of o.colTicks || []) {
    s += `<text class="tick${cw < 24 && o.colTicks.length === nC ? " small" : ""}" x="${n1(m.l + (t.i + 0.5) * cw)}" y="${m.t + ih + 15}" text-anchor="middle">${esc(t.label)}</text>`;
  }
  if (o.xLabel) s += `<text class="label" x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${esc(o.xLabel)}</text>`;
  s += `<rect class="hcursor" x="0" y="${m.t - 1}" width="${n1(Math.max(2, cw))}" height="${ih + 1}" visibility="hidden"/>`;
  el.innerHTML = s + "</svg>";

  const svg = el.firstElementChild;
  const cursor = svg.querySelector(".hcursor");
  if (o.onPickCol) {
    let down = false;
    const pick = (e) => {
      const c = Math.floor((e.clientX - svg.getBoundingClientRect().left - m.l) / cw);
      if (c >= 0 && c < nC) o.onPickCol(c);
    };
    svg.classList.add("pickable");
    svg.addEventListener("pointerdown", (e) => {
      down = true;
      svg.setPointerCapture(e.pointerId);
      pick(e);
    });
    svg.addEventListener("pointermove", (e) => down && pick(e));
    svg.addEventListener("pointerup", () => (down = false));
    svg.addEventListener("pointercancel", () => (down = false));
  }
  if (o.onPickRow) {
    svg.classList.add("pickable");
    svg.addEventListener("click", (e) => {
      const r = e.target.dataset && e.target.dataset.r;
      if (r != null) o.onPickRow(+r);
    });
  }
  return {
    setCursor(c) {
      cursor.setAttribute("visibility", "visible");
      cursor.setAttribute("x", n1(m.l + c * cw - (cw < 2 ? 1 - cw / 2 : 0)));
    },
  };
}

// o: { label, domain: [lo, hi], xLabel, yLabel, points: [{x, y, cls, title}] }  with the y = x diagonal as a dashed line
export function scatter(el, o) {
  const m = { l: 44, r: 14, t: 28, b: 40 };
  const W = width(el);
  const H = Math.min(380, Math.max(260, W * 0.64));
  const iw = W - m.l - m.r;
  const ih = H - m.t - m.b;
  const [lo, hi] = o.domain;
  const sx = (v) => m.l + ((v - lo) / (hi - lo)) * iw;
  const sy = (v) => m.t + ih - ((v - lo) / (hi - lo)) * ih;
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(o.label || "")}">`;
  for (const v of ticks(lo, hi, 5)) {
    s += `<line class="grid" x1="${m.l}" x2="${m.l + iw}" y1="${n1(sy(v))}" y2="${n1(sy(v))}"/>`;
    s += `<text class="tick" x="${m.l - 8}" y="${n1(sy(v) + 4)}" text-anchor="end">${v}</text>`;
    s += `<text class="tick" x="${n1(sx(v))}" y="${m.t + ih + 16}" text-anchor="middle">${v}</text>`;
  }
  s += `<line class="axis" x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}"/>`;
  s += `<line class="ref" x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}"/>`;
  s += `<text class="label" x="${m.l + iw / 2}" y="${H - 6}" text-anchor="middle">${esc(o.xLabel)}</text>`;
  s += `<text class="label" x="0" y="12">${esc(o.yLabel)}</text>`;
  for (const p of o.points) {
    s += `<circle class="dot ${p.cls || ""}" cx="${n1(sx(p.x))}" cy="${n1(sy(p.y))}" r="4"><title>${esc(p.title || "")}</title></circle>`;
  }
  el.innerHTML = s + "</svg>";
}
