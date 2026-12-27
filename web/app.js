// Three views over the API: #fleet/<split>, #engine/<split>/<id>/<cycle>, #model.
import { esc, ticks, width, lineChart, barChart, heatmap, scatter } from "/static/charts.js";

const view = document.getElementById("view");
const $ = (sel) => view.querySelector(sel);
const cls = (stage) => String(stage).toLowerCase();
const num = (v, d = 0) => (v == null ? "–" : Number(v).toFixed(d));
const pct = (v) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const pill = (stage) => `<span class="pill ${cls(stage)}">${esc(stage)}</span>`;
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;
const argmax = (xs) => xs.reduce((best, v, k) => (v > xs[best] ? k : best), 0);
const nearest = (xs, v) => xs.reduce((best, x, k) => (Math.abs(x - v) < Math.abs(xs[best] - v) ? k : best), 0);

function signed(v, d = 1) {
  if (v == null) return "–";
  const r = +Number(v).toFixed(d);
  return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(d);
}

const MODEL_LABEL = { cnn: "CNN", cnn_lstm: "CNN + LSTM", attention: "Attention + CNN + LSTM" };
const MODE_NOTE = {
  stuck: (w) => `Stuck: the sensor holds its first reading of the window for all ${w} cycles.`,
  noise: () => "Noise: random noise is added to every reading (standard deviation 0.3 on the 0 to 1 scale).",
  dead: () => "Dead: the sensor reads 0, the lowest value seen in training.",
};

let S = null; // /api/status, loaded once
let SENSOR = {}; // sensor id -> channel name
let token = 0; // bumped on every navigation, so late responses for an old view are dropped
let cleanup = null; // stops the current view's timers
let redraw = null; // redraws the current view's charts after a resize
let lastEngine = null; // "split/id/cycle" of the engine last opened

// ---- API

async function api(path, body) {
  let res;
  try {
    res = await fetch(
      "/api" + path,
      body && { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) },
    );
  } catch {
    throw new Error("Cannot reach the server. Start it with `uvicorn api.main:app` from the repo root.");
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = data && data.detail;
    const message = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail || res.statusText;
    throw Object.assign(new Error(message), { status: res.status });
  }
  return data;
}

const cache = new Map();
function cached(key, load = () => api(key)) {
  if (!cache.has(key)) {
    cache.set(
      key,
      load().catch((e) => {
        cache.delete(key);
        throw e;
      }),
    );
  }
  return cache.get(key);
}

// ---- shell

function showError(e) {
  const notReady = e.status === 503;
  view.innerHTML = `<section class="panel state">
    <h2>${notReady ? "The model is not ready" : e.status === 404 ? "Not found" : "Something went wrong"}</h2>
    <p>${esc(e.message)}</p>
    ${notReady ? "" : `<p><a href="#fleet/test">Back to the fleet</a></p>`}
  </section>`;
}

async function route() {
  const my = ++token;
  if (cleanup) cleanup();
  cleanup = redraw = null;
  const [name = "", a, b, c] = location.hash.replace(/^#\/?/, "").split("/");
  const current = name === "engine" || name === "model" ? name : "fleet";
  document.querySelectorAll("[data-nav]").forEach((el) => el.classList.toggle("on", el.dataset.nav === current));
  try {
    if (!S) {
      S = await cached("/status");
      SENSOR = Object.fromEntries(S.sensors.map((s) => [s.id, s.name]));
      const chip = document.getElementById("serving");
      const rmse = S.model.val_rul_rmse;
      chip.textContent = `Serving ${S.model.run || S.model.model_name}${rmse == null ? "" : ` · validation RMSE ${rmse.toFixed(2)}`}`;
      chip.hidden = false;
    }
    if (my !== token) return;
    if (current === "engine") await engineView(my, a, b, c);
    else if (current === "model") await modelView(my);
    else await fleetView(my, a);
  } catch (e) {
    if (my === token) showError(e);
  }
}

let lastWidth = window.innerWidth;
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (window.innerWidth === lastWidth) return;
    lastWidth = window.innerWidth;
    if (redraw) redraw();
  }, 150);
});
window.addEventListener("hashchange", route);
route();

// ---- fleet

async function fleetView(my, split) {
  if (!S.splits.some((s) => s.id === split)) split = S.splits[0].id;
  const meta = S.splits.find((s) => s.id === split);
  view.innerHTML = `<p class="state">Scoring ${meta.engines} engines…</p>`;
  const f = await cached(`/fleet?split=${split}`);
  if (my !== token) return;

  const rtf = f.run_to_failure;
  const cap = S.rul_cap;
  const sensorIds = S.sensors.map((s) => s.id);
  const maxRmse = Math.max(...f.engines.map((e) => e.life_rmse));
  const link = (e) => `<a href="#engine/${split}/${e.engine_id}">${e.engine_id}</a>`;
  const watching = (e) => (e.top_sensor ? `<span title="${esc(SENSOR[e.top_sensor])}">${e.top_sensor}</span>` : "–");
  const engineCol = { key: "engine_id", label: "Engine", val: (e) => e.engine_id, cell: link };
  const watchCol = (label) => ({ key: "top_sensor", label, val: (e) => sensorIds.indexOf(e.top_sensor), cell: watching });
  const cols = rtf
    ? [
        engineCol,
        { key: "cycle", label: "Life, cycles", num: true, val: (e) => e.cycle, cell: (e) => e.cycle },
        {
          key: "life_rmse",
          label: "RUL error over life",
          num: true,
          val: (e) => e.life_rmse,
          cell: (e) =>
            `<span class="hbar plain"><i style="width:${(e.life_rmse / maxRmse) * 100}%"></i></span><span class="hnum">${num(e.life_rmse, 1)}</span>`,
        },
        { key: "life_stage_acc", label: "Stage right over life", num: true, val: (e) => e.life_stage_acc, cell: (e) => pct(e.life_stage_acc) },
        watchCol("Watching at failure"),
      ]
    : [
        engineCol,
        {
          key: "stage",
          label: "Stage",
          val: (e) => -S.stages.indexOf(e.stage),
          cell: (e) => pill(e.stage) + (e.stage === e.stage_true ? "" : ` <small>actually ${esc(e.stage_true)}</small>`),
        },
        {
          key: "health",
          label: "Health",
          num: true,
          val: (e) => e.health,
          cell: (e) =>
            `<span class="hbar ${cls(e.stage)}"><i style="width:${e.health}%"></i></span><span class="hnum">${num(e.health)}</span>`,
        },
        { key: "rul_pred", label: "Predicted RUL", num: true, val: (e) => e.rul_pred, cell: (e) => num(e.rul_pred) },
        {
          key: "rul_actual",
          label: "Actual RUL",
          num: true,
          val: (e) => e.rul_actual,
          cell: (e) =>
            e.rul_actual > cap
              ? `<span title="${e.rul_actual} cycles. Scored as ${cap}, the cap the model is trained on.">${cap}+</span>`
              : e.rul_actual,
        },
        { key: "error", label: "Error", num: true, val: (e) => e.rul_pred - e.rul_true, cell: (e) => signed(e.rul_pred - e.rul_true) },
        { key: "cycle", label: "Last cycle", num: true, val: (e) => e.cycle, cell: (e) => e.cycle },
        watchCol("Watching"),
      ];

  let filter = null;
  let sort = { key: rtf ? "engine_id" : "rul_pred", dir: 1 };

  const hint = {
    CRITICAL: `Fewer than ${S.critical_below} cycles left`,
    WARNING: `${S.critical_below} to ${S.healthy_above} cycles left`,
    HEALTHY: `More than ${S.healthy_above} cycles left`,
  };
  const shown = [...S.stages].reverse(); // most urgent first
  let summary;
  if (rtf) {
    summary = `<p class="note">These engines ran until they failed, so each one ends CRITICAL with no life left.
      The table scores the model over each engine's whole life instead: its RUL error (RMSE, in cycles) and how often it named the right stage.
      Averaged over the ${f.engines.length} engines: ${num(mean(f.engines.map((e) => e.life_rmse)), 1)} cycles and ${pct(mean(f.engines.map((e) => e.life_stage_acc)))}.
      ${split === "train" ? "The model was trained on these engines, so it should do better here than on engines it has not seen." : ""}</p>`;
  } else {
    const right = f.engines.filter((e) => e.stage === e.stage_true).length;
    const rmse = Math.sqrt(mean(f.engines.map((e) => (e.rul_pred - e.rul_true) ** 2)));
    summary = `<div class="tiles">${shown
      .map(
        (s) =>
          `<button class="tile ${cls(s)}" data-stage="${s}" aria-pressed="false"><b>${f.counts[s]}</b><span>${s}</span><small>${hint[s]}</small></button>`,
      )
      .join("")}</div>
      <div class="stagebar" aria-hidden="true">${shown.map((s) => `<i class="${cls(s)}" style="flex:${f.counts[s]}"></i>`).join("")}</div>
      <p class="note">Against the true answers: the stage is right for ${right} of ${f.engines.length} engines and the RUL error (RMSE) is ${num(rmse, 1)} cycles.
      Select a stage to filter, a column to sort, a row to open the engine.</p>`;
  }

  view.innerHTML = `
    <div class="head">
      <div>
        <h1>${esc(f.label)}</h1>
        <p class="sub">${esc(f.description)} ${rtf ? "" : "Each row is the model's reading at the engine's last recorded cycle."} RUL is remaining useful life, in cycles.</p>
      </div>
      <div class="seg">${S.splits
        .map(
          (s) =>
            `<a href="#fleet/${s.id}" class="${s.id === split ? "on" : ""}"${s.id === split ? ' aria-current="page"' : ""}>${esc(s.label)} <small>${s.engines}</small></a>`,
        )
        .join("")}</div>
    </div>
    ${summary}
    <section class="panel"><header><h2 id="count"></h2></header><div class="scroll" id="table"></div></section>`;

  function draw() {
    const col = cols.find((c) => c.key === sort.key);
    const rows = f.engines
      .filter((e) => !filter || e.stage === filter)
      .sort((x, y) => (col.val(x) - col.val(y)) * sort.dir || x.engine_id - y.engine_id);
    const head = cols
      .map((c) => {
        const on = c.key === sort.key;
        return `<th class="${c.num ? "num" : ""}"${on ? ` aria-sort="${sort.dir > 0 ? "ascending" : "descending"}"` : ""}>
          <button data-k="${c.key}" class="${on ? "on" : ""}">${c.label}${on ? (sort.dir > 0 ? " ↑" : " ↓") : ""}</button></th>`;
      })
      .join("");
    const body = rows
      .map((e) => `<tr data-id="${e.engine_id}">${cols.map((c) => `<td class="${c.num ? "num" : ""}">${c.cell(e)}</td>`).join("")}</tr>`)
      .join("");
    $("#table").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
    $("#count").textContent = `${rows.length} ${rows.length === 1 ? "engine" : "engines"}${filter ? `, ${filter}` : ""}`;
    view.querySelectorAll(".tile").forEach((t) => {
      const on = t.dataset.stage === filter;
      t.classList.toggle("on", on);
      t.setAttribute("aria-pressed", on);
    });
  }

  view.querySelectorAll(".tile").forEach((t) =>
    t.addEventListener("click", () => {
      filter = filter === t.dataset.stage ? null : t.dataset.stage;
      draw();
    }),
  );
  $("#table").addEventListener("click", (e) => {
    const th = e.target.closest("button[data-k]");
    if (th) {
      sort = { key: th.dataset.k, dir: sort.key === th.dataset.k ? -sort.dir : 1 };
      return draw();
    }
    const tr = e.target.closest("tr[data-id]");
    if (tr && !e.target.closest("a")) location.hash = `#engine/${split}/${tr.dataset.id}`;
  });
  draw();
}

// ---- engine

const LIFE_LEFT = 62; // room for the stage strip's row labels under the life chart

function stageStrip(el, h, x0, x1) {
  const W = width(el);
  const iw = W - LIFE_LEFT - 14;
  const sx = (v) => LIFE_LEFT + (x1 === x0 ? 0.5 : (v - x0) / (x1 - x0)) * iw;
  const half = x1 === x0 ? 2 : iw / (x1 - x0) / 2;
  let s = `<svg width="${W}" height="24" viewBox="0 0 ${W} 24" role="img" aria-label="Stage at each cycle, predicted above actual">`;
  [
    ["Predicted", h.stage_pred],
    ["Actual", h.stage_true],
  ].forEach(([label, stages], r) => {
    const y = r * 14;
    s += `<text class="tick" x="${LIFE_LEFT - 8}" y="${y + 9}" text-anchor="end">${label}</text>`;
    let a = 0;
    for (let k = 1; k <= stages.length; k++) {
      if (k < stages.length && stages[k] === stages[a]) continue;
      const xa = sx(h.cycles[a]) - half;
      const xb = sx(h.cycles[k - 1]) + half;
      s += `<rect class="st ${cls(S.stages[stages[a]])}" x="${xa.toFixed(1)}" y="${y}" width="${(xb - xa).toFixed(1)}" height="10"/>`;
      a = k;
    }
  });
  el.innerHTML = s + "</svg>";
}

async function engineView(my, split, id, cyc) {
  if (!split && lastEngine) return location.replace("#engine/" + lastEngine);
  if (!S.splits.some((s) => s.id === split)) split = S.splits[0].id;
  const meta = S.splits.find((s) => s.id === split);
  view.innerHTML = `<p class="state">Loading the engine…</p>`;
  const f = await cached(`/fleet?split=${split}`);
  if (my !== token) return;
  if (!id) return location.replace(`#engine/${split}/${f.engines[0].engine_id}`);
  const h = await cached(`/engines/${split}/${id}`);
  if (my !== token) return;
  id = h.engine_id;

  const ids = f.engines.map((e) => e.engine_id).sort((a, b) => a - b);
  const U = S.uniform_attention;
  const W = S.window;
  const cap = S.rul_cap;
  const sensors = S.sensors.map((s) => s.id);
  const n = h.cycles.length;
  const first = h.readings.cycles[0];
  const xMax = Math.max(h.fails_at, h.last_cycle);
  const attn = h.attention;
  const attnMax = attn ? Math.max(...attn.map((row) => Math.max(...row))) / U : 1;
  const times = (v) => `${(v / U).toFixed(1)}×`;
  const navLink = document.querySelector('[data-nav="engine"]');

  let i = Number.isFinite(+cyc) && cyc ? nearest(h.cycles, +cyc) : meta.run_to_failure ? Math.round((n - 1) * 0.7) : n - 1;
  let sensor = attn ? sensors[argmax(attn[i])] : sensors[0];
  let mode = "dead";
  let metric = "health";
  let card = null;
  let sim = null;
  let seq = 0;
  let timer = null;
  let playing = null;
  const charts = {};

  const at = ids.indexOf(id);
  const gap = h.fails_at - h.last_cycle;
  view.innerHTML = `
    <div class="head">
      <div>
        <h1>Engine ${id}</h1>
        <p class="sub">${esc(meta.label)} · ${h.recorded_cycles} cycles on record · ${
          gap > 0 ? `fails at cycle ${h.fails_at}, ${gap} ${gap === 1 ? "cycle" : "cycles"} after the record ends` : `failed at cycle ${h.fails_at}`
        }</p>
      </div>
      <div class="controls">
        <select id="split" aria-label="Engine group">${S.splits
          .map((s) => `<option value="${s.id}"${s.id === split ? " selected" : ""}>${esc(s.label)}</option>`)
          .join("")}</select>
        <button class="btn" id="prev" aria-label="Previous engine"${at <= 0 ? " disabled" : ""}>‹</button>
        <select id="engine" aria-label="Engine">${ids
          .map((e) => `<option value="${e}"${e === id ? " selected" : ""}>Engine ${e}</option>`)
          .join("")}</select>
        <button class="btn" id="next" aria-label="Next engine"${at >= ids.length - 1 ? " disabled" : ""}>›</button>
      </div>
    </div>
    ${
      h.recorded_cycles < W
        ? `<p class="note">This engine has ${h.recorded_cycles} cycles on record, fewer than the ${W} the model reads, so there is one prediction. The window is filled by repeating the first reading.</p>`
        : ""
    }
    <div class="grid-card">
      <section class="panel">
        <div class="card-top"><h2>At cycle <span id="c-cycle"></span></h2><span id="c-stage"></span></div>
        <div class="score" id="c-score"><b></b><span>health, out of 100</span></div>
        <div class="gauge" id="c-gauge"><i></i></div>
        <dl class="facts">
          <div><dt>Estimated remaining life</dt><dd id="c-rul"></dd></div>
          <div><dt>Actual remaining life</dt><dd id="c-true"></dd></div>
          <div><dt>Actual stage</dt><dd id="c-stage-true"></dd></div>
        </dl>
        ${attn ? `<div><h3>Watching most</h3><div class="watch" id="c-watch"></div></div>` : ""}
        <div data-live><h3>Stage probabilities</h3><div class="probs" id="c-probs"></div></div>
        <details data-live><summary>Output card, as the command line prints it</summary><pre id="c-text"></pre></details>
      </section>
      <section class="panel">
        <header>
          <h2>Over the engine's life</h2>
          <div class="seg" id="metric">
            <button data-m="health" class="on">Health</button><button data-m="rul">Remaining life</button>
          </div>
        </header>
        <div class="legend">
          <span><i class="key"></i>Predicted</span>
          <span><i class="key truth"></i><span id="truth-label">Actual</span></span>
          <span><i class="key box critical"></i>Critical</span>
          <span><i class="key box warning"></i>Warning</span>
          <span><i class="key box healthy"></i>Healthy</span>
        </div>
        <div id="life"></div>
        <div id="strip"></div>
        <div class="scrub">
          <button class="btn" id="play"${n < 2 ? " disabled" : ""}>Play</button>
          <input type="range" id="scrub" min="0" max="${n - 1}" step="1" aria-label="Cycle"${n < 2 ? " disabled" : ""}>
          <output id="scrub-out"></output>
        </div>
      </section>
    </div>
    ${
      attn
        ? `<div class="grid2">
      <section class="panel">
        <header><h2>Where the model is looking</h2></header>
        <p class="note">Each sensor's share of attention over the ${W}-cycle window, as a multiple of an even split. Select a sensor to follow it below.</p>
        <div id="bars"></div>
        <p class="note" id="bars-note"></p>
      </section>
      <section class="panel" data-live>
        <header><h2>Inside the ${W}-cycle window</h2></header>
        <p class="note" id="win-note"></p>
        <div id="win"></div>
        <div class="legend"><span><i class="key box hot"></i>More than an even share</span><span><i class="key box cold"></i>Less</span></div>
      </section>
    </div>
    <section class="panel">
      <header><h2>Attention over the engine's life</h2></header>
      <p class="note">One column per cycle, one row per sensor. Click or drag to move to a cycle.</p>
      <div id="attnlife"></div>
    </section>`
        : `<p class="note">The model being served has no attention layer, so there is no sensor attention to show.</p>`
    }
    <div class="grid2">
      <section class="panel">
        <header>
          <h2>Sensor reading</h2>
          <label class="field">Sensor <select id="sensor">${S.sensors
            .map((s) => `<option value="${s.id}">${s.id} · ${esc(s.name)}</option>`)
            .join("")}</select></label>
        </header>
        <p class="note">Raw readings over the engine's record. The shaded band is the window the model reads at this cycle.</p>
        <div id="reading"></div>
        <div>
          <h3>Inside the window, as the model sees it</h3>
          <div class="legend"><span><i class="key"></i>As recorded</span><span><i class="key broken"></i>With the failure</span></div>
        </div>
        <div id="simseries" data-live></div>
        <p class="note">Scaled so the range seen in training is 0 to 1.</p>
      </section>
      <section class="panel">
        <header>
          <h2>Break <span id="sim-sensor"></span></h2>
          <div class="seg" id="mode">${S.modes
            .map((m) => `<button data-mode="${m}" class="${m === mode ? "on" : ""}">${m[0].toUpperCase() + m.slice(1)}</button>`)
            .join("")}</div>
        </header>
        <p class="note" id="mode-note"></p>
        <div class="deltas" id="deltas" data-live></div>
        <p class="note" id="sim-note" data-live></p>
        <div>
          <h3>If each sensor failed in turn</h3>
          <p class="note" id="sweep-note"></p>
        </div>
        <div id="sweep" data-live></div>
      </section>
    </div>`;

  // ---- charts that change only with the engine, the metric or the sensor

  function drawLife() {
    const isHealth = metric === "health";
    const hs = (rul) => 100 * (Math.min(rul, cap) / cap) ** S.health_exponent;
    const top = isHealth ? 100 : cap;
    const scale = isHealth ? hs : (rul) => rul;
    charts.life = lineChart($("#life"), {
      height: 250,
      left: LIFE_LEFT,
      label: `${isHealth ? "Health score" : "Remaining useful life"} of engine ${id} at each cycle, predicted and actual`,
      x: { domain: [first, xMax], label: "Cycle" },
      y: { domain: [0, top], ticks: [0, 1, 2, 3, 4, 5].map((k) => (top / 5) * k) },
      zones: [
        { y0: 0, y1: scale(S.critical_below), cls: "critical" },
        { y0: scale(S.healthy_above), y1: top, cls: "healthy" },
      ],
      vlines: [{ x: h.fails_at, label: `${gap > 0 ? "Fails" : "Failed"} at ${h.fails_at}` }],
      series: [
        { cls: "truth", points: h.cycles.map((c, k) => [c, isHealth ? h.health_true[k] : h.rul_true[k]]) },
        { cls: "pred", points: h.cycles.map((c, k) => [c, isHealth ? h.health_pred[k] : h.rul_pred[k]]) },
      ],
      onPick: (x) => setCycle(nearest(h.cycles, x)),
    });
    $("#truth-label").textContent = isHealth ? "Actual" : `Actual, capped at ${cap}`;
    stageStrip($("#strip"), h, first, xMax);
    charts.life.setCursor(h.cycles[i]);
  }

  function drawAttnLife() {
    if (!attn) return;
    const el = $("#attnlife");
    charts.attnlife = heatmap(el, {
      label: `Attention on each sensor at every cycle of engine ${id}`,
      rows: sensors,
      values: sensors.map((_, r) => attn.map((row) => row[r] / U)),
      center: 1,
      max: attnMax,
      cellH: 14,
      colTicks: ticks(h.cycles[0], h.cycles[n - 1], Math.max(2, Math.floor(width(el) / 110))).map((c) => ({
        i: nearest(h.cycles, c),
        label: String(c),
      })),
      xLabel: "Cycle",
      onPickCol: (c) => setCycle(c),
    });
    charts.attnlife.setCursor(i);
  }

  function moveReading() {
    const c = h.cycles[i];
    charts.reading.setCursor(c);
    charts.reading.setWindow(Math.max(first, c - W + 1), c);
  }

  function drawReading() {
    const ys = h.readings.sensors[sensor];
    let lo = Math.min(...ys);
    let hi = Math.max(...ys);
    if (hi === lo) {
      lo -= 1;
      hi += 1;
    }
    const pad = (hi - lo) * 0.06;
    const yt = ticks(lo - pad, hi + pad, 4);
    charts.reading = lineChart($("#reading"), {
      height: 230,
      left: Math.max(44, 16 + 6.4 * Math.max(...yt.map((v) => String(v).length))),
      label: `Raw readings of ${sensor}, ${SENSOR[sensor]}, over the record of engine ${id}`,
      x: { domain: [first, h.last_cycle], label: "Cycle" },
      y: { domain: [lo - pad, hi + pad], ticks: yt },
      series: [{ cls: "pred", points: h.readings.cycles.map((c, k) => [c, ys[k]]) }],
      window: true,
      onPick: (x) => setCycle(nearest(h.cycles, x)),
    });
    moveReading();
  }

  // ---- everything that follows the cycle, straight from the history already loaded

  function drawNow() {
    const cycle = h.cycles[i];
    const stage = S.stages[h.stage_pred[i]];
    const actual = h.rul_actual[i];
    $("#c-cycle").textContent = cycle;
    $("#c-stage").innerHTML = pill(stage);
    $("#c-score").className = `score ${cls(stage)}`;
    $("#c-score b").textContent = Math.round(h.health_pred[i]);
    $("#c-gauge").className = `gauge ${cls(stage)}`;
    $("#c-gauge i").style.width = `${h.health_pred[i]}%`;
    $("#c-rul").textContent = `${num(h.rul_pred[i])} cycles`;
    $("#c-true").innerHTML = `${actual} cycles${actual > cap ? `<small>scored as ${cap}, the cap the model is trained on</small>` : ""}`;
    $("#c-stage-true").innerHTML = pill(S.stages[h.stage_true[i]]);
    $("#scrub").value = i;
    $("#scrub-out").textContent = `Cycle ${cycle}`;
    charts.life.setCursor(cycle);
    moveReading();
    if (!attn) return;

    const row = attn[i];
    charts.attnlife.setCursor(i);
    $("#c-watch").innerHTML = row
      .map((v, k) => [v, sensors[k]])
      .sort((x, y) => y[0] - x[0])
      .slice(0, 3)
      .map(([v, s]) => `<button class="chipbtn" data-s="${s}" title="${esc(SENSOR[s])}"><b>${s}</b> ${times(v)}</button>`)
      .join("");
    barChart($("#bars"), {
      height: 210,
      label: `Attention on each sensor at cycle ${cycle}, as a multiple of an even split`,
      items: sensors.map((s, k) => ({
        label: s,
        value: row[k] / U,
        cls: (row[k] > U ? "hot" : "") + (s === sensor ? " sel" : ""),
        title: `${s} · ${SENSOR[s]}: ${times(row[k])} an even share`,
      })),
      ref: { value: 1, label: "even split" },
      max: attnMax,
      format: (v) => `${v}×`,
      onPick: (k) => setSensor(sensors[k]),
    });
    const v = row[sensors.indexOf(sensor)];
    $("#bars-note").textContent = `${sensor} · ${SENSOR[sensor]}: ${times(v)} an even share, ${(v * 100).toFixed(1)}% of the model's attention.`;
  }

  // ---- the two requests made for a cycle: its card and the sensor failure

  function drawCard() {
    $("#c-probs").innerHTML = S.stages
      .map(
        (s, k) =>
          `<div><span>${s}</span><span class="hbar ${cls(s)}"><i style="width:${card.stage_probs[k] * 100}%"></i></span><span>${pct(card.stage_probs[k])}</span></div>`,
      )
      .join("");
    $("#c-text").textContent = card.text;
    if (!card.attention) return;
    const wc = card.window_cycles;
    const values = sensors.map((_, r) => card.attention.matrix.map((step) => step[r] / U));
    heatmap($("#win"), {
      label: `Attention on each sensor at each of the ${W} cycles ending at cycle ${card.cycle}`,
      rows: sensors,
      values,
      center: 1,
      max: Math.max(...values.map((r) => Math.max(...r))),
      cellH: 14,
      colTicks: [0, Math.round((W - 1) / 3), Math.round(((W - 1) * 2) / 3), W - 1].map((k) => ({ i: k, label: String(wc[k]) })),
      xLabel: "Cycle",
      title: (r, c, v) => `${sensors[r]} at cycle ${wc[c]}: ${v.toFixed(1)}× an even share`,
      onPickRow: (r) => setSensor(sensors[r]),
    });
    $("#win-note").textContent =
      `The same attention cycle by cycle, for cycles ${wc[0]} to ${wc[W - 1]}.` +
      (card.padded_timesteps ? ` The first ${card.padded_timesteps} columns are padding.` : "");
  }

  function drawSim() {
    const { clean, broken } = sim;
    const moved = clean.stage_name !== broken.stage_name;
    $("#deltas").innerHTML = `
      <div><span>Estimated remaining life</span><b>${num(clean.rul)} → ${num(broken.rul)}</b><small>${signed(sim.rul_change)} cycles</small></div>
      <div><span>Health</span><b>${num(clean.health)} → ${num(broken.health)}</b><small>${signed(sim.health_change)} points</small></div>
      <div><span>Stage</span><b>${pill(clean.stage_name)} → ${pill(broken.stage_name)}</b><small class="${moved ? "moved" : ""}">${
        moved ? "The stage changed" : "The stage held"
      }</small></div>`;

    const padded = h.recorded_cycles < W;
    const xs = sim.series.clean.map((_, k) => (padded ? k + 1 : sim.cycle - W + 1 + k));
    const all = [...sim.series.clean, ...sim.series.broken];
    lineChart($("#simseries"), {
      height: 170,
      label: `Scaled readings of ${sim.sensor} in the window, as recorded and with the failure`,
      x: { domain: [xs[0], xs[xs.length - 1]], label: padded ? "Position in the window" : "Cycle" },
      y: { domain: [Math.min(0, Math.floor(Math.min(...all) * 4) / 4), Math.max(1, Math.ceil(Math.max(...all) * 4) / 4)] },
      series: [
        { cls: "pred", points: sim.series.clean.map((v, k) => [xs[k], v]) },
        { cls: "broken", points: sim.series.broken.map((v, k) => [xs[k], v]) },
      ],
    });
    $("#sim-note").textContent = sim.attention
      ? `The model gave ${sim.sensor} ${times(sim.attention.clean)} an even share of attention before the failure and ${times(sim.attention.broken)} after.`
      : "";

    barChart($("#sweep"), {
      height: 200,
      label: `Change in estimated remaining life at cycle ${sim.cycle} when each sensor fails (${sim.mode})`,
      items: sim.sweep.map((d) => ({
        label: d.sensor,
        value: d.rul_change,
        cls: (d.attention > U ? "hot" : "") + (d.sensor === sensor ? " sel" : ""),
        title: `${d.sensor} · ${SENSOR[d.sensor]}: ${signed(d.rul_change)} cycles${d.attention == null ? "" : `, attention ${times(d.attention)}`}`,
      })),
      format: (v) => (v > 0 ? "+" : "") + String(v).replace("-", "−"),
      onPick: (k) => setSensor(sensors[k]),
    });
  }

  function refresh(delay = 140) {
    clearTimeout(timer);
    const mine = ++seq;
    view.querySelectorAll("[data-live]").forEach((el) => el.classList.add("stale"));
    timer = setTimeout(async () => {
      const cycle = h.cycles[i];
      try {
        const [c, s] = await Promise.all([
          cached(`/engines/${split}/${id}/card?cycle=${cycle}`),
          cached(`simulate/${split}/${id}/${cycle}/${sensor}/${mode}`, () =>
            api(`/engines/${split}/${id}/simulate`, { sensor, mode, cycle }),
          ),
        ]);
        if (mine !== seq || my !== token) return;
        card = c;
        sim = s;
        drawCard();
        drawSim();
        view.querySelectorAll("[data-live]").forEach((el) => el.classList.remove("stale"));
        lastEngine = `${split}/${id}/${cycle}`;
        history.replaceState(null, "", "#engine/" + lastEngine);
        navLink.href = "#engine/" + lastEngine;
      } catch (e) {
        if (mine === seq && my === token) showError(e);
      }
    }, delay);
  }

  function setCycle(k) {
    k = Math.min(n - 1, Math.max(0, k));
    if (k === i) return;
    i = k;
    drawNow();
    refresh();
  }

  function setSensor(s) {
    sensor = s;
    $("#sensor").value = s;
    $("#sim-sensor").textContent = s;
    drawReading();
    drawNow();
    refresh(0);
  }

  function setMode(m) {
    mode = m;
    view.querySelectorAll("#mode button").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
    $("#mode-note").textContent = MODE_NOTE[m](W);
    $("#sweep-note").textContent =
      `Change in estimated remaining life, in cycles, when one sensor at a time goes ${m}.` +
      (attn ? " Blue bars are the sensors holding more than an even share of attention." : "");
    refresh(0);
  }

  function stop() {
    clearInterval(playing);
    playing = null;
    const btn = $("#play");
    if (btn) btn.textContent = "Play";
  }

  function play() {
    if (playing) return stop();
    if (i >= n - 1) setCycle(0);
    const step = Math.max(1, Math.round(n / 120));
    $("#play").textContent = "Pause";
    playing = setInterval(() => (i >= n - 1 ? stop() : setCycle(i + step)), 70);
  }

  // ---- wiring

  $("#split").addEventListener("change", (e) => (location.hash = `#engine/${e.target.value}`));
  $("#engine").addEventListener("change", (e) => (location.hash = `#engine/${split}/${e.target.value}`));
  $("#prev").addEventListener("click", () => (location.hash = `#engine/${split}/${ids[at - 1]}`));
  $("#next").addEventListener("click", () => (location.hash = `#engine/${split}/${ids[at + 1]}`));
  $("#play").addEventListener("click", play);
  $("#scrub").addEventListener("input", (e) => setCycle(+e.target.value));
  $("#sensor").addEventListener("change", (e) => setSensor(e.target.value));
  $("#mode").addEventListener("click", (e) => e.target.dataset.mode && setMode(e.target.dataset.mode));
  $("#metric").addEventListener("click", (e) => {
    if (!e.target.dataset.m) return;
    metric = e.target.dataset.m;
    view.querySelectorAll("#metric button").forEach((b) => b.classList.toggle("on", b.dataset.m === metric));
    drawLife();
  });
  if (attn) {
    $("#c-watch").addEventListener("click", (e) => {
      const chip = e.target.closest("[data-s]");
      if (chip) setSensor(chip.dataset.s);
    });
  }

  cleanup = () => {
    stop();
    clearTimeout(timer);
  };
  redraw = () => {
    drawLife();
    drawAttnLife();
    drawReading();
    drawNow();
    if (card) drawCard();
    if (sim) drawSim();
  };

  $("#sensor").value = sensor;
  $("#sim-sensor").textContent = sensor;
  drawLife();
  drawAttnLife();
  drawReading();
  drawNow();
  setMode(mode);
}

// ---- model

async function modelView(my) {
  view.innerHTML = `<p class="state">Scoring the trained models…</p>`;
  const m = await cached("/models");
  if (my !== token) return;
  if (!m.runs.length) {
    view.innerHTML = `<section class="panel state"><h2>No finished training runs</h2>
      <p>Train one from the repo root with <code>python -m models.train --model attention --data real</code>, then restart the server.</p></section>`;
    return;
  }

  const U = S.uniform_attention;
  const sensors = S.sensors.map((s) => s.id);
  const label = (r) => MODEL_LABEL[r.model_name] || r.model_name;
  const withAttn = m.runs.find((r) => r.attention_by_stage);
  let sel = m.runs.find((r) => r.run === m.serving) || m.runs[0];

  const metrics = [
    { label: "Validation RMSE", get: (r) => r.val && r.val.rul_rmse, show: (v) => num(v, 2), best: Math.min },
    { label: "Test RMSE", get: (r) => r.test.rul_rmse, show: (v) => num(v, 2), best: Math.min },
    { label: "Test MAE", get: (r) => r.test.rul_mae, show: (v) => num(v, 2), best: Math.min },
    { label: "Test NASA score", get: (r) => r.test.nasa_score, show: (v) => num(v), best: Math.min },
    { label: "Test stage accuracy", get: (r) => r.test.stage_acc, show: pct, best: Math.max },
  ];
  for (const mt of metrics) {
    const values = m.runs.map(mt.get).filter((v) => v != null);
    mt.top = values.length > 1 ? mt.best(...values) : null;
  }
  const valN = m.runs.map((r) => r.val && r.val.n).find((v) => v != null);

  view.innerHTML = `
    <div class="head">
      <div>
        <h1>Model</h1>
        <p class="sub">${m.runs.length} models trained on the same engines. The API serves ${esc(m.serving || "none of them")}.</p>
      </div>
    </div>
    <section class="panel">
      <header><h2>Results</h2></header>
      <div class="scroll" id="results"></div>
      <p class="note">RMSE and MAE are errors in remaining useful life, in cycles. The NASA score punishes late predictions harder than early ones. Lower is better for all three; the best in each column is in bold.
      The test set is ${m.runs[0].test.n} engines with one prediction each, so small gaps between models are not conclusive${valN ? `; validation has ${valN.toLocaleString("en")} windows` : ""}.</p>
    </section>
    <div class="head">
      <h2>One model in detail</h2>
      <div class="seg" id="runs">${m.runs.map((r) => `<button data-run="${esc(r.run)}">${esc(label(r))}</button>`).join("")}</div>
    </div>
    <div class="grid2">
      <section class="panel">
        <header><h2>Predicted against actual, test engines</h2></header>
        <div class="legend">${S.stages
          .map((s) => `<span><i class="key box ${cls(s)}"></i>Actually ${s}</span>`)
          .join("")}<span><i class="key truth"></i>Perfect prediction</span></div>
        <div id="scatter"></div>
      </section>
      <section class="panel">
        <header><h2>Validation RMSE during training</h2></header>
        <div class="legend">${m.runs
          .filter((r) => r.history)
          .map((r) => `<span><i class="key m-${esc(r.model_name)}"></i>${esc(label(r))}</span>`)
          .join("")}</div>
        <div id="epochs"></div>
      </section>
    </div>
    <div class="grid2">
      <section class="panel">
        <header><h2>Error by stage, held-out engines</h2></header>
        <div class="scroll" id="bystage"></div>
        <p class="note">Bias is the average of predicted minus actual. Above zero, the model expects failure later than it comes. Recall is how often a window in that stage is given that stage.</p>
      </section>
      ${
        withAttn
          ? `<section class="panel">
        <header><h2>Attention by stage</h2></header>
        <p class="note">Average attention on each sensor in the ${esc(label(withAttn))} model, on held-out engines, as a multiple of an even split.</p>
        <div id="attnstage"></div>
      </section>`
          : ""
      }
    </div>`;

  function drawResults() {
    $("#results").innerHTML = `<table>
      <thead><tr><th>Model</th>${metrics.map((mt) => `<th class="num">${mt.label}</th>`).join("")}<th class="num">Best epoch</th></tr></thead>
      <tbody>${m.runs
        .map(
          (r) => `<tr data-run="${esc(r.run)}" class="${r === sel ? "on" : ""}">
            <td>${esc(label(r))}${r.run === m.serving ? `<span class="badge">serving</span>` : ""}</td>
            ${metrics
              .map((mt) => {
                const v = mt.get(r);
                return `<td class="num">${v != null && v === mt.top ? `<b>${mt.show(v)}</b>` : mt.show(v)}</td>`;
              })
              .join("")}
            <td class="num">${r.epoch ?? "–"}</td>
          </tr>`,
        )
        .join("")}</tbody></table>`;
    view.querySelectorAll("#runs button").forEach((b) => b.classList.toggle("on", b.dataset.run === sel.run));
  }

  function drawDetail() {
    const p = sel.test_points;
    scatter($("#scatter"), {
      label: `Predicted against actual remaining useful life for the test engines, ${label(sel)}`,
      domain: [0, S.rul_cap],
      xLabel: `Actual RUL, capped at ${S.rul_cap}`,
      yLabel: "Predicted RUL",
      points: p.engine_id.map((e, k) => ({
        x: p.rul_true[k],
        y: p.rul_pred[k],
        cls: cls(S.stages[p.stage_true[k]]),
        title: `Engine ${e}: predicted ${num(p.rul_pred[k])}, actual ${num(p.rul_true[k])}`,
      })),
    });

    const by = sel.val_errors_by_stage;
    $("#bystage").innerHTML = by
      ? `<table>
        <thead><tr><th>Stage</th><th class="num">Windows</th><th class="num">RMSE</th><th class="num">MAE</th><th class="num">Bias</th><th class="num">Recall</th></tr></thead>
        <tbody>${S.stages
          .map(
            (s) => `<tr><td>${pill(s)}</td><td class="num">${num(by[s].n)}</td><td class="num">${num(by[s].rmse, 1)}</td>
              <td class="num">${num(by[s].mae, 1)}</td><td class="num">${signed(by[s].bias)}</td><td class="num">${pct(sel.val[`recall_${cls(s)}`])}</td></tr>`,
          )
          .join("")}</tbody></table>`
      : `<p class="note">The saved validation split was not found, so there is nothing to score.</p>`;
  }

  function drawFixed() {
    const runs = m.runs.filter((r) => r.history);
    if (runs.length) {
      const all = runs.flatMap((r) => r.history.val_rul_rmse);
      const epochs = runs.flatMap((r) => r.history.epoch);
      lineChart($("#epochs"), {
        height: 300,
        label: "Validation RMSE after each training epoch, one line per model",
        x: { domain: [Math.min(...epochs), Math.max(...epochs)], label: "Epoch" },
        y: { domain: [Math.floor(Math.min(...all) / 5) * 5, Math.ceil(Math.max(...all) / 5) * 5] },
        series: runs.map((r) => ({
          cls: `m-${r.model_name}`,
          points: r.history.epoch.map((e, k) => [e, r.history.val_rul_rmse[k]]),
        })),
      });
    }
    if (withAttn) {
      const values = S.stages.map((s) => sensors.map((id) => withAttn.attention_by_stage[s][id] / U));
      heatmap($("#attnstage"), {
        label: "Average attention on each sensor, by stage",
        left: 70,
        rows: S.stages,
        values,
        center: 1,
        max: Math.max(...values.flat()),
        cellH: 36,
        colTicks: sensors.map((id, k) => ({ i: k, label: id })),
        annot: (v) => v.toFixed(1),
        title: (r, c, v) => `${sensors[c]} · ${SENSOR[sensors[c]]}, ${S.stages[r]}: ${v.toFixed(1)}× an even share`,
      });
    }
  }

  function pick(run) {
    const next = m.runs.find((r) => r.run === run);
    if (!next || next === sel) return;
    sel = next;
    drawResults();
    drawDetail();
  }
  $("#runs").addEventListener("click", (e) => e.target.dataset.run && pick(e.target.dataset.run));
  $("#results").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-run]");
    if (tr) pick(tr.dataset.run);
  });

  redraw = () => {
    drawDetail();
    drawFixed();
  };
  drawResults();
  redraw();
}
