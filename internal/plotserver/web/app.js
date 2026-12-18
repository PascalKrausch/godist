async function loadPayload(bins, kde) {
  const params = new URLSearchParams();
  if (bins) params.set("bins", bins);
  if (kde) params.set("kde", kde);
  const query = params.toString();
  const url = query ? `/api/plot?${query}` : "/api/plot";
  const response = await fetch(url);

  if (!response.ok) {
    throw new Error(`API request failed: HTTP ${response.status}`);
  }

  return response.json();
}

// Obergrenze der Klassenanzahl, identisch mit plot.MaxBins im Backend.
const MAX_BINS = 500;

// Obergrenze des KDE-Glättungsfaktors, identisch mit plotserver.maxKDEFactor im Backend.
const MAX_KDE_FACTOR = 20;

// uPlot zeichnet ohne explizite Farbe nichts sichtbar, daher gibt es Paletten pro Theme.
const THEME_STORAGE_KEY = "godist-theme";

const THEMES = {
  light: {
    axis: "#52606d",
    grid: "rgba(23, 32, 42, 0.08)",
    text: "#17202a",
    surface: "#ffffff",
    muted: "#667085",
    cloud: "rgba(23, 32, 42, 0.12)",
    histogram: "#4682b4",
    histogramFill: "rgba(70, 130, 180, 0.28)",
    kde: "#7f7f7f",
    critical: "#d62728",
    series: ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2"],
    cf: [
      "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#008080", "#9a6324", "#f032e6",
      "#808000", "#000075", "#800000", "#469990", "#a9a9a9", "#b8860b", "#2f4f4f",
      "#ff69b4", "#7fdbff", "#5c3c92", "#c0c000",
    ],
  },
  dark: {
    axis: "#a7b0bc",
    grid: "rgba(230, 233, 238, 0.08)",
    text: "#e6e9ee",
    surface: "#1c222a",
    muted: "#9aa4b0",
    cloud: "rgba(230, 233, 238, 0.14)",
    histogram: "#7fb3d5",
    histogramFill: "rgba(127, 179, 213, 0.2)",
    kde: "#9aa4b0",
    critical: "#ff6b6b",
    series: ["#ff6b6b", "#6fb3e0", "#5cc98a", "#c39bd3", "#f4a259", "#c89b8a", "#f0a6c0"],
    cf: [
      "#ff6b7a", "#6fd18b", "#7ea6ff", "#ffab5e", "#c77dff", "#4fd1c5", "#d2a06a", "#ff8ae6",
      "#b5c44a", "#6f7fd8", "#d96a6a", "#6fd0b8", "#b8c0c8", "#e5b94f", "#7fa8a8",
      "#ff9ecf", "#a5e8ff", "#a98ae0", "#d6d65a",
    ],
  },
};

// Zustand des Dashboards: Diagramme werden bei einem Designwechsel neu aufgebaut und sonst nur mit neuen Daten aktualisiert.
const state = {
  pdf: null,
  cdf: null,
  survival: null,
  qq: [],
  cf: null,
  cfFocus: null,
  summaryRows: [],
  descriptiveBuilt: false,
  hidden: new Set(),
  togglesBuilt: false,
  zeroRows: [],
  bins: null,
  kde: null,
  payload: null,
  resizeObservers: new Set(),
};

function themePreference() {
  try {
    const preference = localStorage.getItem(THEME_STORAGE_KEY);
    return preference === "light" || preference === "dark" || preference === "system" ? preference : "system";
  } catch {
    return "system";
  }
}

function resolvedThemeMode(preference) {
  if (preference !== "system") return preference;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function currentTheme() {
  return THEMES[document.documentElement.dataset.theme === "dark" ? "dark" : "light"];
}

function applyThemePreference(preference) {
  document.documentElement.dataset.theme = resolvedThemeMode(preference);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, preference);
  } catch {
  }
  rebuildCharts();
}

function seriesOptions(curve, color) {
  const opts = {
    label: curve.name,
    stroke: color,
    width: 2,
    points: { show: false },
    show: !state.hidden.has(curve.name),
  };

  if (curve.stepped) {
    // Stufenfunktion: Der Wert eines Punktes gilt bis zum nächsten Punkt.
    opts.paths = uPlot.paths.stepped({ align: 1 });
  }
  if (curve.fill) opts.fill = curve.fill;
  if (curve.dash) opts.dash = curve.dash;
  if (curve.markers) {
    // Nur Punkte zeichnen, ohne verbindende Linie.
    opts.paths = () => null;
    opts.points = { show: true, size: 5, stroke: color, fill: color };
  }

  return opts;
}

function axisOptions(label, theme) {
  return {
    label,
    stroke: theme.axis,
    font: "12px system-ui, sans-serif",
    grid: {
      show: true,
      stroke: theme.grid,
      width: 1,
    },
    ticks: {
      show: true,
      stroke: theme.axis,
      width: 1,
      size: 4,
    },
  };
}

function makeChart(element, x, curves, yLabel, logY = false) {
  const data = [x, ...curves.map(curve => curve.y)];
  const theme = currentTheme();

  const series = [{}, ...curves.map((curve, i) => seriesOptions(curve, curve.color || theme.series[i % theme.series.length]))];

  const opts = {
    width: element.clientWidth || 800,
    height: 320,
    scales: {
      x: { time: false },
      // Log-Skala: Nullwerte sind Lücken, Werte <= 0 werden nicht gezeichnet.
      ...(logY ? { y: { distr: 3, log: 10 } } : {}),
    },
    axes: [
      axisOptions("x", theme),
      axisOptions(yLabel, theme),
    ],
    series,
    legend: {
      show: true,
    },
    cursor: {
      drag: {
        x: true,
        y: false,
      },
    },
  };

  const chart = new uPlot(opts, data, element);

  // Breite an den Container anpassen, auch wenn sich das Layout später ändert.
  const observer = new ResizeObserver(() => {
    const width = element.clientWidth;
    if (width > 0 && width !== chart.width) {
      chart.setSize({ width, height: 320 });
    }
  });
  observer.observe(element);
  state.resizeObservers.add(observer);

  return chart;
}

function pdfCurves(payload) {
  const critical = payload.kde.critical_density;
  const theme = currentTheme();
  return [
    {
      name: "Histogramm",
      y: payload.histogram.grid_density,
      color: theme.histogram,
      stepped: true,
      fill: theme.histogramFill,
    },
    {
      name: "KDE",
      // null-Dichte (z. B. konstante Daten) wird als Lücke gezeichnet.
      y: payload.kde.density || new Array(payload.grid.length).fill(null),
      color: theme.kde,
      dash: [6, 4],
    },
    ...(critical ? [{
      name: "KDE (kritische Bandbreite)",
      y: critical,
      color: theme.critical,
      dash: [3, 3],
    }] : []),
    ...payload.models.map(model => ({ name: model.name, y: model.pdf })),
  ];
}

function cdfCurves(payload) {
  return [
    { name: "Empirische CDF", y: payload.ecdf, stepped: true, color: currentTheme().text },
    ...payload.models.map(model => ({ name: model.name, y: model.cdf })),
  ];
}

function renderPDF(payload) {
  const curves = pdfCurves(payload);
  if (state.pdf) {
    state.pdf.setData([payload.grid, ...curves.map(curve => curve.y)]);
    return;
  }
  state.pdf = makeChart(document.querySelector("#pdf-chart"), payload.grid, curves, "Dichte");
}

function survivalCurves(payload) {
  return [
    { name: "Empirische Survival", y: payload.empirical_survival, stepped: true, color: currentTheme().text },
    ...payload.models.map(model => ({ name: model.name, y: model.survival })),
  ];
}

function renderCDF(payload) {
  const curves = cdfCurves(payload);
  if (state.cdf) {
    state.cdf.setData([payload.grid, ...curves.map(curve => curve.y)]);
    return;
  }
  state.cdf = makeChart(document.querySelector("#cdf-chart"), payload.grid, curves, "F(x)");
}

function renderSurvival(payload) {
  const curves = survivalCurves(payload);
  if (state.survival) {
    state.survival.setData([payload.grid, ...curves.map(curve => curve.y)]);
    return;
  }
  state.survival = makeChart(document.querySelector("#survival-chart"), payload.grid, curves, "P(X > x)", true);
}

// bestModel liefert das Modell mit der kleinsten AIC; fehlende AIC zählt als unendlich.
function bestModel(payload) {
  let best = null;
  for (const model of payload.models) {
    if (!best || (model.metrics.aic ?? Infinity) < (best.metrics.aic ?? Infinity)) best = model;
  }
  return best;
}

function renderQQ(payload) {
  const container = document.querySelector("#qq-charts");
  const theme = currentTheme();

  if (state.qq.length === 0) {
    // Das Modell mit der kleinsten AIC ist standardmäßig aufgeklappt.
    const best = bestModel(payload);
    for (const model of payload.models) {
      const section = document.createElement("details");
      const summary = document.createElement("summary");
      const element = document.createElement("div");

      summary.textContent = model.name;
      element.className = "chart";
      section.append(summary, element);
      section.open = model === best;
      container.append(section);
      state.qq.push({ name: model.name, section, element, chart: null });
    }
  }

  payload.models.forEach((model, i) => {
    const entry = state.qq[i];
    entry.section.hidden = state.hidden.has(model.name);

    if (model.qq.x.length === 0) return;

    // Die Referenzlinie y = x zeigt die perfekte Übereinstimmung.
    const curves = [
      { name: "Empirische Quantile", y: model.qq.y, markers: true, color: theme.text },
      { name: "y = x", y: model.qq.x, dash: [6, 4], color: theme.muted },
    ];
    if (entry.chart) {
      entry.chart.setData([model.qq.x, ...curves.map(curve => curve.y)]);
      return;
    }
    entry.chart = makeChart(entry.element, model.qq.x, curves, "Empirisches Quantil");
  });
}

// Cullen-Frey: Familien mit Parent (z. B. Exponential auf Gamma) liegen auf der Kurve ihres Parents
// und werden daher nicht zusätzlich gezeichnet. Die Familienkurven hängen nicht von Klassen oder KDE ab,
// daher wird das Diagramm nur einmal pro Datenstand erzeugt.
const CF_REGION_ALPHA = 0.12;
const CF_DIM_ALPHA = 0.2;

// CF_VIEW ist der Standardausschnitt. Er wird nur erweitert, wenn der empirische Punkt oder die
// Bootstrap-Wolke darüber liegen. Familienkurven außerhalb des Ausschnitts werden abgeschnitten,
// damit extreme Verteilungen (z. B. LogNormal mit Kurtosis 1e10) die Skala nicht zerstören.
const CF_VIEW = { xMax: 4, yMax: 10 };

function cfQuantile(values, q) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
}

// Kurtosis ist für jede Verteilung mindestens 1, daher beginnt die Y-Achse dort.
function cfBounds(empirical) {
  let xMax = CF_VIEW.xMax;
  let yMax = CF_VIEW.yMax;
  if (empirical) {
    xMax = Math.max(xMax, empirical.skew_sq, cfQuantile(empirical.cloud.x, 0.99));
    yMax = Math.max(yMax, empirical.kurtosis, cfQuantile(empirical.cloud.y, 0.99));
  }
  return { xMax: xMax * 1.05, yMin: 1, yMax: yMax * 1.05 };
}

// drawCullenFreyLayer zeichnet Kurven, Flächen, Punkte und die Bootstrap-Wolke direkt auf den uPlot-Canvas,
// weil die Formen verschiedene X-Werte haben und uPlot nur ein gemeinsames X-Array unterstützt.
function drawCullenFreyLayer(u, shapes, colors, empirical) {
  const ctx = u.ctx;
  const theme = currentTheme();
  const pr = window.devicePixelRatio || 1;
  const px = v => u.valToPos(v, "x", true);
  const py = v => u.valToPos(v, "y", true);

  ctx.save();
  ctx.beginPath();
  ctx.rect(u.bbox.left, u.bbox.top, u.bbox.width, u.bbox.height);
  ctx.clip();
  // Die hervorgehobene Familie wird zuletzt gezeichnet, nicht hervorgehobene Formen werden blass dargestellt.
  const focus = state.cfFocus;
  const ordered = [...shapes].sort((a, b) => (a.family === focus) - (b.family === focus));
  for (const shape of ordered) {
    const focused = shape.family === focus;
    const color = colors.get(shape.family);
    const xs = shape.curve.x;
    const ys = shape.curve.y;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = (focused ? 3 : 2) * pr;
    ctx.globalAlpha = focus !== null && !focused ? CF_DIM_ALPHA : 1;

    if (shape.kind === "point") {
      ctx.beginPath();
      ctx.arc(px(xs[0]), py(ys[0]), (focused ? 7 : 5) * pr, 0, 2 * Math.PI);
      ctx.fill();
      continue;
    }

    ctx.beginPath();
    xs.forEach((x, i) => (i === 0 ? ctx.moveTo(px(x), py(ys[i])) : ctx.lineTo(px(x), py(ys[i]))));
    if (shape.kind === "region") {
      ctx.closePath();
      if (focused) {
        ctx.globalAlpha = CF_REGION_ALPHA;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.setLineDash([6 * pr, 4 * pr]);
    } else {
      ctx.setLineDash([]);
    }
    ctx.stroke();
  }

  ctx.globalAlpha = 1;
  if (empirical) {
    ctx.setLineDash([]);
    ctx.fillStyle = theme.cloud;
    const { x, y } = empirical.cloud;
    for (let i = 0; i < x.length; i++) {
      ctx.fillRect(px(x[i]) - pr, py(y[i]) - pr, 2 * pr, 2 * pr);
    }
    ctx.beginPath();
    ctx.fillStyle = theme.text;
    ctx.strokeStyle = theme.surface;
    ctx.lineWidth = 2 * pr;
    ctx.arc(px(empirical.skew_sq), py(empirical.kurtosis), 6 * pr, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

// setCFFocus hebt eine Familie hervor; ein erneuter Klick auf dieselbe Familie hebt die Auswahl auf.
function setCFFocus(family) {
  state.cfFocus = state.cfFocus === family ? null : family;
  const legend = document.querySelector("#cf-legend");
  legend.classList.toggle("has-focus", state.cfFocus !== null);
  for (const button of legend.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.family === state.cfFocus));
  }
  state.cf.redraw();
}

// cfNearest liefert die count Formen, deren Kurve dem empirischen Punkt am nächsten liegt (Abstand im Ausschnitt normiert).
function cfNearest(shapes, empirical, count) {
  if (!empirical) return [];
  const distance = shape => {
    let best = Infinity;
    shape.curve.x.forEach((x, i) => {
      const d = Math.hypot((x - empirical.skew_sq) / CF_VIEW.xMax, (shape.curve.y[i] - empirical.kurtosis) / CF_VIEW.yMax);
      if (d < best) best = d;
    });
    return best;
  };
  return shapes
    .map(shape => ({ family: shape.family, d: distance(shape) }))
    .sort((a, b) => a.d - b.d)
    .slice(0, count)
    .map(entry => entry.family);
}

function renderCullenFreyLegend(drawn, colors, nested, empirical, nearest) {
  const legend = document.querySelector("#cf-legend");
  legend.classList.toggle("has-focus", state.cfFocus !== null);
  legend.replaceChildren(...drawn.map(shape => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.family = shape.family;
    if (shape.parent) button.title = `Spezialfall von ${shape.parent}`;
    button.setAttribute("aria-pressed", String(shape.family === state.cfFocus));
    button.addEventListener("click", () => setCFFocus(shape.family));
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = colors.get(shape.family);
    button.append(swatch, shape.family);
    item.append(button);
    return item;
  }));

  const notes = [];
  if (empirical) {
    notes.push(`Empirischer Punkt: Schiefe² = ${formatNumber(empirical.skew_sq)}, Kurtosis = ${formatNumber(empirical.kurtosis)}`);
    notes.push(`Am nächsten: ${nearest.join(", ")}`);
  } else {
    notes.push("Empirischer Punkt nicht definiert (z. B. konstante Daten)");
  }
  notes.push(...nested.map(shape => `${shape.family} liegt auf der Kurve von ${shape.parent}`));
  document.querySelector("#cf-info").textContent = notes.join(" · ");
}

function renderCullenFrey(payload) {
  const section = document.querySelector("#cf-chart").closest("section");
  section.hidden = !payload.cullen_frey;
  if (!payload.cullen_frey || state.cf) return;

  const cf = payload.cullen_frey;
  const drawn = cf.shapes;
  const nested = cf.shapes.filter(shape => shape.parent);
  const theme = currentTheme();
  const colors = new Map(drawn.map((shape, i) => [shape.family, theme.cf[i % theme.cf.length]]));
  const bounds = cfBounds(cf.empirical);
  const element = document.querySelector("#cf-chart");

  const opts = {
    width: element.clientWidth || 800,
    height: 320,
    scales: {
      x: { time: false, range: [0, bounds.xMax] },
      y: { time: false, range: [bounds.yMin, bounds.yMax] },
    },
    axes: [
      axisOptions("Schiefe²", theme),
      axisOptions("Kurtosis (Pearson, Normal = 3)", theme),
    ],
    series: [{}, { show: false }],
    legend: { show: false },
    hooks: {
      draw: [u => drawCullenFreyLayer(u, drawn, colors, cf.empirical)],
    },
  };

  state.cf = new uPlot(opts, [[0, 1], [0, 1]], element);
  renderCullenFreyLegend(drawn, colors, nested, cf.empirical, cfNearest(cf.shapes, cf.empirical, 3));

  const observer = new ResizeObserver(() => {
    const width = element.clientWidth;
    if (width > 0 && width !== state.cf.width) {
      state.cf.setSize({ width, height: 320 });
    }
  });
  observer.observe(element);
  state.resizeObservers.add(observer);
}

function rebuildCharts() {
  const payload = state.payload;
  if (!payload || !payload.grid) return;

  const openQQ = new Map(state.qq.map(entry => [entry.name, entry.section.open]));

  for (const chart of [state.pdf, state.cdf, state.survival, state.cf]) {
    chart?.destroy();
  }
  for (const entry of state.qq) {
    entry.chart?.destroy();
  }
  for (const observer of state.resizeObservers) {
    observer.disconnect();
  }
  state.resizeObservers.clear();

  state.pdf = null;
  state.cdf = null;
  state.survival = null;
  state.cf = null;
  state.qq = [];
  document.querySelector("#qq-charts").replaceChildren();

  renderPDF(payload);
  renderCDF(payload);
  renderSurvival(payload);
  renderQQ(payload);
  renderCullenFrey(payload);

  for (const entry of state.qq) {
    if (openQQ.has(entry.name)) entry.section.open = openQQ.get(entry.name);
  }
}

// setModelVisible blendet ein Modell in allen Diagrammen ein oder aus, ohne die Diagramme neu zu erzeugen.
function setModelVisible(name, visible) {
  if (visible) {
    state.hidden.delete(name);
  } else {
    state.hidden.add(name);
  }

  for (const chart of [state.pdf, state.cdf, state.survival]) {
    if (!chart) continue;
    const index = chart.series.findIndex(series => series.label === name);
    if (index > 0) chart.setSeries(index, { show: visible });
  }

  for (const entry of state.qq) {
    if (entry.name === name) entry.section.hidden = !visible;
  }

  for (const entry of state.summaryRows) {
    if (entry.name === name) entry.row.hidden = !visible;
  }

  for (const entry of state.zeroRows) {
    if (entry.name === name) entry.row.hidden = !visible;
  }
}

// formatNumber zeigt sechs signifikante Stellen; fehlende (null) Werte erscheinen als Gedankenstrich.
function formatNumber(value) {
  return value === null ? "–" : value.toPrecision(6);
}

// Parameter und Gütemaße ändern sich nicht mit der Klassenanzahl, daher wird die Tabelle nur einmal gefüllt.
function renderSummary(payload) {
  if (state.summaryRows.length > 0) return;

  const body = document.querySelector("#summary-body");
  for (const model of payload.models) {
    const row = document.createElement("tr");
    const params = model.params.map(p => `${p.name} = ${formatNumber(p.value)}`).join(", ");
    const cells = [
      model.name,
      params,
      formatNumber(model.metrics.aic),
      formatNumber(model.metrics.aicc),
      formatNumber(model.metrics.akaike_weight),
      formatNumber(model.metrics.bic),
      formatNumber(model.metrics.ks),
      formatNumber(model.metrics.ad),
      formatNumber(model.metrics.cvm),
      formatNumber(model.metrics.rmse),
      formatNumber(model.metrics.duration_ms),
    ];

    cells.forEach((text, i) => {
      const cell = document.createElement("td");
      cell.textContent = text;
      if (i >= 2) cell.className = "num";
      row.append(cell);
    });
    row.hidden = state.hidden.has(model.name);
    body.append(row);
    state.summaryRows.push({ name: model.name, row });
  }
}

// Die Nullmasse hängt nur von den Modellen ab, daher wird der Abschnitt einmal gefüllt.
// Er erscheint nur, wenn Zero-Inflated-Modelle vorliegen; die Zeile "Empirisch" zeigt den Anteil der Nullen in den Daten.
function renderZeroMass(payload) {
  const zeroModels = payload.models.filter(model => model.zero_mass !== null);
  document.querySelector("#zero-mass-panel").hidden = zeroModels.length === 0;
  if (state.zeroRows.length > 0 || zeroModels.length === 0) return;

  const container = document.querySelector("#zero-mass");
  const rows = [{ name: "Empirisch", share: payload.empirical_zero_share, empirical: true }]
    .concat(zeroModels.map(model => ({ name: model.name, share: model.zero_mass, empirical: false })));

  for (const { name, share, empirical } of rows) {
    const row = document.createElement("div");
    const label = document.createElement("span");
    const track = document.createElement("div");
    const bar = document.createElement("div");
    const value = document.createElement("span");

    row.className = empirical ? "zero-row empirical" : "zero-row";
    label.className = "zero-label";
    track.className = "zero-track";
    bar.className = "zero-bar";
    value.className = "zero-value";

    label.textContent = name;
    bar.style.width = `${(share * 100).toFixed(2)}%`;
    value.textContent = `${(share * 100).toFixed(1)} %`;

    track.append(bar);
    row.append(label, track, value);
    row.hidden = !empirical && state.hidden.has(name);
    container.append(row);
    if (!empirical) state.zeroRows.push({ name, row });
  }
}

function renderDescriptive(payload) {
  if (state.descriptiveBuilt) return;
  state.descriptiveBuilt = true;

  const d = payload.descriptive;
  const rows = [
    ["Mittelwert", formatNumber(d.mean)],
    ["Median", formatNumber(d.median)],
    ["Varianz", formatNumber(d.variance)],
    ["Standardabweichung", formatNumber(d.std_dev)],
    ["Minimum", formatNumber(d.min)],
    ["Q1 (25 %-Quantil)", formatNumber(d.q1)],
    ["Q3 (75 %-Quantil)", formatNumber(d.q3)],
    ["Maximum", formatNumber(d.max)],
    ["Schiefe", formatNumber(d.skewness)],
    ["Kurtosis (Excess)", formatNumber(d.kurtosis)],
    ["Ties (doppelte Werte)", d.ties === null || d.ties === undefined ? "–" : String(d.ties)],
    ["Tie-Rate", formatNumber(d.tie_rate)],
    ["Längster Tie-Run", d.max_tie_run === null || d.max_tie_run === undefined ? "–" : String(d.max_tie_run)],
    ["Max Tie-Rate", formatNumber(d.max_tie_rate)],
    ["Auflösung (Messgitter)", formatNumber(d.resolution)],
    ["Gitter-Levels", d.levels === null || d.levels === undefined ? "–" : String(d.levels)],
    ["Erwartete Ties", formatNumber(d.expected_ties)],
    ["Max. Häufungsfaktor", formatNumber(d.heap_ratio)],
    ["Häufungsstelle", formatNumber(d.heap_value)],
  ];

  const body = document.querySelector("#descriptive-body");
  for (const [label, text] of rows) {
    const row = document.createElement("tr");
    const name = document.createElement("td");
    name.textContent = label;
    const value = document.createElement("td");
    value.textContent = text;
    value.className = "num";
    row.append(name, value);
    body.append(row);
  }
}

function renderModelToggles(payload) {
  if (state.togglesBuilt) return;
  state.togglesBuilt = true;

  // Standardmäßig ist nur das AIC-beste Modell sichtbar; die übrigen lassen sich über die Checkboxen einblenden.
  const best = bestModel(payload);
  for (const model of payload.models) {
    if (model !== best) state.hidden.add(model.name);
  }

  const container = document.querySelector("#model-toggles");
  for (const model of payload.models) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = !state.hidden.has(model.name);
    input.addEventListener("change", () => setModelVisible(model.name, input.checked));
    label.append(input, model.name);
    container.append(label);
  }
}

// Die Klassenanzahl wird vom Server berechnet, daher zeigt das Eingabefeld die tatsächlich verwendete Anzahl.
function renderBinsControls(payload, bins) {
  document.querySelector("#bins-input").value = payload.histogram.edges.length - 1;
  document.querySelector("#bins-info").textContent = bins
    ? "manuell"
    : "automatisch (Freedman-Diaconis)";
}

// Das KDE-Eingabefeld zeigt den Glättungsfaktor; leer bedeutet Silverman-Standard.
// Die Info zeigt die tatsächlich verwendete Bandbreite h und deren Silverman-Referenz.
function renderKDEControls(payload, kde) {
  const input = document.querySelector("#kde-input");
  const info = document.querySelector("#kde-info");
  input.value = kde || "";

  if (payload.kde.bandwidth === null || payload.kde.bandwidth === undefined) {
    info.textContent = "nicht verfügbar";
    return;
  }
  const factor = payload.kde.silverman > 0
    ? payload.kde.bandwidth / payload.kde.silverman
    : null;
  info.textContent = `h = ${formatNumber(payload.kde.bandwidth)}` +
    (factor === null ? "" : ` · Faktor ${factor.toPrecision(3)}`) +
    (kde ? "" : " (Silverman)");
}

function renderSilverman(payload) {
  const target = document.querySelector("#silverman-info");
  const result = payload.silverman_test;
  if (!result) {
    target.textContent = "";
    return;
  }
  target.textContent =
    `Silverman-Test (H₀: höchstens ${result.modes} Modi): ` +
    `hₖ = ${formatNumber(result.critical_bandwidth)}, ` +
    `${formatNumber(result.bandwidth_ratio)} × Referenz, ` +
    `p = ${formatNumber(result.p_value)} (${result.simulations} Bootstrap-Simulationen).`;
}

let latestRequest = 0;

async function update(bins, kde) {
  // Nur die jeweils neueste Anfrage darf das Dashboard aktualisieren.
  const request = ++latestRequest;
  const payload = await loadPayload(bins, kde);
  if (request !== latestRequest) return;

  state.payload = payload;
  state.bins = bins;
  state.kde = kde;

  document.querySelector("#sample-size").textContent = `n = ${payload.sample_size}`;

  if (!payload.grid) {
    document.querySelector("#error").textContent = "Keine Daten zum Darstellen.";
    return;
  }

  renderModelToggles(payload);
  renderSummary(payload);
  renderZeroMass(payload);
  renderDescriptive(payload);
  renderPDF(payload);
  renderCDF(payload);
  renderSurvival(payload);
  renderQQ(payload);
  renderCullenFrey(payload);
  renderBinsControls(payload, bins);
  renderKDEControls(payload, kde);
  renderSilverman(payload);
}

function reportError(error) {
  document.querySelector("#error").textContent = error.message;
  console.error(error);
}

async function main() {
  const binsInput = document.querySelector("#bins-input");
  const kdeInput = document.querySelector("#kde-input");
  const themeSelect = document.querySelector("#theme-select");

  themeSelect.value = themePreference();
  themeSelect.addEventListener("change", () => applyThemePreference(themeSelect.value));

  const colorScheme = window.matchMedia("(prefers-color-scheme: dark)");
  const syncSystemTheme = () => {
    if (themePreference() !== "system") return;
    document.documentElement.dataset.theme = resolvedThemeMode("system");
    rebuildCharts();
  };
  if (colorScheme.addEventListener) {
    colorScheme.addEventListener("change", syncSystemTheme);
  } else {
    colorScheme.addListener(syncSystemTheme);
  }

  binsInput.addEventListener("change", () => {
    const bins = Number(binsInput.value);
    if (!Number.isInteger(bins) || bins < 1 || bins > MAX_BINS) {
      document.querySelector("#error").textContent =
        `Die Klassenanzahl muss zwischen 1 und ${MAX_BINS} liegen.`;
      return;
    }
    document.querySelector("#error").textContent = "";
    update(bins, state.kde).catch(reportError);
  });

  document.querySelector("#bins-auto").addEventListener("click", () => {
    document.querySelector("#error").textContent = "";
    update(null, state.kde).catch(reportError);
  });

  kdeInput.addEventListener("change", () => {
    const raw = kdeInput.value.trim();
    if (raw === "") {
      document.querySelector("#error").textContent = "";
      update(state.bins, null).catch(reportError);
      return;
    }
    const kde = Number(raw);
    if (!Number.isFinite(kde) || kde <= 0 || kde > MAX_KDE_FACTOR) {
      document.querySelector("#error").textContent =
        `Der KDE-Glättungsfaktor muss zwischen 0 und ${MAX_KDE_FACTOR} liegen.`;
      return;
    }
    document.querySelector("#error").textContent = "";
    update(state.bins, kde).catch(reportError);
  });

  document.querySelector("#kde-auto").addEventListener("click", () => {
    document.querySelector("#error").textContent = "";
    update(state.bins, null).catch(reportError);
  });

  try {
    await update(null, null);
  } catch (error) {
    reportError(error);
  }
}

main();
