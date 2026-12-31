/* Loom Fault Classifier — Dashboard Client Logic */

const state = {
  totalAnalyzed: 0,
  normalCount: 0,
  faultCount: 0,
  history: [],
  csvText: "",
  charts: {
    waveform: null,
    spectrum: null,
    prob: null,
    rms: null,
  },
};

const TIME_DOMAIN_SET = new Set([
  "mean",
  "std",
  "rms",
  "peak_amplitude",
  "peak_to_peak",
  "kurtosis",
  "skewness",
  "crest_factor",
  "zero_crossing_rate",
]);

function initCharts() {
  const baseGrid = { color: "rgba(148, 163, 184, 0.14)" };
  const baseTick = { color: "#94a3b8", font: { size: 11 } };

  state.charts.waveform = new Chart(document.getElementById("waveform-chart"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "Vibration Amplitude",
          data: [],
          borderColor: "#38bdf8",
          borderWidth: 1.6,
          pointRadius: 0,
          tension: 0.15,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 250 },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: baseTick, grid: baseGrid, title: { display: true, text: "Sample Index", color: "#94a3b8" } },
        y: { ticks: baseTick, grid: baseGrid, title: { display: true, text: "Amplitude", color: "#94a3b8" } },
      },
    },
  });

  state.charts.spectrum = new Chart(document.getElementById("spectrum-chart"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        {
          label: "FFT Magnitude",
          data: [],
          borderColor: "#34d399",
          backgroundColor: "rgba(52, 211, 153, 0.16)",
          borderWidth: 1.8,
          fill: true,
          pointRadius: 0,
          tension: 0.12,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 250 },
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: baseTick, grid: baseGrid, title: { display: true, text: "Frequency (Hz)", color: "#94a3b8" } },
        y: { ticks: baseTick, grid: baseGrid, title: { display: true, text: "Magnitude", color: "#94a3b8" } },
      },
    },
  });

  state.charts.prob = new Chart(document.getElementById("prob-chart"), {
    type: "bar",
    data: {
      labels: ["Normal", "Bearing Fault", "Imbalance", "Misalignment"],
      datasets: [
        {
          label: "Probability (%)",
          data: [0, 0, 0, 0],
          backgroundColor: ["#34d399", "#f87171", "#f59e0b", "#38bdf8"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { min: 0, max: 100, ticks: baseTick, grid: baseGrid },
        y: { ticks: baseTick, grid: { display: false } },
      },
    },
  });

  state.charts.rms = new Chart(document.getElementById("rms-chart"), {
    type: "bar",
    data: {
      labels: ["RMS", "Std Dev", "Peak Amp", "Crest Factor", "Kurtosis"],
      datasets: [
        {
          label: "Feature Value",
          data: [0, 0, 0, 0, 0],
          backgroundColor: ["#38bdf8", "#818cf8", "#f59e0b", "#f87171", "#34d399"],
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: baseTick, grid: { display: false } },
        y: { ticks: baseTick, grid: baseGrid },
      },
    },
  });
}

function generatePresetSignal(condition, nSamples = 256, fs = 1000) {
  const arr = [];
  const shaft = 29.0 + (Math.random() * 4 - 2);
  const phase = Math.random() * Math.PI * 2;

  for (let i = 0; i < nSamples; i++) {
    const t = i / fs;
    let val =
      0.55 * Math.sin(2 * Math.PI * shaft * t + phase) +
      0.14 * Math.sin(2 * Math.PI * 2 * shaft * t + phase + 0.4) +
      gaussianNoise() * 0.2;

    if (condition === "Bearing Fault") {
      const period = 52;
      const dist = i % period;
      if (dist < 16) {
        val += 2.0 * Math.exp(-dist * 0.24) * Math.sin(2 * Math.PI * 315 * t);
      }
      val += gaussianNoise() * 0.08;
    } else if (condition === "Imbalance") {
      val += 1.45 * Math.sin(2 * Math.PI * shaft * t + phase);
      val += 0.1 * Math.sin(2 * Math.PI * 0.5 * shaft * t + phase);
    } else if (condition === "Misalignment") {
      val += 1.15 * Math.sin(2 * Math.PI * 2 * shaft * t + 2 * phase);
      val += 0.58 * Math.sin(2 * Math.PI * 3 * shaft * t + 0.6);
      val += 0.18 * Math.max(0, Math.sin(2 * Math.PI * shaft * t + phase));
    }
    arr.push(Number(val.toFixed(4)));
  }
  return arr;
}

function gaussianNoise() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function parseSamples(rawText) {
  const tokens = rawText
    .trim()
    .split(/[\s,;]+/)
    .filter(Boolean);
  if (tokens.length === 0) {
    throw new Error("Please enter vibration samples or click a preset button.");
  }
  const nums = tokens.map((tok) => Number(tok));
  if (nums.some((n) => !Number.isFinite(n))) {
    throw new Error("All vibration samples must be finite numbers.");
  }
  if (nums.length < 16) {
    throw new Error("Please provide at least 16 numeric vibration samples.");
  }
  return nums;
}

async function checkApiHealth() {
  const pill = document.getElementById("api-status");
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      pill.className = "api-pill api-ok";
      pill.innerHTML = `<span class="dot"></span><span>API Online (${data.feature_count} feats)</span>`;
    } else {
      pill.className = "api-pill api-error";
      pill.innerHTML = `<span class="dot"></span><span>Model Missing</span>`;
    }
  } catch {
    pill.className = "api-pill api-error";
    pill.innerHTML = `<span class="dot"></span><span>API Offline</span>`;
  }
}

function updateKPIs(latestClass, latestConf) {
  document.getElementById("kpi-total").textContent = String(state.totalAnalyzed);
  document.getElementById("kpi-normal").textContent = String(state.normalCount);
  document.getElementById("kpi-faults").textContent = String(state.faultCount);
  if (latestClass) {
    const el = document.getElementById("kpi-latest");
    el.textContent = latestClass;
    el.className =
      "kpi-value kpi-state " +
      (latestClass === "Normal"
        ? "text-ok"
        : latestClass === "Bearing Fault"
        ? "text-danger"
        : "text-warn");
  }
  if (typeof latestConf === "number") {
    document.getElementById("kpi-confidence").textContent = `${(latestConf * 100).toFixed(1)}%`;
  }
}

function renderHistory() {
  const tbody = document.getElementById("history-tbody");
  if (state.history.length === 0) {
    tbody.innerHTML = `<tr><td colspan="5" class="muted-cell">No predictions recorded in this session.</td></tr>`;
    return;
  }
  tbody.innerHTML = state.history
    .slice(0, 20)
    .map(
      (item) => `
      <tr>
        <td>${item.time}</td>
        <td>${item.source}</td>
        <td><strong>${item.prediction}</strong></td>
        <td>${(item.confidence * 100).toFixed(1)}%</td>
        <td>${item.rms.toFixed(4)}</td>
      </tr>`
    )
    .join("");
}

function renderPrediction(data, rawSamples, sourceLabel = "Single") {
  const pred = data.predicted_class;
  const conf = data.confidence;

  document.getElementById("pred-class").textContent = pred;
  document.getElementById("pred-headline").textContent = data.recommendation.headline;
  document.getElementById("pred-conf").textContent = `${(conf * 100).toFixed(1)}%`;
  document.getElementById("pred-samples").textContent = `${data.num_samples} samples @ ${data.sampling_rate_hz} Hz`;

  const badge = document.getElementById("severity-badge");
  const sev = data.recommendation.severity;
  badge.className = `badge badge-${sev === "normal" ? "normal" : sev === "high" ? "high" : "medium"}`;
  badge.textContent = sev === "normal" ? "Normal Status" : sev === "high" ? "High Priority Check" : "Inspection Suggested";

  const recList = document.getElementById("rec-list");
  recList.innerHTML = data.recommendation.actions.map((a) => `<li>${a}</li>`).join("");

  // Waveform chart
  state.charts.waveform.data.labels = rawSamples.map((_, idx) => idx);
  state.charts.waveform.data.datasets[0].data = rawSamples;
  state.charts.waveform.update();

  // Spectrum chart
  if (data.spectrum) {
    state.charts.spectrum.data.labels = data.spectrum.frequencies_hz;
    state.charts.spectrum.data.datasets[0].data = data.spectrum.magnitudes;
    state.charts.spectrum.update();
  }

  // Probabilities chart
  const orderedLabels = Object.keys(data.class_probabilities);
  state.charts.prob.data.labels = orderedLabels;
  state.charts.prob.data.datasets[0].data = orderedLabels.map(
    (k) => Number((data.class_probabilities[k] * 100).toFixed(1))
  );
  state.charts.prob.update();

  // RMS / Key features chart
  const f = data.features;
  state.charts.rms.data.datasets[0].data = [
    f.rms,
    f.std,
    f.peak_amplitude,
    f.crest_factor,
    f.kurtosis,
  ];
  state.charts.rms.update();

  // Full features table
  const tbody = document.getElementById("features-tbody");
  tbody.innerHTML = Object.entries(f)
    .map(([name, val]) => {
      const domain = TIME_DOMAIN_SET.has(name) ? "Time" : "FFT Freq";
      return `<tr><td><code>${name}</code></td><td>${Number(val).toFixed(5)}</td><td>${domain}</td></tr>`;
    })
    .join("");

  // Update overview stats and history
  state.totalAnalyzed += 1;
  if (pred === "Normal") state.normalCount += 1;
  else state.faultCount += 1;

  state.history.unshift({
    time: new Date().toLocaleTimeString(),
    source: sourceLabel,
    prediction: pred,
    confidence: conf,
    rms: f.rms,
  });
  updateKPIs(pred, conf);
  renderHistory();
}

async function analyzeCurrentSignal(sourceLabel = "Manual") {
  const errEl = document.getElementById("input-error");
  errEl.hidden = true;

  let samples;
  try {
    samples = parseSamples(document.getElementById("samples-input").value);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
    return;
  }

  const fs = Number(document.getElementById("sampling-rate").value);
  const applyDenoise = document.getElementById("denoise-toggle").checked;
  const btn = document.getElementById("analyze-btn");
  btn.disabled = true;
  btn.textContent = "Analyzing...";

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        samples,
        sampling_rate_hz: fs,
        include_fft: true,
        apply_denoise: applyDenoise,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "API prediction failed.");
    }
    renderPrediction(data, samples, sourceLabel);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.hidden = false;
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Signal";
  }
}

async function handleBatchUpload() {
  if (!state.csvText) return;
  const statusEl = document.getElementById("csv-status");
  const tbody = document.getElementById("batch-tbody");
  const btn = document.getElementById("upload-btn");

  btn.disabled = true;
  statusEl.textContent = "Validating and classifying CSV segments...";

  try {
    const res = await fetch("/api/predict-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csv_text: state.csvText, max_segments: 25 }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "CSV validation failed.");
    }

    const prep = data.preprocessing;
    statusEl.textContent =
      `Analyzed ${data.analyzed_segments}/${data.total_segments_in_csv} segments ` +
      `(${prep.final_rows} clean rows, ${prep.missing_values_handled} missing handled, ` +
      `${prep.duplicates_removed} dupes removed).`;

    tbody.innerHTML = data.results
      .map((r) => {
        if (r.error) {
          return `<tr><td>${r.segment_id}</td><td>${r.actual_state || "—"}</td><td colspan="3" class="text-danger">${r.error}</td></tr>`;
        }
        state.totalAnalyzed += 1;
        if (r.predicted_class === "Normal") state.normalCount += 1;
        else state.faultCount += 1;
        state.history.unshift({
          time: new Date().toLocaleTimeString(),
          source: `CSV:${r.segment_id}`,
          prediction: r.predicted_class,
          confidence: r.confidence,
          rms: r.rms,
        });
        return `
          <tr>
            <td><code>${r.segment_id}</code></td>
            <td>${r.actual_state || "—"}</td>
            <td><strong>${r.predicted_class}</strong></td>
            <td>${(r.confidence * 100).toFixed(1)}%</td>
            <td>${r.rms.toFixed(4)}</td>
          </tr>`;
      })
      .join("");

    const lastValid = data.results.find((r) => !r.error);
    if (lastValid) {
      updateKPIs(lastValid.predicted_class, lastValid.confidence);
      renderHistory();
    }
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initCharts();
  checkApiHealth();

  document.querySelectorAll(".btn-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = btn.dataset.preset;
      const samples = generatePresetSignal(preset);
      document.getElementById("samples-input").value = samples.join(", ");
      analyzeCurrentSignal(`Preset:${preset}`);
    });
  });

  document.getElementById("analyze-btn").addEventListener("click", () => analyzeCurrentSignal("Manual"));

  document.getElementById("csv-file").addEventListener("change", (ev) => {
    const file = ev.target.files[0];
    const btn = document.getElementById("upload-btn");
    const statusEl = document.getElementById("csv-status");
    if (!file) {
      state.csvText = "";
      btn.disabled = true;
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.csvText = String(reader.result || "");
      btn.disabled = !state.csvText.trim();
      statusEl.textContent = `Loaded "${file.name}" (${(file.size / 1024).toFixed(1)} KB). Ready to validate & classify.`;
    };
    reader.readAsText(file);
  });

  document.getElementById("upload-btn").addEventListener("click", handleBatchUpload);

  document.getElementById("clear-history-btn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
  });

  // Load an initial Normal demonstration signal automatically
  const initialSamples = generatePresetSignal("Bearing Fault");
  document.getElementById("samples-input").value = initialSamples.join(", ");
  analyzeCurrentSignal("Demo:Bearing Fault");
});
