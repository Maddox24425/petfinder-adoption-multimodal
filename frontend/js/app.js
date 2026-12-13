import { API_BASE, api } from "./api.js";

const TIER_NAMES = [
  "0 · Same Day",
  "1 · 1–7 Days",
  "2 · 8–30 Days",
  "3 · 31–90 Days",
  "4 · >100 Days",
];

const state = {
  lookups: { breeds: [], colors: [], states: [] },
  samples: [],
  activeSample: null,
  selectedFile: null,
  previewUrl: null,
  camMode: "side",
  modelInfoLoaded: false,
};

const el = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fillSelect(selectEl, items, includeNone = false) {
  selectEl.innerHTML = "";
  if (includeNone) {
    const opt = document.createElement("option");
    opt.value = "0";
    opt.textContent = "None";
    selectEl.appendChild(opt);
  }
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = String(item.id);
    opt.textContent = item.name;
    selectEl.appendChild(opt);
  }
}

function populateBreeds(speciesType) {
  const filtered = state.lookups.breeds.filter((b) => Number(b.type) === Number(speciesType));
  fillSelect(el("breed1Select"), filtered, false);
  fillSelect(el("breed2Select"), filtered, true);
  const mixed = filtered.find((b) => b.name.toLowerCase().includes("mixed"));
  if (mixed) el("breed1Select").value = String(mixed.id);
}

function updateDescCounter() {
  const text = el("descriptionInput").value.trim();
  const words = text ? text.split(/\s+/).length : 0;
  el("descCount").textContent = `${words} word${words === 1 ? "" : "s"}`;
}

function setSelectedPhoto(file, hintText = "Vision branch active + Grad-CAM ready") {
  state.selectedFile = file;
  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = null;
  }

  if (!file) {
    el("imageInput").value = "";
    el("previewWrap").classList.add("hidden");
    el("uploadPrompt").classList.remove("hidden");
    return;
  }

  state.previewUrl = URL.createObjectURL(file);
  el("previewImg").src = state.previewUrl;
  el("previewName").textContent = file.name;
  el("previewHint").textContent = hintText;
  el("uploadPrompt").classList.add("hidden");
  el("previewWrap").classList.remove("hidden");
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });

  if (tabName === "insights" && !state.modelInfoLoaded) {
    loadModelInsights();
  }
  if (tabName === "history") {
    loadHistory();
  }
}

function setCamMode(mode) {
  state.camMode = mode;
  document.querySelectorAll("[data-cam-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.camMode === mode);
  });
  el("camSideGrid").classList.toggle("hidden", mode !== "side");
  el("camBlendWrap").classList.toggle("hidden", mode !== "blend");
}

function renderSampleCards(samples) {
  const container = el("sampleCards");
  if (!samples.length) {
    container.innerHTML = `<div class="muted small">No curated samples available.</div>`;
    return;
  }
  container.innerHTML = "";
  for (const sample of samples) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-card";
    btn.dataset.sampleId = sample.id;
    btn.innerHTML = `
      <img src="${API_BASE}${sample.image_url}" alt="${escapeHtml(sample.title)}" loading="lazy" />
      <div class="sample-meta">
        <strong>${escapeHtml(sample.title)}</strong>
        <span>${escapeHtml(sample.subtitle)}</span>
        <span>True: ${escapeHtml(TIER_NAMES[sample.true_tier])}</span>
      </div>
    `;
    btn.addEventListener("click", () => applySample(sample, btn));
    container.appendChild(btn);
  }
}

async function applySample(sample, cardEl) {
  document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
  cardEl.classList.add("active");
  state.activeSample = sample;

  const form = el("predictForm");
  el("speciesSelect").value = String(sample.payload.Type);
  populateBreeds(sample.payload.Type);

  for (const [key, val] of Object.entries(sample.payload)) {
    const field = form.elements.namedItem(key);
    if (field && key !== "Type") {
      field.value = String(val);
    }
  }
  updateDescCounter();

  try {
    const file = await api.fetchImageFile(sample.image_url, `${sample.id}.jpg`);
    setSelectedPhoto(file, `Held-out test photo (${sample.pet_id}) · Vision + Grad-CAM active`);
  } catch (err) {
    setSelectedPhoto(null);
  }

  if (el("autoRunSample").checked) {
    await runPrediction();
  }
}

function renderPrediction(data) {
  el("errorBox").classList.add("hidden");
  el("emptyState").classList.add("hidden");
  el("resultStack").classList.remove("hidden");

  const badge = el("tierBadge");
  badge.textContent = `Tier ${data.predicted_tier}`;
  badge.className = `tier-badge tier-${data.predicted_tier}`;
  el("tierLabel").textContent = data.predicted_label;
  el("latencyTag").textContent = `${data.latency_ms} ms · ${data.uncertainty.mc_passes} MC passes`;

  const truthEl = el("sampleTruthBadge");
  if (state.activeSample) {
    const matched = Number(state.activeSample.true_tier) === Number(data.predicted_tier);
    truthEl.textContent = `Held-Out Ground Truth: ${TIER_NAMES[state.activeSample.true_tier]} ${matched ? "· Exact Match ✓" : ""}`;
    truthEl.classList.remove("hidden");
  } else {
    truthEl.classList.add("hidden");
  }

  // Ordinal gauge (0 to 4 scale)
  const score = Number(data.expected_score);
  const [ciLow, ciHigh] = data.confidence_interval_95.map(Number);
  const toPct = (v) => Math.max(0, Math.min(100, (v / 4.0) * 100));
  const leftPct = toPct(ciLow);
  const widthPct = Math.max(2, toPct(ciHigh) - leftPct);

  el("expectedScoreText").textContent = `${score.toFixed(2)} / 4.00`;
  el("gaugeCi").style.left = `${leftPct}%`;
  el("gaugeCi").style.width = `${widthPct}%`;
  el("gaugeDot").style.left = `${toPct(score)}%`;

  el("entropyVal").textContent = data.uncertainty.predictive_entropy.toFixed(3);
  el("entropyThresholdSub").textContent = `Review cutoff: ${data.uncertainty.entropy_threshold.toFixed(2)}`;
  el("epistemicMi").textContent = data.uncertainty.epistemic_mi.toFixed(4);
  el("scoreStd").textContent = data.uncertainty.score_std.toFixed(3);
  el("ciRangeText").textContent = `95% CI [${ciLow.toFixed(2)}, ${ciHigh.toFixed(2)}]`;

  const banner = el("reviewBanner");
  banner.textContent = data.uncertainty.review_recommendation;
  banner.className = `review-banner ${data.uncertainty.low_confidence_flag ? "warn" : "ok"}`;

  const bars = el("probBars");
  bars.innerHTML = "";
  for (let i = 0; i < 5; i++) {
    const p = Number(data.class_probabilities[String(i)] || 0);
    const pct = (p * 100).toFixed(1);
    const row = document.createElement("div");
    row.className = `prob-row ${i === data.predicted_tier ? "top-tier" : ""}`;
    row.innerHTML = `
      <span>${TIER_NAMES[i]}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
      <strong>${pct}%</strong>
    `;
    bars.appendChild(row);
  }

  // Grad-CAM section
  const hasCam = Boolean(data.has_image && data.gradcam_overlay_base64 && state.previewUrl);
  if (hasCam) {
    el("camOriginal").src = state.previewUrl;
    el("camOverlay").src = `data:image/png;base64,${data.gradcam_overlay_base64}`;
    el("camBlendBase").src = state.previewUrl;
    el("camBlendHeat").src = data.gradcam_heatmap_base64
      ? `data:image/png;base64,${data.gradcam_heatmap_base64}`
      : `data:image/png;base64,${data.gradcam_overlay_base64}`;
    el("camModeSwitch").classList.remove("hidden");
    el("noImageMsg").classList.add("hidden");
    setCamMode(state.camMode);
  } else {
    el("camModeSwitch").classList.add("hidden");
    el("camSideGrid").classList.add("hidden");
    el("camBlendWrap").classList.add("hidden");
    el("noImageMsg").classList.remove("hidden");
  }
}

async function runPrediction() {
  const btn = el("submitBtn");
  btn.disabled = true;
  btn.textContent = "Running 40 MC Passes…";
  el("errorBox").classList.add("hidden");

  try {
    const form = el("predictForm");
    const formData = new FormData(form);
    formData.set("include_gradcam", el("gradcamToggle").checked ? "true" : "false");

    formData.delete("image");
    if (state.selectedFile) {
      formData.append("image", state.selectedFile, state.selectedFile.name);
    }

    const body = await api.predict(formData);
    renderPrediction(body);
    loadHistory();
  } catch (err) {
    el("errorBox").textContent = err.message;
    el("errorBox").classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict Adoption Speed";
  }
}

async function loadModelInsights() {
  try {
    const info = await api.getModelInfo();
    state.modelInfoLoaded = true;

    const sp = info.selective_prediction || {};
    if (sp.full_test_qwk != null) el("kpiTestQwk").textContent = Number(sp.full_test_qwk).toFixed(4);
    if (sp.confident_85_qwk != null && sp.flagged_15_qwk != null) {
      el("kpiSelective").textContent = `${Number(sp.confident_85_qwk).toFixed(4)} vs ${Number(sp.flagged_15_qwk).toFixed(4)}`;
    }
    if (sp.coral_mean_roc_auc != null) el("kpiRocAuc").textContent = Number(sp.coral_mean_roc_auc).toFixed(3);

    const tbody = el("ablationTable").querySelector("tbody");
    tbody.innerHTML = "";
    for (const row of info.ablation_table || []) {
      const isBest = String(row.model).toLowerCase().includes("multimodal");
      const tr = document.createElement("tr");
      if (isBest) tr.className = "highlight-row";
      tr.innerHTML = `
        <td>${escapeHtml(row.model)}</td>
        <td>${Number(row.val_qwk).toFixed(4)}</td>
        <td>${Number(row.test_qwk).toFixed(4)}</td>
        <td>${Number(row.test_macro_f1).toFixed(4)}</td>
        <td>${Number(row.test_accuracy).toFixed(4)}</td>
      `;
      tbody.appendChild(tr);
    }

    const specs = el("modelSpecs");
    const hp = info.best_hyperparameters || {};
    const specItems = [
      ["Vision Backbone", info.backbone],
      ["Ordinal Loss Head", info.target_mode.toUpperCase() + " (Monotonic)"],
      ["MC Dropout Passes", `${info.mc_passes} vectorized passes`],
      ["Entropy Cutoff (85%)", String(info.entropy_threshold)],
      ["Optimized Thresholds", (info.thresholds || []).map((t) => Number(t).toFixed(2)).join(" / ")],
      ["Fusion / Tabular Units", `${hp.fusion_units ?? 128} / ${hp.tabular_units ?? 128}`],
      ["Dropout / MC Dropout", `${hp.dropout_rate ?? 0.45} / ${hp.mc_dropout_rate ?? 0.4}`],
    ];
    specs.innerHTML = specItems
      .map(([k, v]) => `<div class="spec-row"><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
      .join("");

    const plotsGrid = el("plotsGrid");
    plotsGrid.innerHTML = "";
    for (const plot of info.plots || []) {
      const card = document.createElement("div");
      card.className = "plot-card";
      card.innerHTML = `
        <img src="${API_BASE}${plot.url}" alt="${escapeHtml(plot.title)}" loading="lazy" />
        <div class="plot-card-meta">
          <strong>${escapeHtml(plot.title)}</strong>
          <span class="cat-pill">${escapeHtml(plot.category)}</span>
        </div>
      `;
      card.addEventListener("click", () => {
        el("lightboxTitle").textContent = plot.title;
        el("lightboxImg").src = `${API_BASE}${plot.url}`;
        el("plotLightbox").classList.remove("hidden");
      });
      plotsGrid.appendChild(card);
    }
  } catch (err) {
    el("plotsGrid").innerHTML = `<p class="muted small">Unable to load model insights: ${escapeHtml(err.message)}</p>`;
  }
}

async function loadHistory() {
  try {
    const data = await api.getHistory(30);
    el("historyCountBadge").textContent = String(data.count);
    el("historyBackendLabel").textContent = data.backend;

    const tbody = el("historyTable").querySelector("tbody");
    if (!data.items.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="muted center">No predictions recorded yet. Run a prediction in the Live Predictor tab.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.items
      .map(
        (item) => `
        <tr>
          <td>${escapeHtml(item.created_at.replace("T", " ").replace("Z", ""))}</td>
          <td><strong>${escapeHtml(item.species)}</strong> · ${Math.round(item.age_months)}m · ${escapeHtml(item.breed_name)}</td>
          <td><span class="pill ${item.has_image ? "ok" : "neutral"}">${item.has_image ? "Photo" : "No Photo"}</span></td>
          <td><span class="tier-badge tier-${item.predicted_tier}">Tier ${item.predicted_tier}</span></td>
          <td>${Number(item.expected_score).toFixed(2)}</td>
          <td>${Number(item.predictive_entropy).toFixed(3)}</td>
          <td><span class="pill ${item.low_confidence_flag ? "warn" : "ok"}">${item.low_confidence_flag ? "Flagged Review" : "Confident"}</span></td>
          <td>${Number(item.latency_ms).toFixed(0)} ms</td>
        </tr>`
      )
      .join("");
  } catch {
    // Keep silent if history endpoint is temporarily unreachable.
  }
}

function wireEvents() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll("[data-cam-mode]").forEach((btn) => {
    btn.addEventListener("click", () => setCamMode(btn.dataset.camMode));
  });

  el("camOpacitySlider").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    el("camOpacityVal").textContent = `${val}%`;
    el("camBlendHeat").style.opacity = String(val / 100);
  });

  el("speciesSelect").addEventListener("change", (e) => {
    state.activeSample = null;
    populateBreeds(e.target.value);
  });

  el("descriptionInput").addEventListener("input", updateDescCounter);

  el("imageInput").addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) setSelectedPhoto(file);
  });

  const dropZone = el("dropZone");
  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      setSelectedPhoto(file);
    }
  });

  el("clearPhoto").addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    setSelectedPhoto(null);
  });

  el("resetFormBtn").addEventListener("click", () => {
    state.activeSample = null;
    document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
    el("predictForm").reset();
    populateBreeds(el("speciesSelect").value);
    setSelectedPhoto(null);
    updateDescCounter();
  });

  el("predictForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runPrediction();
  });

  el("refreshHistoryBtn").addEventListener("click", loadHistory);
  el("clearHistoryBtn").addEventListener("click", async () => {
    await api.clearHistory();
    await loadHistory();
  });

  el("closeLightbox").addEventListener("click", () => el("plotLightbox").classList.add("hidden"));
  el("plotLightbox").addEventListener("click", (e) => {
    if (e.target === el("plotLightbox")) el("plotLightbox").classList.add("hidden");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") el("plotLightbox").classList.add("hidden");
  });
}

async function init() {
  wireEvents();
  updateDescCounter();

  try {
    const [health, lookups, samples] = await Promise.all([
      api.getHealth(),
      api.getLookups(),
      api.getSamples(),
    ]);

    const chip = el("healthChip");
    if (health.model_loaded) {
      chip.textContent = `Model Ready · ${health.target_mode.toUpperCase()} · TF ${health.tensorflow_version}`;
    } else {
      chip.textContent = "ML Service Online · Model Missing";
      chip.classList.add("warn");
    }

    state.lookups = lookups;
    state.samples = samples;

    populateBreeds(el("speciesSelect").value);
    fillSelect(el("color1Select"), lookups.colors, false);
    fillSelect(el("color2Select"), lookups.colors, true);
    fillSelect(el("stateSelect"), lookups.states, false);
    const selangor = lookups.states.find((s) => s.name === "Selangor");
    if (selangor) el("stateSelect").value = String(selangor.id);

    renderSampleCards(samples);
    loadHistory();
  } catch (err) {
    const chip = el("healthChip");
    chip.textContent = "ML Service Unreachable";
    chip.classList.add("warn");
  }
}

init();
