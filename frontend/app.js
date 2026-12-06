"use strict";

const state = {
  historyItems: [],
  historyFilter: "ALL",
  historySearch: "",
  samples: [],
};

const els = {
  navToggle: document.getElementById("navToggle"),
  navLinks: document.getElementById("navLinks"),
  apiStatusPill: document.getElementById("apiStatusPill"),
  apiStatusText: document.getElementById("apiStatusText"),

  heroAccuracy: document.getElementById("heroAccuracy"),
  heroF1: document.getElementById("heroF1"),
  heroDatasetSize: document.getElementById("heroDatasetSize"),
  heroVocabSize: document.getElementById("heroVocabSize"),

  sampleButtons: document.getElementById("sampleButtons"),
  newsInput: document.getElementById("newsInput"),
  wordCount: document.getElementById("wordCount"),
  charCount: document.getElementById("charCount"),
  inputAlert: document.getElementById("inputAlert"),
  inputAlertText: document.getElementById("inputAlertText"),
  clearBtn: document.getElementById("clearBtn"),
  checkBtn: document.getElementById("checkBtn"),
  checkSpinner: document.getElementById("checkSpinner"),
  checkBtnLabel: document.getElementById("checkBtnLabel"),

  resultPlaceholder: document.getElementById("resultPlaceholder"),
  resultContent: document.getElementById("resultContent"),
  verdictBanner: document.getElementById("verdictBanner"),
  verdictIcon: document.getElementById("verdictIcon"),
  verdictLabel: document.getElementById("verdictLabel"),
  confidenceValue: document.getElementById("confidenceValue"),
  probRealPct: document.getElementById("probRealPct"),
  probFakePct: document.getElementById("probFakePct"),
  probRealBar: document.getElementById("probRealBar"),
  probFakeBar: document.getElementById("probFakeBar"),
  explanationText: document.getElementById("explanationText"),
  tokenStats: document.getElementById("tokenStats"),
  signalsList: document.getElementById("signalsList"),

  histTotal: document.getElementById("histTotal"),
  histReal: document.getElementById("histReal"),
  histFake: document.getElementById("histFake"),
  historySearch: document.getElementById("historySearch"),
  clearHistoryBtn: document.getElementById("clearHistoryBtn"),
  historyList: document.getElementById("historyList"),

  aboutTotalRows: document.getElementById("aboutTotalRows"),
  evalDatasetSub: document.getElementById("evalDatasetSub"),
  metricAccuracy: document.getElementById("metricAccuracy"),
  metricPrecision: document.getElementById("metricPrecision"),
  metricRecall: document.getElementById("metricRecall"),
  metricF1: document.getElementById("metricF1"),
  comparisonTableBody: document.getElementById("comparisonTableBody"),
  cmTN: document.getElementById("cmTN"),
  cmFP: document.getElementById("cmFP"),
  cmFN: document.getElementById("cmFN"),
  cmTP: document.getElementById("cmTP"),
};

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function formatPercent(value) {
  return `${(Number(value) * 100).toFixed(2)}%`;
}

function formatDate(isoString) {
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function showInputAlert(message) {
  els.inputAlertText.textContent = message;
  els.inputAlert.classList.remove("hidden");
}

function hideInputAlert() {
  els.inputAlert.classList.add("hidden");
  els.inputAlertText.textContent = "";
}

function updateTextCounters() {
  const raw = els.newsInput.value;
  const trimmed = raw.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  els.wordCount.textContent = `${words} ${words === 1 ? "word" : "words"}`;
  els.charCount.textContent = `${raw.length.toLocaleString()} characters`;
}

function setLoading(isLoading) {
  els.checkBtn.disabled = isLoading;
  els.clearBtn.disabled = isLoading;
  els.checkSpinner.classList.toggle("hidden", !isLoading);
  els.checkBtnLabel.textContent = isLoading ? "Analyzing..." : "Check News";
}

function getVerdictSvg(prediction) {
  if (prediction === "REAL") {
    return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
      <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
      <polyline points="22 4 12 14.01 9 11.01"></polyline>
    </svg>`;
  }
  return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
    <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path>
    <line x1="12" y1="9" x2="12" y2="13"></line>
    <line x1="12" y1="17" x2="12.01" y2="17"></line>
  </svg>`;
}

function renderPrediction(data) {
  const prediction = data.prediction;
  const isReal = prediction === "REAL";
  const probReal = Number(data.probabilities?.REAL ?? 0);
  const probFake = Number(data.probabilities?.FAKE ?? 0);
  const confidence = Number(data.confidence ?? 0);

  els.resultPlaceholder.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  // Re-trigger reveal animation cleanly
  els.resultContent.style.animation = "none";
  void els.resultContent.offsetWidth;
  els.resultContent.style.animation = "";

  els.verdictBanner.classList.remove("is-real", "is-fake");
  els.verdictBanner.classList.add(isReal ? "is-real" : "is-fake");
  els.verdictIcon.innerHTML = getVerdictSvg(prediction);
  els.verdictLabel.textContent = isReal ? "REAL NEWS" : "FAKE NEWS";
  els.confidenceValue.textContent = data.supports_confidence
    ? `${(confidence * 100).toFixed(1)}%`
    : "N/A";

  const realPctStr = `${(probReal * 100).toFixed(1)}%`;
  const fakePctStr = `${(probFake * 100).toFixed(1)}%`;
  els.probRealPct.textContent = realPctStr;
  els.probFakePct.textContent = fakePctStr;

  requestAnimationFrame(() => {
    els.probRealBar.style.width = `${(probReal * 100).toFixed(2)}%`;
    els.probFakeBar.style.width = `${(probFake * 100).toFixed(2)}%`;
  });

  els.explanationText.textContent = data.explanation || "";

  const analysis = data.analysis || {};
  const chips = [];
  if (typeof analysis.raw_word_count === "number") {
    chips.push(`<span class="token-chip">Input Words: ${analysis.raw_word_count}</span>`);
  }
  if (typeof analysis.processed_token_count === "number") {
    chips.push(`<span class="token-chip">Lemmatized Tokens: ${analysis.processed_token_count}</span>`);
  }
  if (typeof analysis.matched_tfidf_features === "number") {
    chips.push(`<span class="token-chip">Matched TF-IDF Features: ${analysis.matched_tfidf_features}</span>`);
  }
  els.tokenStats.innerHTML = chips.join("");

  const signals = Array.isArray(data.top_signals) ? data.top_signals : [];
  if (signals.length === 0) {
    els.signalsList.innerHTML =
      '<span class="signals-hint">No dominant single n-gram weights recorded for this excerpt.</span>';
  } else {
    els.signalsList.innerHTML = signals
      .map((sig) => {
        const leanClass = sig.lean === "REAL" ? "signal-real" : "signal-fake";
        const arrow = sig.lean === "REAL" ? "&uarr;" : "&darr;";
        return `<span class="signal-chip ${leanClass}" title="Pushes prediction toward ${escapeHtml(
          sig.lean
        )} (weight contribution ${sig.impact})">
          ${arrow} ${escapeHtml(sig.term)} <small>(${escapeHtml(sig.lean)})</small>
        </span>`;
      })
      .join("");
  }
}

async function checkNews() {
  hideInputAlert();
  const text = els.newsInput.value.trim();

  if (!text) {
    showInputAlert("Please enter a news headline or full article before clicking Check News.");
    els.newsInput.focus();
    return;
  }

  setLoading(true);
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      showInputAlert(data.error || `Prediction failed with status ${response.status}.`);
      return;
    }

    renderPrediction(data);
    await loadHistory();
  } catch (err) {
    showInputAlert(
      "Unable to reach the Python backend API. Make sure the server is running and try again."
    );
  } finally {
    setLoading(false);
  }
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (res.ok && data.model_loaded) {
      els.apiStatusPill.classList.add("ready");
      els.apiStatusPill.classList.remove("error");
      els.apiStatusText.textContent = "Model Ready";
    } else {
      els.apiStatusPill.classList.add("error");
      els.apiStatusText.textContent = "Model Not Loaded";
    }
  } catch {
    els.apiStatusPill.classList.add("error");
    els.apiStatusText.textContent = "Backend Offline";
  }
}

async function loadMetrics() {
  try {
    const res = await fetch("/api/metrics");
    if (!res.ok) return;
    const data = await res.json();

    const primary = data.primary_model?.metrics;
    const dataset = data.dataset;
    const vectorizer = data.vectorizer;

    if (primary) {
      els.heroAccuracy.textContent = formatPercent(primary.accuracy);
      els.heroF1.textContent = formatPercent(primary.f1_score);
      els.metricAccuracy.textContent = formatPercent(primary.accuracy);
      els.metricPrecision.textContent = formatPercent(primary.precision);
      els.metricRecall.textContent = formatPercent(primary.recall);
      els.metricF1.textContent = formatPercent(primary.f1_score);

      const matrix = primary.confusion_matrix?.matrix;
      if (Array.isArray(matrix) && matrix.length === 2) {
        els.cmTN.textContent = matrix[0][0];
        els.cmFP.textContent = matrix[0][1];
        els.cmFN.textContent = matrix[1][0];
        els.cmTP.textContent = matrix[1][1];
      }
    }

    if (dataset) {
      els.heroDatasetSize.textContent = `${dataset.total_samples.toLocaleString()} articles`;
      els.aboutTotalRows.textContent = dataset.total_samples.toLocaleString();
      els.evalDatasetSub.textContent = `Evaluated on ${dataset.test_samples.toLocaleString()} held-out test articles (${dataset.class_distribution.REAL.toLocaleString()} REAL, ${dataset.class_distribution.FAKE.toLocaleString()} FAKE total).`;
    }

    if (vectorizer) {
      els.heroVocabSize.textContent = `${vectorizer.vocabulary_size.toLocaleString()} terms`;
    }

    if (Array.isArray(data.comparison_models)) {
      els.comparisonTableBody.innerHTML = data.comparison_models
        .map(
          (item) => `<tr>
            <td><strong>${escapeHtml(item.name)}</strong></td>
            <td>${formatPercent(item.metrics.accuracy)}</td>
            <td>${formatPercent(item.metrics.precision)}</td>
            <td>${formatPercent(item.metrics.recall)}</td>
            <td>${formatPercent(item.metrics.f1_score)}</td>
          </tr>`
        )
        .join("");
    }

    if (Array.isArray(data.held_out_samples)) {
      state.samples = data.held_out_samples;
      els.sampleButtons.innerHTML = state.samples
        .map(
          (_sample, idx) =>
            `<button type="button" class="sample-btn" data-sample-index="${idx}">Test Sample ${
              idx + 1
            }</button>`
        )
        .join("");
    }
  } catch (err) {
    console.error("Failed to load model metrics:", err);
  }
}

function renderHistory() {
  const query = state.historySearch.trim().toLowerCase();
  const filtered = state.historyItems.filter((item) => {
    const matchesFilter =
      state.historyFilter === "ALL" || item.prediction === state.historyFilter;
    const matchesSearch =
      !query ||
      item.snippet.toLowerCase().includes(query) ||
      item.full_text.toLowerCase().includes(query);
    return matchesFilter && matchesSearch;
  });

  if (filtered.length === 0) {
    els.historyList.innerHTML = `<div class="history-empty">${
      state.historyItems.length === 0
        ? "No news articles checked yet. Run an analysis above!"
        : "No matching history entries found for your current filter."
    }</div>`;
    return;
  }

  els.historyList.innerHTML = filtered
    .map((item) => {
      const verdictClass = item.prediction === "REAL" ? "real" : "fake";
      return `<div class="history-item" data-id="${item.id}">
        <div class="history-main">
          <div class="history-meta">
            <span class="badge-verdict ${verdictClass}">${escapeHtml(item.prediction)}</span>
            <span class="history-conf">${(Number(item.confidence) * 100).toFixed(1)}% confidence</span>
            <span class="history-time">${escapeHtml(formatDate(item.created_at))} &bull; ${
        item.word_count
      } words</span>
          </div>
          <p class="history-snippet" title="${escapeHtml(item.snippet)}">${escapeHtml(
        item.snippet
      )}</p>
        </div>
        <div class="history-actions">
          <button type="button" class="btn-mini" data-action="inspect" data-id="${
            item.id
          }">Load</button>
          <button type="button" class="btn-mini btn-mini-del" data-action="delete" data-id="${
            item.id
          }">Delete</button>
        </div>
      </div>`;
    })
    .join("");
}

async function loadHistory() {
  try {
    const res = await fetch("/api/history?limit=100");
    if (!res.ok) return;
    const data = await res.json();

    state.historyItems = Array.isArray(data.items) ? data.items : [];
    const summary = data.summary || { total: 0, real: 0, fake: 0 };
    els.histTotal.textContent = summary.total;
    els.histReal.textContent = summary.real;
    els.histFake.textContent = summary.fake;

    els.clearHistoryBtn.disabled = state.historyItems.length === 0;
    renderHistory();
  } catch (err) {
    console.error("Failed to load history:", err);
  }
}

async function deleteHistoryEntry(id) {
  try {
    const res = await fetch(`/api/history/${id}`, { method: "DELETE" });
    if (res.ok) {
      await loadHistory();
    }
  } catch (err) {
    console.error("Failed to delete history entry:", err);
  }
}

async function clearAllHistory() {
  if (state.historyItems.length === 0) return;
  try {
    const res = await fetch("/api/history", { method: "DELETE" });
    if (res.ok) {
      await loadHistory();
    }
  } catch (err) {
    console.error("Failed to clear history:", err);
  }
}

function setupEventListeners() {
  els.newsInput.addEventListener("input", () => {
    updateTextCounters();
    if (els.newsInput.value.trim()) {
      hideInputAlert();
    }
  });

  els.clearBtn.addEventListener("click", () => {
    els.newsInput.value = "";
    updateTextCounters();
    hideInputAlert();
    els.newsInput.focus();
  });

  els.checkBtn.addEventListener("click", checkNews);

  els.newsInput.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      checkNews();
    }
  });

  els.sampleButtons.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-sample-index]");
    if (!btn) return;
    const idx = Number(btn.dataset.sampleIndex);
    const sample = state.samples[idx];
    if (!sample) return;

    els.newsInput.value = sample.content;
    updateTextCounters();
    hideInputAlert();
    els.newsInput.focus();
  });

  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.historyFilter = btn.dataset.filter || "ALL";
      renderHistory();
    });
  });

  els.historySearch.addEventListener("input", (event) => {
    state.historySearch = event.target.value;
    renderHistory();
  });

  els.clearHistoryBtn.addEventListener("click", clearAllHistory);

  els.historyList.addEventListener("click", (event) => {
    const btn = event.target.closest("[data-action]");
    if (!btn) return;
    const id = Number(btn.dataset.id);
    const action = btn.dataset.action;

    if (action === "delete") {
      deleteHistoryEntry(id);
      return;
    }

    if (action === "inspect") {
      const record = state.historyItems.find((item) => item.id === id);
      if (!record) return;
      els.newsInput.value = record.full_text;
      updateTextCounters();
      hideInputAlert();
      renderPrediction({
        prediction: record.prediction,
        confidence: record.confidence,
        probabilities: { REAL: record.prob_real, FAKE: record.prob_fake },
        supports_confidence: true,
        explanation:
          "Loaded from your detection history. Click Check News to re-run live inference.",
        analysis: { raw_word_count: record.word_count },
        top_signals: record.signals || [],
      });
      document.getElementById("analyzer").scrollIntoView({ behavior: "smooth" });
    }
  });

  // Mobile menu toggle
  els.navToggle.addEventListener("click", () => {
    const isOpen = els.navLinks.classList.toggle("open");
    els.navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  document.querySelectorAll(".nav-link").forEach((link) => {
    link.addEventListener("click", () => {
      document.querySelectorAll(".nav-link").forEach((l) => l.classList.remove("active"));
      link.classList.add("active");
      els.navLinks.classList.remove("open");
      els.navToggle.setAttribute("aria-expanded", "false");
    });
  });
}

document.addEventListener("DOMContentLoaded", async () => {
  updateTextCounters();
  setupEventListeners();
  await Promise.all([loadHealth(), loadMetrics(), loadHistory()]);
});
