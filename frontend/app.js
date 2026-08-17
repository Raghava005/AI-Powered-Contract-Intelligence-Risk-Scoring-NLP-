document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function confidenceClass(confidence) {
  if (confidence >= 0.8) return "high";
  if (confidence >= 0.6) return "medium";
  return "low";
}

async function checkHealth() {
  const badge = document.getElementById("health-badge");
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    badge.textContent = "API online";
    badge.className = "health-badge ok";
  } catch {
    badge.textContent = "API unreachable";
    badge.className = "health-badge down";
  }
}
checkHealth();

function setStatus(elementId, message, isError = false) {
  const el = document.getElementById(elementId);
  el.textContent = message;
  el.className = isError ? "status error" : "status";
}

async function parseResponse(response) {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.detail || `Request failed with status ${response.status}`);
  }
  return body;
}

function renderPrediction(containerId, label, confidence, extraFields = {}) {
  const container = document.getElementById(containerId);
  container.classList.remove("hidden");

  const extraRows = Object.entries(extraFields)
    .map(([key, value]) => `<dt>${escapeHtml(key)}</dt><dd>${escapeHtml(String(value))}</dd>`)
    .join("");

  container.innerHTML = `
    <div class="label-row">
      <span class="label">${escapeHtml(label)}</span>
      <span class="confidence-chip ${confidenceClass(confidence)}">${(confidence * 100).toFixed(1)}% confidence</span>
    </div>
    <dl>${extraRows}</dl>
  `;
}

// ---------------------------------------------------
// Upload
// ---------------------------------------------------

document.getElementById("upload-btn").addEventListener("click", async () => {
  const fileInput = document.getElementById("upload-file");
  const file = fileInput.files[0];
  const btn = document.getElementById("upload-btn");

  if (!file) {
    setStatus("upload-status", "Choose a PDF, DOCX, or TXT file first.", true);
    return;
  }

  btn.disabled = true;
  setStatus("upload-status", "Uploading and analyzing...");
  document.getElementById("upload-result").classList.add("hidden");

  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/upload", { method: "POST", body: formData });
    const body = await parseResponse(response);

    setStatus("upload-status", "Done.");
    renderPrediction("upload-result", body.predicted_clause, body.confidence, {
      Filename: body.filename,
      "Contract length": `${body.contract_length} characters`,
    });
  } catch (err) {
    setStatus("upload-status", err.message, true);
  } finally {
    btn.disabled = false;
  }
});

// ---------------------------------------------------
// Predict
// ---------------------------------------------------

document.getElementById("predict-btn").addEventListener("click", async () => {
  const text = document.getElementById("predict-text").value.trim();
  const btn = document.getElementById("predict-btn");

  if (!text) {
    setStatus("predict-status", "Paste some clause text first.", true);
    return;
  }

  btn.disabled = true;
  setStatus("predict-status", "Classifying...");
  document.getElementById("predict-result").classList.add("hidden");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const body = await parseResponse(response);

    setStatus("predict-status", "Done.");
    renderPrediction("predict-result", body.label, body.confidence);
  } catch (err) {
    setStatus("predict-status", err.message, true);
  } finally {
    btn.disabled = false;
  }
});

// ---------------------------------------------------
// Semantic search
// ---------------------------------------------------

document.getElementById("search-btn").addEventListener("click", async () => {
  const query = document.getElementById("search-query").value.trim();
  const btn = document.getElementById("search-btn");
  const resultsEl = document.getElementById("search-results");

  if (!query) {
    setStatus("search-status", "Enter a search query first.", true);
    return;
  }

  btn.disabled = true;
  setStatus("search-status", "Searching...");
  resultsEl.innerHTML = "";

  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const body = await parseResponse(response);

    setStatus("search-status", `${body.results.length} results.`);
    resultsEl.innerHTML = body.results
      .map(
        (r) => `
        <li>
          <div class="result-head">
            <span class="result-label">${escapeHtml(r.label)}</span>
            <span class="result-similarity">similarity ${r.similarity.toFixed(4)}</span>
          </div>
          <div class="result-text">${escapeHtml(r.text)}</div>
        </li>`
      )
      .join("");
  } catch (err) {
    setStatus("search-status", err.message, true);
  } finally {
    btn.disabled = false;
  }
});
