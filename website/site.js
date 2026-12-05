const byId = (id) => document.getElementById(id);
const input = byId("image-input");
const submit = byId("submit");
const remove = byId("remove");
const status = byId("analysis-status");
const dropArea = document.querySelector(".upload-grid");
const demoLoad = byId("demo-load");
const classNames = {
  nv: "Melanocytic nevi",
  mel: "Melanoma",
  bkl: "Benign keratosis-like lesions",
  bcc: "Basal cell carcinoma",
  akiec: "Actinic keratoses and intraepithelial carcinoma",
  vasc: "Vascular lesions",
  df: "Dermatofibroma",
};
const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 2 });
let file;
let previewUrl;
let busy = false;

function refreshControls() {
  input.disabled = busy;
  demoLoad.disabled = busy;
  byId("demo-select").disabled = busy;
  submit.disabled = busy || !file;
  remove.hidden = !file;
  remove.disabled = busy;
}

function choose(candidate) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  file = undefined;
  status.textContent = "";
  byId("preview").hidden = true;
  byId("result").hidden = true;
  if (candidate) {
    const supported = !candidate.type || ["image/jpeg", "image/png", "application/octet-stream"].includes(candidate.type);
    if (supported && candidate.size && candidate.size <= 8 * 1024 * 1024) {
      file = candidate;
      previewUrl = URL.createObjectURL(file);
      byId("input-preview").src = previewUrl;
      byId("file-info").textContent = file.name + " · " + Math.ceil(file.size / 1024) + " KiB";
      byId("preview").hidden = false;
    } else {
      status.textContent = "Choose a nonempty JPEG or PNG up to 8 MiB.";
    }
  }
  refreshControls();
}

input.addEventListener("change", () => choose(input.files[0]));
remove.addEventListener("click", () => {
  input.value = "";
  choose(undefined);
  input.focus();
});
dropArea.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) dropArea.setAttribute("data-dragging", "");
});
dropArea.addEventListener("dragleave", (event) => {
  if (!dropArea.contains(event.relatedTarget)) dropArea.removeAttribute("data-dragging");
});
dropArea.addEventListener("drop", (event) => {
  event.preventDefault();
  dropArea.removeAttribute("data-dragging");
  if (!busy) {
    input.value = "";
    choose(event.dataTransfer.files[0]);
  }
});

function displayResult(result) {
  byId("prediction").textContent = classNames[result.class_code] + " (" + result.class_code + ")";
  byId("prediction-context").textContent = "Model " + result.model_version + " · " + result.inference_ms.toFixed(1) + " ms server-side inference";
  byId("raw").textContent = percent.format(result.confidence_raw);
  byId("calibrated").textContent = percent.format(result.confidence_calibrated);
  const rows = Object.entries(classNames).map(([code, name]) => {
    const row = document.createElement("tr");
    const label = document.createElement("th");
    label.scope = "row";
    label.textContent = name;
    row.append(label);
    row.insertCell().textContent = percent.format(result.probabilities[code]);
    return row;
  });
  byId("probabilities").replaceChildren(...rows);
  const heatmap = "data:image/png;base64," + result.heatmap_png;
  byId("original").src = previewUrl;
  byId("overlay-base").src = previewUrl;
  byId("grad-cam-signal").hidden = result.grad_cam_has_positive_signal !== false;
  byId("heatmap").src = heatmap;
  byId("overlay-tint").src = heatmap;
  byId("result").hidden = false;
  byId("result-title").focus();
}
byId("opacity").addEventListener("input", (event) => {
  byId("overlay-tint").style.opacity = Number(event.target.value) / 100;
});

byId("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!file || busy) return;
  busy = true;
  refreshControls();
  status.textContent = "Analysis request in progress…";
  byId("result").hidden = true;
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    });
    const result = await response.json();
    if (response.ok) {
      displayResult(result);
      status.textContent = "Analysis complete.";
    } else {
      status.textContent = result.detail || "Analysis failed. Try again.";
    }
  } catch {
    status.textContent = "Unable to complete the request. Check the local service and try again.";
  } finally {
    busy = false;
    refreshControls();
  }
});

async function loadDemos() {
  try {
    const response = await fetch("/api/demo");
    if (!response.ok) return;
    const { samples, attribution, selected_from: source } = await response.json();
    if (!samples.length) return;
    const select = byId("demo-select");
    samples.forEach((name) => select.add(new Option(name, name)));
    byId("demo-attribution").textContent = attribution + " · Selection: " + source;
    byId("demo-options").hidden = false;
  } catch {
    // Local demo images are optional. File upload remains available.
  }
}
demoLoad.addEventListener("click", async () => {
  if (busy) return;
  busy = true;
  refreshControls();
  const name = byId("demo-select").value;
  try {
    const response = await fetch("/api/demo/" + encodeURIComponent(name));
    if (!response.ok) throw new Error();
    input.value = "";
    choose(new File([await response.blob()], name, { type: "image/jpeg" }));
  } catch {
    status.textContent = "The demonstration image could not be loaded.";
  } finally {
    busy = false;
    refreshControls();
  }
});

const metrics = {
  accuracy: ["Test accuracy", percent.format],
  raw_ece: ["Expected calibration error, raw", percent.format],
  calibrated_ece: ["Expected calibration error, calibrated", percent.format],
  raw_nll: ["Negative log likelihood, raw", (value) => value.toFixed(4)],
  calibrated_nll: ["Negative log likelihood, calibrated", (value) => value.toFixed(4)],
  macro_roc_auc_calibrated_ovr: ["Macro one-vs-rest ROC AUC, calibrated", (value) => value.toFixed(4)],
  checkpoint_bytes: ["Checkpoint size", (value) => (value / (1024 * 1024)).toFixed(2) + " MiB"],
  median_forward_ms_batch_1: ["Median single image forward pass", (value) => value.toFixed(1) + " ms"],
};
const plotNames = {
  "confusion_matrix.png": "Confusion matrix with counts by actual and predicted category",
  "reliability.png": "Reliability diagram before and after calibration",
  "learning_curves.png": "Training and validation learning curves",
};

async function loadEvaluation() {
  const evaluationStatus = byId("evaluation-status");
  try {
    const response = await fetch("/api/evaluation");
    const payload = await response.json();
    if (!response.ok) {
      evaluationStatus.textContent = payload.detail || "Evaluation results are unavailable.";
      return;
    }
    evaluationStatus.hidden = true;
    const list = document.createElement("dl");
    for (const [key, [caption, format]] of Object.entries(metrics)) {
      if (typeof payload.results[key] !== "number") continue;
      const term = document.createElement("dt");
      term.textContent = caption;
      const value = document.createElement("dd");
      value.textContent = format(payload.results[key]);
      list.append(term, value);
    }
    evaluationStatus.after(list);
    const classification = payload.results.classification_report;
    if (classification) {
      for (const [code, name] of Object.entries(classNames)) {
        const entry = classification[code];
        if (!entry) continue;
        const row = document.createElement("tr");
        const label = document.createElement("th");
        label.scope = "row";
        label.abbr = name;
        label.textContent = code;
        row.append(label);
        for (const value of [entry.precision, entry.recall, entry["f1-score"]]) {
          row.insertCell().textContent = percent.format(value);
        }
        row.insertCell().textContent = entry.support;
        byId("evaluation-rows").append(row);
      }
      byId("class-evaluation").hidden = !byId("evaluation-rows").children.length;
    }
    byId("evaluation-report").textContent = JSON.stringify(payload.results, null, 2);
    byId("evaluation-data").hidden = false;
    payload.plots.forEach((name) => {
      const figure = document.createElement("figure");
      const image = document.createElement("img");
      const caption = document.createElement("figcaption");
      image.src = "/api/evaluation/" + encodeURIComponent(name);
      image.alt = plotNames[name] || name;
      image.loading = "lazy";
      caption.textContent = plotNames[name] || name;
      figure.append(image, caption);
      byId("evaluation-plots").append(figure);
    });
  } catch {
    evaluationStatus.textContent = "Unable to check evaluation results. Confirm the local service is running.";
  }
}

loadDemos();
loadEvaluation();

