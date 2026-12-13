const $ = (id) => document.getElementById(id);

const state = {
  ready: false,
  running: false,
  autoRan: false,
  status: null,
};

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function getJSON(url, options) {
  const response = await fetch(url, options);
  let body = null;
  try {
    body = await response.json();
  } catch (_) {
    body = null;
  }
  if (!response.ok) {
    const detail = body && body.detail ? body.detail : `${response.status} ${response.statusText}`;
    throw new Error(detail);
  }
  return body;
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function setChip(id, text, className) {
  const chip = $(id);
  chip.textContent = text;
  chip.className = `chip${className ? ` ${className}` : ""}`;
}

function applyStatus(status) {
  state.status = status;
  state.ready = Boolean(status.ready);

  if (status.rgb && status.rgb.loaded) {
    const accuracy = status.rgb.top1 != null ? ` · ${percent(status.rgb.top1)}` : "";
    setChip("status-rgb", `RGB${accuracy}`, "ok");
  } else {
    setChip("status-rgb", "RGB not loaded", "");
  }

  if (status.dct && status.dct.loaded) {
    const accuracy = status.dct.top1 != null ? ` · ${percent(status.dct.top1)}` : "";
    setChip("status-dct", `DCT${accuracy}`, "dct");
  } else {
    setChip("status-dct", "DCT not loaded", "");
  }

  if (status.dataset) {
    setChip(
      "status-data",
      `${status.dataset.test_count.toLocaleString()} test images`,
      ""
    );
  } else {
    setChip("status-data", "dataset not loaded", "");
  }

  $("random-button").disabled = !state.ready || state.running;

  const defaults = status.defaults || {};
  if (defaults.rgb_path) $("rgb-path").value = defaults.rgb_path;
  if (defaults.dct_path) $("dct-path").value = defaults.dct_path;
  if (defaults.data_dir) $("data-path").value = defaults.data_dir;
  if (defaults.device) $("device").value = defaults.device;
}

function openSetup(message) {
  $("overlay").hidden = false;
  if (message) {
    showSetupError(message);
  }
}

function closeSetup() {
  $("overlay").hidden = true;
  showSetupError("");
}

function showSetupError(message) {
  const box = $("setup-error");
  box.textContent = message || "";
  box.hidden = !message;
}

function resetView() {
  ["source-image", "rgb-image", "dct-y", "dct-cb", "dct-cr", "dct-y-recon"].forEach(
    (id) => $(id).removeAttribute("src")
  );
  $("image-path").textContent = "No image yet";
  $("source-truth").textContent = "—";
  $("truth-label").textContent = "—";
  $("rgb-top5").textContent = "";
  $("dct-top5").textContent = "";
  $("rgb-timing").textContent = "";
  $("dct-timing").textContent = "";
  $("summary").textContent = "";
  ["rgb-verdict", "dct-verdict"].forEach((id) => {
    $(id).classList.remove("correct", "incorrect");
  });
  $("rgb-verdict-label").textContent = "—";
  $("dct-verdict-label").textContent = "—";
  $("rgb-verdict-detail").textContent = "—";
  $("dct-verdict-detail").textContent = "—";
  document.querySelectorAll(".steps li").forEach((step) => {
    step.classList.remove("active", "done");
  });
}

async function animateSteps(prefix) {
  for (let index = 1; index <= 4; index += 1) {
    const step = document.querySelector(`[data-step="${prefix}-${index}"]`);
    if (!step) continue;
    step.classList.add("active");
    await sleep(150);
    step.classList.remove("active");
    step.classList.add("done");
  }
}

function renderTop5(container, result, truth) {
  container.textContent = "";
  result.top5.forEach((item) => {
    const row = document.createElement("div");
    row.className = `bar-row${item.class === truth ? " truth" : ""}`;

    const label = document.createElement("span");
    label.className = "bar-label";
    label.textContent = item.class;

    const track = document.createElement("div");
    track.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.max(0.8, item.prob * 100)}%`;
    track.appendChild(fill);

    const value = document.createElement("span");
    value.className = "bar-value";
    value.textContent = percent(item.prob);

    row.append(label, track, value);
    container.appendChild(row);
  });
}

function renderVerdict(prefix, result, truth) {
  const card = $(`${prefix}-verdict`);
  card.classList.remove("correct", "incorrect");
  card.classList.add(result.correct ? "correct" : "incorrect");
  $(`${prefix}-verdict-label`).textContent = result.predicted;
  $(`${prefix}-verdict-detail`).textContent = `${percent(result.confidence)} confidence · ${
    result.correct ? "correct" : `wrong, truth is ${truth}`
  }`;
}

function fillResult(data) {
  const truth = data.image.true_label;
  $("source-image").src = data.image.url;
  $("source-truth").textContent = `true: ${truth}`;
  $("image-path").textContent = data.image.path;
  $("truth-label").textContent = truth;

  $("rgb-image").src = data.rgb.decoded_image;
  $("dct-y").src = data.dct.y_heatmap;
  $("dct-cb").src = data.dct.cb_heatmap;
  $("dct-cr").src = data.dct.cr_heatmap;
  $("dct-y-recon").src = data.dct.y_reconstructed;

  renderTop5($("rgb-top5"), data.rgb, truth);
  renderTop5($("dct-top5"), data.dct, truth);
  renderVerdict("rgb", data.rgb, truth);
  renderVerdict("dct", data.dct, truth);

  $("rgb-timing").textContent =
    `decode ${data.rgb.decode_ms.toFixed(1)} ms · ` +
    `inference ${data.rgb.inference_ms.toFixed(1)} ms · ` +
    `end-to-end ${data.rgb.end_to_end_ms.toFixed(1)} ms`;
  $("dct-timing").textContent =
    `decode ${data.dct.decode_ms.toFixed(1)} ms · ` +
    `inference ${data.dct.inference_ms.toFixed(1)} ms · ` +
    `end-to-end ${data.dct.end_to_end_ms.toFixed(1)} ms`;

  const speedup = data.timing.speedup;
  const speedupText = speedup == null ? "—" : `${speedup.toFixed(2)}×`;
  $("summary").textContent =
    `Both forward passes ran in parallel in ${data.timing.parallel_inference_ms.toFixed(1)} ms. ` +
    `End-to-end speedup (decode + inference): ${speedupText} on ${data.timing.device.toUpperCase()}. ` +
    "Single image, measured in this session.";
}

async function runRandom() {
  if (!state.ready || state.running) return;
  state.running = true;
  $("random-button").disabled = true;
  $("random-button").textContent = "Running…";
  resetView();
  try {
    const data = await getJSON("/api/random");
    $("source-image").src = data.image.url;
    $("source-truth").textContent = `true: ${data.image.true_label}`;
    $("image-path").textContent = data.image.path;
    await Promise.all([animateSteps("rgb"), animateSteps("dct")]);
    fillResult(data);
  } catch (error) {
    $("summary").textContent = `Error: ${error.message}`;
  } finally {
    state.running = false;
    $("random-button").textContent = "Random test image";
    $("random-button").disabled = !state.ready;
  }
}

async function refreshStatus() {
  try {
    const status = await getJSON("/api/status");
    applyStatus(status);
    if (status.ready && !state.autoRan) {
      state.autoRan = true;
      runRandom();
    } else if (!status.ready && !status.error) {
      openSetup();
    } else if (!status.ready && status.error) {
      openSetup(status.error);
    }
    return status;
  } catch (error) {
    $("summary").textContent = `Cannot reach the demo server: ${error.message}`;
    return null;
  }
}

async function submitSetup(event) {
  event.preventDefault();
  const button = $("load-button");
  button.disabled = true;
  button.textContent = "Loading…";
  showSetupError("");
  try {
    const status = await getJSON("/api/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        rgb_path: $("rgb-path").value.trim(),
        dct_path: $("dct-path").value.trim(),
        data_dir: $("data-path").value.trim() || null,
        device: $("device").value,
      }),
    });
    applyStatus(status);
    closeSetup();
    state.autoRan = true;
    await runRandom();
  } catch (error) {
    showSetupError(error.message);
  } finally {
    button.disabled = false;
    button.textContent = "Load models";
  }
}

$("random-button").addEventListener("click", runRandom);
$("setup-button").addEventListener("click", () => openSetup());
$("close-setup").addEventListener("click", closeSetup);
$("setup-form").addEventListener("submit", submitSetup);
$("overlay").addEventListener("click", (event) => {
  if (event.target === $("overlay")) closeSetup();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("overlay").hidden) {
    closeSetup();
    return;
  }
  if (!$("overlay").hidden) return;
  const tag = document.activeElement ? document.activeElement.tagName : "";
  if (event.key.toLowerCase() === "r" && tag !== "INPUT" && tag !== "SELECT") {
    runRandom();
  }
});

refreshStatus();
