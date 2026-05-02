const API_URL = "http://127.0.0.1:8001/predict";


const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const previewWrap = document.getElementById("preview-wrap");
const preview = document.getElementById("preview");
const predictButton = document.getElementById("predict-button");
const errorMessage = document.getElementById("error-message");
const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const probabilityList = document.getElementById("probability-list");
const themeToggle = document.getElementById("theme-toggle");
const themeLabel = document.getElementById("theme-label");

let selectedFile = null;

function setTheme(theme) {
  document.body.dataset.theme = theme;
  themeLabel.textContent = theme === "dark" ? "Light" : "Dark";
  themeToggle.setAttribute(
    "aria-label",
    theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
  );
  localStorage.setItem("fashion-vision-theme", theme);
}

const savedTheme = localStorage.getItem("fashion-vision-theme") || "light";
setTheme(savedTheme);

function renderEmptyState(message) {
  probabilityList.innerHTML = `<div class="empty-state">${message}</div>`;
}

function setError(message) {
  errorMessage.textContent = message || "";
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading || !selectedFile;
  predictButton.textContent = isLoading ? "Predicting..." : "Predict Product";
}

function handleFile(file) {
  setError("");

  if (!file || !file.type.startsWith("image/")) {
    selectedFile = null;
    predictButton.disabled = true;
    renderEmptyState("Upload an image to view the full probability distribution.");
    setError("Please choose a valid image file.");
    return;
  }

  selectedFile = file;
  preview.src = URL.createObjectURL(file);
  previewWrap.classList.remove("hidden");
  predictButton.disabled = false;
  prediction.textContent = "Ready to predict";
  confidence.textContent = "Click predict to classify this image";
  renderEmptyState("Ready when you are. Run inference to populate the probability table.");
}

function renderProbabilities(probabilities) {
  probabilityList.innerHTML = "";

  probabilities.forEach((item) => {
    const row = document.createElement("div");
    row.className = "probability-row";

    const label = document.createElement("span");
    label.textContent = item.label;

    const track = document.createElement("div");
    track.className = "bar-track";

    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${Math.round(item.confidence * 100)}%`;

    const score = document.createElement("span");
    score.className = "score";
    score.textContent = `${(item.confidence * 100).toFixed(1)}%`;

    track.appendChild(fill);
    row.append(label, track, score);
    probabilityList.appendChild(row);
  });
}

async function predictImage() {
  if (!selectedFile) {
    setError("Choose an image before predicting.");
    return;
  }

  const formData = new FormData();
  formData.append("file", selectedFile);

  setError("");
  renderEmptyState("Analyzing image with the CNN model.");
  setLoading(true);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Prediction request failed.");
    }

    prediction.textContent = data.prediction;
    confidence.textContent = `${(data.confidence * 100).toFixed(2)}% confidence`;
    renderProbabilities(data.probabilities || []);
  } catch (error) {
    setError(error.message || "Unable to reach the prediction API.");
  } finally {
    setLoading(false);
  }
}

dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  handleFile(event.dataTransfer.files[0]);
});

fileInput.addEventListener("change", (event) => {
  handleFile(event.target.files[0]);
});

predictButton.addEventListener("click", predictImage);

themeToggle.addEventListener("click", () => {
  const nextTheme = document.body.dataset.theme === "dark" ? "light" : "dark";
  setTheme(nextTheme);
});
