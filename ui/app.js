const messages = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const send = document.getElementById("send");
const status = document.getElementById("status");

const datasetFile = document.getElementById("dataset-file");
const uploadButton = document.getElementById("upload-dataset");
const trainButton = document.getElementById("start-training");
const epochsInput = document.getElementById("training-epochs");
const datasetInfo = document.getElementById("dataset-info");
const trainingState = document.getElementById("training-state");
const trainingLog = document.getElementById("training-log");

let datasetUploaded = false;
let trainingRunning = false;
let refreshedAfterSuccess = false;

function addMessage(role, text) {
  const wrapper = document.createElement("div");
  wrapper.className = "message " + role;

  const label = document.createElement("div");
  label.className = "label";
  label.textContent = role === "user" ? "أنت" : "SkeAI";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  wrapper.append(label, bubble);
  messages.appendChild(wrapper);
  messages.scrollTop = messages.scrollHeight;
  return bubble;
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || "status error");
    const modelLabel = data.model_type === "level2_transformer"
      ? "Transformer"
      : "نموذج حرفي";
    status.textContent =
      modelLabel + " · مفردات " + data.vocabulary_size +
      " · سياق " + data.context_length +
      " · معاملات " + data.parameter_count;
    if (data.uploaded_corpus) {
      datasetUploaded = true;
      datasetInfo.textContent = "الملف المرفوع: " + data.uploaded_corpus;
    }
    if (data.training) renderTrainingStatus(data.training);
  } catch (error) {
    status.textContent = "تعذر تحميل حالة النموذج";
  }
}

function renderTrainingStatus(data) {
  trainingRunning = Boolean(data.running);
  trainingState.textContent = data.running
    ? "التدريب جارٍ"
    : data.finished
      ? (data.success ? "اكتمل التدريب" : "فشل التدريب")
      : "جاهز";
  trainingState.classList.toggle("is-running", trainingRunning);
  trainButton.disabled = trainingRunning || !datasetUploaded;
  uploadButton.disabled = trainingRunning;
  send.disabled = trainingRunning;
  input.disabled = trainingRunning;
  if (data.message) datasetInfo.textContent = data.message;
  if (data.output) {
    trainingLog.hidden = false;
    trainingLog.textContent = data.output;
    trainingLog.scrollTop = trainingLog.scrollHeight;
  }
  if (data.finished && data.success && !refreshedAfterSuccess) {
    refreshedAfterSuccess = true;
    loadStatus();
  }
}

uploadButton.addEventListener("click", async () => {
  const file = datasetFile.files && datasetFile.files[0];
  if (!file) {
    datasetInfo.textContent = "اختر ملف TXT أولًا.";
    return;
  }
  if (!file.name.toLowerCase().endsWith(".txt") || file.size > 5 * 1024 * 1024) {
    datasetInfo.textContent = "الملف يجب أن يكون TXT وألا يتجاوز 5 MB.";
    return;
  }

  uploadButton.disabled = true;
  uploadButton.textContent = "جارٍ الرفع...";
  try {
    const content = await file.text();
    const response = await fetch("/api/dataset/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename: file.name, content }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "تعذر رفع الملف");
    datasetUploaded = true;
    datasetInfo.textContent =
      "تم رفع " + data.filename + " · " + data.characters.toLocaleString("en") + " حرف";
    trainButton.disabled = false;
    trainingLog.hidden = true;
    trainingLog.textContent = "";
    refreshedAfterSuccess = false;
  } catch (error) {
    datasetInfo.textContent = "خطأ: " + error.message;
  } finally {
    uploadButton.disabled = false;
    uploadButton.textContent = "رفع البيانات";
  }
});

trainButton.addEventListener("click", async () => {
  if (!datasetUploaded || trainingRunning) return;
  const epochs = Number.parseInt(epochsInput.value, 10);
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 20) {
    datasetInfo.textContent = "عدد الدورات يجب أن يكون بين 1 و20.";
    return;
  }

  trainButton.disabled = true;
  refreshedAfterSuccess = false;
  trainingState.textContent = "جارٍ بدء التدريب...";
  datasetInfo.textContent = "يتم تجهيز بيانات التدريب...";
  try {
    const response = await fetch("/api/training/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ epochs }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "تعذر بدء التدريب");
    trainingLog.hidden = false;
    trainingLog.textContent = "بدأ التدريب...\n";
    await refreshTrainingStatus();
  } catch (error) {
    datasetInfo.textContent = "خطأ: " + error.message;
    trainButton.disabled = false;
  }
});

async function refreshTrainingStatus() {
  try {
    const response = await fetch("/api/training/status");
    const data = await response.json();
    if (response.ok) renderTrainingStatus(data);
  } catch (_) {
    // The next poll retries automatically.
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message || send.disabled) return;

  addMessage("user", message);
  input.value = "";
  send.disabled = true;
  send.textContent = "...";
  const pending = addMessage("assistant", "جاري التوليد...");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        max_new_tokens: 64,
        temperature: 0.85,
        top_k: 0,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "حدث خطأ");
    pending.textContent = data.response || "لم يُنتج النموذج نصًا.";
  } catch (error) {
    pending.textContent = "خطأ: " + error.message;
  } finally {
    send.textContent = "إرسال";
    await refreshTrainingStatus();
    if (!trainingRunning) {
      send.disabled = false;
      input.disabled = false;
      input.focus();
    }
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

loadStatus();
setInterval(refreshTrainingStatus, 2500);
input.focus();
