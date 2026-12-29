const messages = document.getElementById("messages");
const form = document.getElementById("chat-form");
const input = document.getElementById("message");
const send = document.getElementById("send");
const status = document.getElementById("status");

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
    const modelLabel = data.model_type === "level2_transformer" ? "Transformer" : "نموذج حرفي";
    status.textContent = modelLabel + " · مفردات " + data.vocabulary_size +
      " · سياق " + data.context_length + " · معاملات " + data.parameter_count;
  } catch {
    status.textContent = "تعذر تحميل حالة النموذج";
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
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, max_new_tokens: 64, temperature: 0.85, top_k: 0 }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "حدث خطأ");
    pending.textContent = data.response || "لم يُنتج النموذج نصًا.";
  } catch (error) {
    pending.textContent = "خطأ: " + error.message;
  } finally {
    send.disabled = false;
    send.textContent = "إرسال";
    input.focus();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

const navButtons = [...document.querySelectorAll(".nav-button")];
const views = [...document.querySelectorAll(".view")];
navButtons.forEach((button) => button.addEventListener("click", () => {
  navButtons.forEach((item) => item.classList.toggle("active", item === button));
  views.forEach((view) => view.classList.toggle("active", view.id === button.dataset.view));
  if (button.dataset.view === "datasets-view") loadDatasets();
}));

const fileInput = document.getElementById("dataset-files");
const dropZone = document.getElementById("drop-zone");
const selectedFiles = document.getElementById("selected-files");
const uploadButton = document.getElementById("upload-button");
const uploadProgress = document.getElementById("upload-progress");
const datasetList = document.getElementById("dataset-list");
const datasetCount = document.getElementById("dataset-count");

function formatBytes(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  return (bytes / (1024 * 1024 * 1024)).toFixed(2) + " GB";
}

function showSelectedFiles(files) {
  const list = [...files];
  selectedFiles.textContent = list.length
    ? list.length + " ملف محدد · " + formatBytes(list.reduce((sum, file) => sum + file.size, 0))
    : "لم يتم اختيار ملفات";
  uploadButton.disabled = list.length === 0;
}

fileInput.addEventListener("change", () => showSelectedFiles(fileInput.files));
["dragenter", "dragover"].forEach((name) => dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  dropZone.classList.add("dragging");
}));
["dragleave", "drop"].forEach((name) => dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  dropZone.classList.remove("dragging");
}));
dropZone.addEventListener("drop", (event) => {
  const transfer = event.dataTransfer;
  if (!transfer.files.length) return;
  fileInput.files = transfer.files;
  showSelectedFiles(fileInput.files);
});

document.getElementById("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const files = [...fileInput.files];
  if (!files.length || uploadButton.disabled) return;
  const body = new FormData();
  files.forEach((file) => body.append("files", file, file.name));
  uploadButton.disabled = true;
  uploadButton.textContent = "جاري الرفع...";
  uploadProgress.textContent = "يتم حفظ الملفات...";
  uploadProgress.className = "upload-progress";
  try {
    const response = await fetch("/api/datasets/upload", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "فشل رفع الملفات");
    uploadProgress.textContent = "تم حفظ " + data.uploaded.length + " ملف بنجاح.";
    uploadProgress.className = "upload-progress success";
    fileInput.value = "";
    showSelectedFiles([]);
    await loadDatasets();
  } catch (error) {
    uploadProgress.textContent = "تعذر الرفع: " + error.message;
    uploadProgress.className = "upload-progress error";
  } finally {
    uploadButton.textContent = "رفع الملفات";
    uploadButton.disabled = fileInput.files.length === 0;
  }
});

function renderDataset(record) {
  const item = document.createElement("article");
  item.className = "dataset-item";
  const info = document.createElement("div");
  info.className = "dataset-info";
  const name = document.createElement("strong");
  name.textContent = record.filename;
  const meta = document.createElement("span");
  meta.textContent = record.kind + " · " + formatBytes(record.size_bytes) +
    " · " + new Date(record.created_at).toLocaleString("ar-EG");
  info.append(name, meta);
  const state = document.createElement("span");
  state.className = "stored-state";
  state.textContent = "محفوظ";
  item.append(info, state);
  return item;
}

async function loadDatasets() {
  datasetList.textContent = "جاري تحميل الملفات...";
  try {
    const response = await fetch("/api/datasets");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "تعذر تحميل القائمة");
    datasetCount.textContent = data.datasets.length + " ملف";
    datasetList.replaceChildren();
    if (!data.datasets.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "لا توجد ملفات بعد. ارفع أول مجموعة بيانات للبدء.";
      datasetList.append(empty);
      return;
    }
    data.datasets.forEach((record) => datasetList.append(renderDataset(record)));
  } catch (error) {
    datasetList.textContent = "خطأ: " + error.message;
  }
}

document.getElementById("refresh-datasets").addEventListener("click", loadDatasets);
loadStatus();
input.focus();
