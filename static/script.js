document.addEventListener("DOMContentLoaded", () => {

  /* ==============================
     ELEMENT REFERENCES
  ============================== */

  // Upload & camera
  const fileInput = document.getElementById("fileInput");
  const uploadBtn = document.getElementById("uploadBtn");
  const openCameraBtn = document.getElementById("openCameraBtn");
  const cameraModal = document.getElementById("cameraModal");
  const closeCameraBtn = document.querySelector(".close-btn");
  const video = document.getElementById("video");
  const captureBtn = document.getElementById("captureBtn");

  // Results
  const resultDisplay = document.getElementById("resultDisplay");
  const capturedImage = document.getElementById("capturedImage");
  const resultCrop = document.getElementById("resultCrop");
  const resultDisease = document.getElementById("resultDisease");
  const confidencePercent = document.getElementById("confidencePercent");
  const confidenceBar = document.getElementById("confidenceBar");

  // Chatbot
  const chatMessages = document.getElementById("chatMessages");
  const chatInput = document.getElementById("chatInput");
  const sendChat = document.getElementById("sendChat");

  /* ==============================
     CONFIDENCE BAR
  ============================== */
  function animateConfidence(target) {
    let current = 0;
    confidenceBar.style.width = "0%";
    confidencePercent.textContent = "0%";

    const interval = setInterval(() => {
      current++;
      confidenceBar.style.width = `${current}%`;
      confidencePercent.textContent = `${current}%`;
      if (current >= target) clearInterval(interval);
    }, 12);
  }

  /* ==============================
     IMAGE ANALYSIS
  ============================== */
  async function analyzeImage(file) {
    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/predict", {
        method: "POST",
        body: formData
      });

      const data = await res.json();
      if (data.error) return alert(data.error);

      resultCrop.textContent = `Crop: ${data.crop}`;
      resultDisease.textContent = `Disease: ${data.disease}`;

      const confidence = Math.min(
        Math.max(Math.round(Number(data.confidence) * 100), 0),
        100
      );

      animateConfidence(confidence);
      resultDisplay.classList.remove("hidden");
      resultDisplay.scrollIntoView({ behavior: "smooth" });

    } catch (err) {
      console.error(err);
      alert("Prediction failed.");
    }
  }

  /* ==============================
     FILE UPLOAD
  ============================== */
  uploadBtn.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (!file) return;
    capturedImage.src = URL.createObjectURL(file);
    analyzeImage(file);
  });

  /* ==============================
     CAMERA
  ============================== */
  openCameraBtn.addEventListener("click", async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      video.srcObject = stream;
      cameraModal.style.display = "block";
    } catch {
      alert("Camera permission denied.");
    }
  });

  closeCameraBtn.addEventListener("click", () => {
    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
    cameraModal.style.display = "none";
  });

  captureBtn.addEventListener("click", () => {
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
    cameraModal.style.display = "none";

    canvas.toBlob(blob => {
      if (!blob) return;
      capturedImage.src = URL.createObjectURL(blob);
      analyzeImage(blob);
    }, "image/jpeg");
  });

  /* ==============================
     CHAT UI
  ============================== */
  function addMessage(text, sender) {
    const msg = document.createElement("div");
    msg.className =
      sender === "user"
        ? "ml-auto bg-emerald-500 text-white p-3 rounded-xl max-w-[80%]"
        : "mr-auto bg-gray-200 dark:bg-gray-700 text-gray-900 dark:text-white p-3 rounded-xl max-w-[80%]";
    msg.innerText = text;
    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  /* ==============================
     SEND CHAT (FIXED)
  ============================== */
  async function sendMessage() {
    const question = chatInput.value.trim();
    if (!question) return;

    addMessage(question, "user");
    chatInput.value = "";
    addMessage("🤖 Thinking...", "bot");

    try {
      const res = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          crop: resultCrop.textContent || "",
          disease: resultDisease.textContent || ""
        })
      });

      const data = await res.json();
      chatMessages.lastChild.remove();
      addMessage(data.answer, "bot");

    } catch {
      chatMessages.lastChild.remove();
      addMessage("AI service unavailable.", "bot");
    }
  }

  sendChat.addEventListener("click", sendMessage);
  chatInput.addEventListener("keydown", e => {
    if (e.key === "Enter") sendMessage();
  });

});
