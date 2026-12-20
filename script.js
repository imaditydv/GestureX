
import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

const totalCount = document.getElementById("totalCount");
const handCount = document.getElementById("handCount");
const resultText = document.getElementById("resultText");
const handDetails = document.getElementById("handDetails");
const cameraStatus = document.getElementById("cameraStatus");
const cameraMessage = document.getElementById("cameraMessage");
const fpsElement = document.getElementById("fps");
const hint = document.getElementById("hint");

let handLandmarker = null;
let stream = null;
let running = false;
let animationId = null;
let lastVideoTime = -1;
let frameCounter = 0;
let lastFpsTime = performance.now();

const connections = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];

// Load AI model
async function loadAI() {
  hint.textContent = "Loading AI model...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(
    vision,
    {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU"
      },
      runningMode: "VIDEO",
      numHands: 2,
      minHandDetectionConfidence: 0.5,
      minHandPresenceConfidence: 0.5,
      minTrackingConfidence: 0.5
    }
  );

  hint.textContent = "AI model ready. Start your camera!";
}

// Count fingers using hand landmarks
function countFingers(landmarks) {
  const wrist = landmarks[0];

  // Four fingers: index, middle, ring, pinky
  const fingerPairs = [
    [8, 6],
    [12, 10],
    [16, 14],
    [20, 18]
  ];

  let count = 0;

  for (const [tip, pip] of fingerPairs) {
    const tipDistance = distance(landmarks[tip], wrist);
    const pipDistance = distance(landmarks[pip], wrist);

    if (tipDistance > pipDistance * 1.12) {
      count++;
    }
  }

  // Thumb: compare tip with its middle joint
  const thumbTip = landmarks[4];
  const thumbIP = landmarks[3];

  const thumbTipDistance = distance(thumbTip, wrist);
  const thumbIPDistance = distance(thumbIP, wrist);

  if (thumbTipDistance > thumbIPDistance * 1.12) {
    count++;
  }

  return count;
}

function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Draw hand skeleton
function drawHand(landmarks) {
  const points = landmarks.map(point => ({
    x: (1 - point.x) * canvas.width,
    y: point.y * canvas.height
  }));

  ctx.lineWidth = 3;
  ctx.strokeStyle = "#a78bfa";
  ctx.fillStyle = "#ffffff";

  for (const [start, end] of connections) {
    ctx.beginPath();
    ctx.moveTo(points[start].x, points[start].y);
    ctx.lineTo(points[end].x, points[end].y);
    ctx.stroke();
  }

  points.forEach((point, index) => {
    ctx.beginPath();
    ctx.arc(
      point.x,
      point.y,
      [4, 8, 12, 16, 20].includes(index) ? 6 : 3,
      0,
      Math.PI * 2
    );
    ctx.fill();
  });
}

// Main detection loop
function detectHands() {
  if (!running) return;

  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;

    const results = handLandmarker.detectForVideo(
      video,
      performance.now()
    );

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const hands = results.landmarks || [];
    let total = 0;

    handDetails.innerHTML = "";

    hands.forEach((landmarks, index) => {
      const fingers = countFingers(landmarks);
      total += fingers;

      drawHand(landmarks);

      const detail = document.createElement("div");
      detail.textContent = `Hand ${index + 1}: ${fingers} fingers`;
      handDetails.appendChild(detail);
    });

    totalCount.textContent = total;
    handCount.textContent = hands.length;

    if (hands.length === 0) {
      resultText.textContent = "Show your hand to the camera";
      handDetails.textContent = "No hands detected yet.";
    } else {
      resultText.textContent =
        `${hands.length} hand(s) detected successfully!`;
    }

    // Calculate FPS
    frameCounter++;

    const now = performance.now();

    if (now - lastFpsTime >= 1000) {
      fpsElement.textContent = frameCounter;
      frameCounter = 0;
      lastFpsTime = now;
    }
  }

  animationId = requestAnimationFrame(detectHands);
}

// Start camera
async function startCamera() {
  try {
    startBtn.disabled = true;
    hint.textContent = "Starting camera...";

    if (!handLandmarker) {
      await loadAI();
    }

    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 }
      }
    });

    video.srcObject = stream;

    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    running = true;
    lastVideoTime = -1;

    cameraMessage.style.display = "none";
    cameraStatus.textContent = "Camera Active";
    cameraStatus.style.color = "#4ade80";

    startBtn.disabled = true;
    stopBtn.disabled = false;

    hint.textContent = "AI is detecting your hands live.";

    detectHands();

  } catch (error) {
    console.error(error);

    stopCamera();

    hint.textContent =
      "Error: Allow camera permission and check your internet connection.";

    startBtn.disabled = false;
    alert("Camera or AI loading failed. Please check permissions and internet.");
  }
}

// Stop camera
function stopCamera() {
  running = false;

  if (animationId) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }

  if (stream) {
    stream.getTracks().forEach(track => track.stop());
    stream = null;
  }

  video.srcObject = null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  totalCount.textContent = "0";
  handCount.textContent = "0";
  fpsElement.textContent = "0";

  resultText.textContent = "Camera stopped.";
  handDetails.textContent = "No hands detected yet.";

  cameraStatus.textContent = "Camera Off";
  cameraStatus.style.color = "#aaa";

  cameraMessage.style.display = "flex";

  startBtn.disabled = false;
  stopBtn.disabled = true;

  hint.textContent = "Click Start Camera to begin again.";
}

startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);

// Load AI when page opens
loadAI().catch(error => {
  console.error(error);
  hint.textContent = "AI model failed to load. Check your internet.";
});
