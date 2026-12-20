
import {
  FilesetResolver,
  HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";

// Elements
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");

const totalCount = document.getElementById("totalCount");
const handCount = document.getElementById("handCount");
const fpsElement = document.getElementById("fps");
const confidenceElement = document.getElementById("confidence");

const resultText = document.getElementById("resultText");
const handDetails = document.getElementById("handDetails");
const cameraStatus = document.getElementById("cameraStatus");
const cameraStatusDot = document.getElementById("cameraStatusDot");
const livePill = document.getElementById("livePill");
const cameraMessage = document.getElementById("cameraMessage");
const hint = document.getElementById("hint");

const performanceFeedback = document.getElementById("performanceFeedback");
const performanceLevel = document.getElementById("performanceLevel");

const userMessage = document.getElementById("userMessage");
const checkMessageBtn = document.getElementById("checkMessageBtn");
const moderationResult = document.getElementById("moderationResult");

// Settings
const MAX_HANDS = 7;
const HISTORY_SIZE = 7;
const CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],
  [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20],
  [0,17]
];

const FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"];

let handLandmarker = null;
let cameraStream = null;
let running = false;
let animationId = null;
let lastVideoTime = -1;

let countHistory = [];
let confidenceHistory = [];
let frameTimes = [];

let lastFeedbackCount = -1;
let lastFeedbackHands = -1;

// Geometry helpers
function distance(a, b) {
  return Math.hypot(
    a.x - b.x,
    a.y - b.y,
    (a.z || 0) - (b.z || 0)
  );
}

function angleBetween(a, b, c) {
  const ba = {
    x: a.x - b.x,
    y: a.y - b.y,
    z: (a.z || 0) - (b.z || 0)
  };

  const bc = {
    x: c.x - b.x,
    y: c.y - b.y,
    z: (c.z || 0) - (b.z || 0)
  };

  const dot =
    ba.x * bc.x +
    ba.y * bc.y +
    ba.z * bc.z;

  const magBA = Math.hypot(ba.x, ba.y, ba.z);
  const magBC = Math.hypot(bc.x, bc.y, bc.z);

  if (!magBA || !magBC) return 0;

  const cosine = Math.max(
    -1,
    Math.min(1, dot / (magBA * magBC))
  );

  return Math.acos(cosine) * 180 / Math.PI;
}

// Finger detection
function isFingerExtended(points, mcp, pip, tip) {
  const angle = angleBetween(
    points[mcp],
    points[pip],
    points[tip]
  );

  const tipDistance = distance(points[tip], points[0]);
  const pipDistance = distance(points[pip], points[0]);

  return (
    angle > 150 &&
    tipDistance > pipDistance * 1.08
  );
}

function isThumbExtended(points) {
  const angle = angleBetween(
    points[2],
    points[3],
    points[4]
  );

  const palmWidth = distance(points[5], points[17]);
  const thumbSpread = distance(points[4], points[5]);

  return (
    angle > 135 &&
    palmWidth > 0 &&
    thumbSpread > palmWidth * 0.45
  );
}

function countFingers(points) {
  const fingers = [
    isThumbExtended(points),
    isFingerExtended(points, 5, 6, 8),
    isFingerExtended(points, 9, 10, 12),
    isFingerExtended(points, 13, 14, 16),
    isFingerExtended(points, 17, 18, 20)
  ];

  return {
    count: fingers.filter(Boolean).length,
    fingers
  };
}

// Smooth total finger count using median
function smoothCount(value) {
  countHistory.push(value);

  if (countHistory.length > HISTORY_SIZE) {
    countHistory.shift();
  }

  const sorted = [...countHistory].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

function smoothConfidence(value) {
  confidenceHistory.push(value);

  if (confidenceHistory.length > HISTORY_SIZE) {
    confidenceHistory.shift();
  }

  const average = confidenceHistory.reduce(
    (sum, item) => sum + item,
    0
  ) / confidenceHistory.length;

  return Math.round(average * 100);
}

// Draw hand skeleton
function drawHand(points) {
  const width = canvas.width;
  const height = canvas.height;

  ctx.lineWidth = 3;
  ctx.strokeStyle = "#9a78ff";
  ctx.fillStyle = "#61a6ff";

  CONNECTIONS.forEach(([start, end]) => {
    const a = points[start];
    const b = points[end];

    ctx.beginPath();
    ctx.moveTo(a.x * width, a.y * height);
    ctx.lineTo(b.x * width, b.y * height);
    ctx.stroke();
  });

  points.forEach((point, index) => {
    ctx.beginPath();

    ctx.arc(
      point.x * width,
      point.y * height,
      [4, 8, 12, 16, 20].includes(index) ? 5 : 3,
      0,
      Math.PI * 2
    );

    ctx.fill();
  });
}

// Feedback based on detected performance
function updatePerformance(count, hands) {
  if (hands === 0) {
    performanceFeedback.textContent =
      "No hand detected. Keep your hand inside the camera frame and ensure there is enough light.";

    performanceLevel.textContent = "WAITING FOR HAND";
    return;
  }

  if (hands > lastFeedbackHands || count !== lastFeedbackCount) {
    if (hands >= 4) {
      performanceFeedback.textContent =
        `Amazing! ${hands} hands are currently visible. GestureX is handling a multi-hand scene.`;

      performanceLevel.textContent = "MULTI-HAND ACTIVITY";
    } else if (count === 0) {
      performanceFeedback.textContent =
        "Good start! Try opening your fingers slowly and keep your palm visible to the camera.";

      performanceLevel.textContent = "READY TO PRACTICE";
    } else if (count >= 8) {
      performanceFeedback.textContent =
        `Great work! ${count} fingers detected. Try moving your hands slowly to keep tracking stable.`;

      performanceLevel.textContent = "GREAT ACTIVITY";
    } else {
      performanceFeedback.textContent =
        `Nice! GestureX detected ${count} fingers across ${hands} hand(s). Keep experimenting with different gestures.`;

      performanceLevel.textContent = "GOOD PROGRESS";
    }

    lastFeedbackCount = count;
    lastFeedbackHands = hands;
  }
}

// Render results
function processResults(results) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const hands = results.landmarks || [];
  const handedness = results.handedness || [];

  let total = 0;
  let confidenceTotal = 0;

  const details = [];

  hands.forEach((points, index) => {
    drawHand(points);

    const detected = countFingers(points);
    total += detected.count;

    const handInfo =
      handedness[index]?.[0]?.categoryName || `Hand ${index + 1}`;

    const score =
      handedness[index]?.[0]?.score ?? 0;

    confidenceTotal += score;

    const activeFingers = FINGER_NAMES.filter(
      (_, fingerIndex) => detected.fingers[fingerIndex]
    );

    const fingerText = activeFingers.length
      ? activeFingers.join(", ")
      : "No extended fingers";

    details.push(`
      <div class="hand-info">
        <strong>${handInfo} · Hand ${index + 1}</strong>
        <span>${detected.count}/5 fingers</span>
        <small>${fingerText}</small>
        <small>Hand score: ${Math.round(score * 100)}%</small>
      </div>
    `);
  });

  const stableCount = hands.length ? smoothCount(total) : 0;

  const averageConfidence = hands.length
    ? confidenceTotal / hands.length
    : 0;

  const stableConfidence = hands.length
    ? smoothConfidence(averageConfidence)
    : 0;

  totalCount.textContent = stableCount;
  handCount.textContent = hands.length;
  confidenceElement.textContent = `${stableConfidence}%`;

  resultText.textContent = hands.length
    ? `${stableCount} fingers detected across ${hands.length} hand(s)`
    : "No hands detected.";

  handDetails.innerHTML = details.length
    ? details.join("")
    : "No hands detected yet.";

  updatePerformance(stableCount, hands.length);
}

// FPS calculation
function updateFPS() {
  const now = performance.now();

  frameTimes.push(now);

  frameTimes = frameTimes.filter(
    time => now - time < 1000
  );

  fpsElement.textContent = frameTimes.length;
}

// AI setup
async function loadAI() {
  if (handLandmarker) return;

  hint.textContent = "Loading AI model. Please wait...";

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(
    vision,
    {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "CPU"
      },

      runningMode: "VIDEO",
      numHands: MAX_HANDS,

      minHandDetectionConfidence: 0.55,
      minHandPresenceConfidence: 0.55,
      minTrackingConfidence: 0.55
    }
  );

  hint.textContent = "AI model loaded successfully.";
}

// Detection loop
function detectFrame() {
  if (!running) return;

  if (
    video.readyState >= 2 &&
    video.currentTime !== lastVideoTime
  ) {
    lastVideoTime = video.currentTime;

    try {
      const results = handLandmarker.detectForVideo(
        video,
        performance.now()
      );

      processResults(results);
      updateFPS();

    } catch (error) {
      console.error("Detection error:", error);
      hint.textContent = "Detection error: " + error.message;
    }
  }

  animationId = requestAnimationFrame(detectFrame);
}

// Camera controls
async function startCamera() {
  if (running) return;

  startBtn.disabled = true;
  hint.textContent = "Requesting camera access...";

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera API unavailable. Use localhost or HTTPS.");
    }

    cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user"
      }
    });

    video.srcObject = cameraStream;
    await video.play();

    await loadAI();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    running = true;
    lastVideoTime = -1;

    cameraMessage.style.display = "none";
    video.style.display = "block";

    cameraStatus.textContent = "SYSTEM ONLINE";
    cameraStatusDot.classList.add("online");
    livePill.textContent = "● LIVE";
    livePill.classList.add("online");

    startBtn.disabled = true;
    stopBtn.disabled = false;

    hint.textContent =
      "AI tracking active. Keep hands visible and avoid overlapping them.";

    detectFrame();

  } catch (error) {
    console.error("GestureX startup error:", error);

    stopTracks();

    startBtn.disabled = false;
    stopBtn.disabled = true;

    cameraStatus.textContent = "SYSTEM ERROR";
    hint.textContent = "Error: " + error.message;
  }
}

function stopTracks() {
  if (cameraStream) {
    cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
  }

  video.srcObject = null;
}

function stopCamera() {
  running = false;

  if (animationId) {
    cancelAnimationFrame(animationId);
    animationId = null;
  }

  stopTracks();

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  video.style.display = "none";
  cameraMessage.style.display = "flex";

  totalCount.textContent = "0";
  handCount.textContent = "0";
  fpsElement.textContent = "0";
  confidenceElement.textContent = "0%";

  resultText.textContent = "Camera is stopped.";
  handDetails.textContent = "No hands detected yet.";

  cameraStatus.textContent = "SYSTEM READY";
  cameraStatusDot.classList.remove("online");

  livePill.textContent = "OFFLINE";
  livePill.classList.remove("online");

  startBtn.disabled = false;
  stopBtn.disabled = true;

  countHistory = [];
  confidenceHistory = [];
  frameTimes = [];

  lastFeedbackCount = -1;
  lastFeedbackHands = -1;

  hint.textContent = "Camera stopped. Click Start Camera to begin.";

  performanceFeedback.textContent =
    "Start the camera and show your hand. GestureX will give you feedback.";

  performanceLevel.textContent = "WAITING FOR ACTIVITY";
}

// Basic text feedback checker
// This checks typed text only; it does not listen to the microphone.
function checkUserMessage() {
  const message = userMessage.value.trim().toLowerCase();

  if (!message) {
    moderationResult.textContent = "Please write a message first.";
    return;
  }

  const flaggedWords = [
    "idiot",
    "stupid",
    "moron",
    "shut up",
    "hate you",
    "abuse",
    "gali",
    "bakwas"
  ];

  const containsInappropriate = flaggedWords.some(word =>
    message.includes(word)
  );

  if (containsInappropriate) {
    moderationResult.textContent =
      "Please keep your language respectful. You can express disagreement without insulting anyone.";
  } else {
    moderationResult.textContent =
      "Thanks for keeping the conversation respectful. Keep it positive!";
  }
}

// Events
startBtn.addEventListener("click", startCamera);
stopBtn.addEventListener("click", stopCamera);

checkMessageBtn.addEventListener("click", checkUserMessage);

userMessage.addEventListener("keydown", event => {
  if (event.key === "Enter") {
    checkUserMessage();
  }
});

window.addEventListener("beforeunload", stopTracks);
