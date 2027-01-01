(() => {
  "use strict";

  const MODEL_URL = "./model/model.json";
  const CLASSES_URL = "./classes.json";
  const HIGH_SCORE_KEY = "sketchsense_high_score_v1";

  const GAME_ROUND_SECONDS = 30;
  const WIN_CONFIDENCE_THRESHOLD = 0.6;
  const DEFAULT_STROKE_WIDTH = 20;
  const MIN_STROKE_WIDTH = 8;
  const MAX_STROKE_WIDTH = 32;
  const ERASER_WIDTH_MULTIPLIER = 1.4;
  const CONTRAST_BOOST = 1.8;
  const INPUT_SIZE = 64;
  const BBOX_PADDING_RATIO = 0.08;

  const CLASS_EMOJIS = {
    apple: "🍎",
    bicycle: "🚲",
    car: "🚗",
    cat: "🐱",
    clock: "🕑",
    cloud: "☁️",
    crown: "👑",
    fish: "🐟",
    flower: "🌸",
    guitar: "🎸",
    house: "🏠",
    key: "🔑",
    star: "⭐",
    sun: "☀️",
    umbrella: "☂️",
    airplane: "✈️",
    book: "📖",
    butterfly: "🦋",
    camera: "📷",
    cup: "☕",
    diamond: "💎",
    eyeglasses: "👓",
    hamburger: "🍔",
    hat: "🎩",
    headphones: "🎧",
    "ice cream": "🍦",
    laptop: "💻",
    leaf: "🍃",
    lightning: "⚡",
    moon: "🌙",
    mountain: "⛰️",
    mushroom: "🍄",
    pizza: "🍕",
    sailboat: "⛵",
    scissors: "✂️",
    "smiley face": "😊",
    sword: "⚔️",
    tree: "🌳",
    watch: "⌚",
    wristwatch: "⌚",
    cactus: "🌵",
    castle: "🏰",
    cake: "🎂",
    tent: "⛺",
    spider: "🕷️",
  };

  // DOM elements
  const drawCanvas = document.getElementById("drawCanvas");
  const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
  const previewCanvas = document.getElementById("previewCanvas");
  const previewCtx = previewCanvas.getContext("2d");

  const canvasEmptyPrompt = document.getElementById("canvasEmptyPrompt");
  const canvasEmptyText = document.getElementById("canvasEmptyText");
  const penSizeLabel = document.getElementById("penSizeLabel");
  const penSizeSlider = document.getElementById("penSizeSlider");
  const penPreviewDot = document.getElementById("penPreviewDot");
  const penSizeValue = document.getElementById("penSizeValue");
  const eraserBtn = document.getElementById("eraserBtn");
  const undoBtn = document.getElementById("undoBtn");
  const redoBtn = document.getElementById("redoBtn");
  const clearBtn = document.getElementById("clearBtn");
  const strokeHint = document.getElementById("strokeHint");
  const modelStatus = document.getElementById("modelStatus");
  const modelStatusText = document.getElementById("modelStatusText");
  const topGuessBanner = document.getElementById("topGuessBanner");
  const predictionsList = document.getElementById("predictionsList");
  const predictionMeta = document.getElementById("predictionMeta");
  const classesTitle = document.getElementById("classesTitle");
  const classChips = document.getElementById("classChips");

  // Game Mode DOM
  const modeFreeBtn = document.getElementById("modeFreeBtn");
  const modeGameBtn = document.getElementById("modeGameBtn");
  const gameHud = document.getElementById("gameHud");
  const gamePromptEmoji = document.getElementById("gamePromptEmoji");
  const gamePromptWord = document.getElementById("gamePromptWord");
  const gameTimerText = document.getElementById("gameTimerText");
  const gameTimerBar = document.getElementById("gameTimerBar");
  const gameScoreEl = document.getElementById("gameScore");
  const gameHighScoreEl = document.getElementById("gameHighScore");
  const gameSkipBtn = document.getElementById("gameSkipBtn");
  const gameOverlay = document.getElementById("gameOverlay");
  const overlayEmoji = document.getElementById("overlayEmoji");
  const overlayTitle = document.getElementById("overlayTitle");
  const overlayMessage = document.getElementById("overlayMessage");
  const overlayActionBtn = document.getElementById("overlayActionBtn");

  // Offscreen canvases for clean preprocessing
  const squareCanvas = document.createElement("canvas");
  const squareCtx = squareCanvas.getContext("2d", { willReadFrequently: true });
  const midCanvas = document.createElement("canvas");
  midCanvas.width = INPUT_SIZE * 2;
  midCanvas.height = INPUT_SIZE * 2;
  const midCtx = midCanvas.getContext("2d");
  const tinyCanvas = document.createElement("canvas");
  tinyCanvas.width = INPUT_SIZE;
  tinyCanvas.height = INPUT_SIZE;
  const tinyCtx = tinyCanvas.getContext("2d", { willReadFrequently: true });

  // App state
  let model = null;
  let classes = [];
  let strokes = [];
  let redoStack = [];
  let currentStroke = null;
  let currentStrokeWidth = DEFAULT_STROKE_WIDTH;
  let activeTool = "pen"; // "pen" | "eraser"
  let activePointerId = null;
  let isDrawing = false;
  let predictionPending = false;
  let lastPredictions = [];

  // Game state
  let gameMode = false;
  let gameActive = false;
  let targetClass = null;
  let lastTargetClass = null;
  let score = 0;
  let highScore = loadHighScore();
  let roundDeadlineMs = 0;
  let timerRafId = null;
  let overlayNextAction = null;

  function loadHighScore() {
    try {
      const raw = window.localStorage.getItem(HIGH_SCORE_KEY);
      const parsed = Number.parseInt(raw || "0", 10);
      return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
    } catch {
      return 0;
    }
  }

  function saveHighScore(value) {
    try {
      window.localStorage.setItem(HIGH_SCORE_KEY, String(value));
    } catch {
      // Ignore storage quota / privacy mode errors
    }
  }

  function emojiFor(label) {
    return CLASS_EMOJIS[label] || "✏️";
  }

  function setStatus(state, text) {
    modelStatus.className = `status-pill is-${state}`;
    modelStatusText.textContent = text;
  }

  // ---------- Canvas Drawing ----------

  function resetCanvasSurface() {
    drawCtx.fillStyle = "#ffffff";
    drawCtx.fillRect(0, 0, drawCanvas.width, drawCanvas.height);
  }

  function resetPreviewSurface() {
    previewCtx.fillStyle = "#000000";
    previewCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  }

  function updatePenSizeUI(sizePx) {
    const clamped = Math.max(MIN_STROKE_WIDTH, Math.min(MAX_STROKE_WIDTH, Math.round(sizePx)));
    currentStrokeWidth = clamped;
    if (penSizeSlider) {
      penSizeSlider.value = String(clamped);
    }
    if (penSizeValue) {
      penSizeValue.textContent = `${clamped}px`;
    }
    if (penPreviewDot) {
      // Scale preview dot proportionally inside the 24px circular preview frame (6px..20px)
      const ratio = (clamped - MIN_STROKE_WIDTH) / (MAX_STROKE_WIDTH - MIN_STROKE_WIDTH);
      const dotPx = Math.round(6 + ratio * 14);
      penPreviewDot.style.width = `${dotPx}px`;
      penPreviewDot.style.height = `${dotPx}px`;
    }
  }

  function setTool(tool) {
    activeTool = tool === "eraser" ? "eraser" : "pen";
    const isEraser = activeTool === "eraser";
    if (eraserBtn) {
      eraserBtn.classList.toggle("is-active", isEraser);
      eraserBtn.setAttribute("aria-pressed", String(isEraser));
    }
    if (penSizeLabel) {
      penSizeLabel.textContent = isEraser ? "Eraser Size" : "Pen Size";
    }
    if (penSizeSlider) {
      penSizeSlider.setAttribute("aria-label", isEraser ? "Eraser Size" : "Pen Size");
    }
    if (penPreviewDot) {
      penPreviewDot.classList.toggle("is-eraser", isEraser);
    }
    drawCanvas.classList.toggle("is-eraser", isEraser);
    if (strokeHint) {
      strokeHint.textContent = isEraser
        ? "Eraser active — drag to erase"
        : "Draw with mouse or touch";
    }
  }

  function configureStrokeStyle(ctx, width, tool) {
    const color = tool === "eraser" ? "#ffffff" : "#000000";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  }

  function drawSingleStroke(ctx, stroke) {
    if (!stroke || !stroke.points || stroke.points.length === 0) return;
    const { points, width, tool = "pen" } = stroke;
    configureStrokeStyle(ctx, width, tool);

    if (points.length === 1) {
      ctx.beginPath();
      ctx.arc(points[0].x, points[0].y, width / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    ctx.beginPath();
    ctx.moveTo(points[0].x, points[0].y);
    for (let i = 1; i < points.length - 1; i++) {
      const midX = (points[i].x + points[i + 1].x) / 2;
      const midY = (points[i].y + points[i + 1].y) / 2;
      ctx.quadraticCurveTo(points[i].x, points[i].y, midX, midY);
    }
    const last = points[points.length - 1];
    ctx.lineTo(last.x, last.y);
    ctx.stroke();
  }

  function redrawAllStrokes() {
    resetCanvasSurface();
    for (const stroke of strokes) {
      drawSingleStroke(drawCtx, stroke);
    }
    if (currentStroke) {
      drawSingleStroke(drawCtx, currentStroke);
    }
    updateCanvasButtons();
  }

  function updateCanvasButtons() {
    const hasStrokes =
      strokes.length > 0 || (currentStroke && currentStroke.points && currentStroke.points.length > 0);
    undoBtn.disabled = strokes.length === 0;
    if (redoBtn) {
      redoBtn.disabled = redoStack.length === 0;
    }
    clearBtn.disabled = !hasStrokes;
    canvasEmptyPrompt.classList.toggle("is-hidden", hasStrokes);
  }

  function getCanvasPoint(event) {
    const rect = drawCanvas.getBoundingClientRect();
    const scaleX = drawCanvas.width / rect.width;
    const scaleY = drawCanvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  function handlePointerDown(event) {
    if (event.button !== undefined && event.button !== 0 && event.pointerType === "mouse") {
      return;
    }
    if (gameMode && !gameActive) {
      return;
    }
    event.preventDefault();
    drawCanvas.setPointerCapture(event.pointerId);
    activePointerId = event.pointerId;
    isDrawing = true;

    const pt = getCanvasPoint(event);
    const strokeWidth =
      activeTool === "eraser"
        ? Math.round(currentStrokeWidth * ERASER_WIDTH_MULTIPLIER)
        : currentStrokeWidth;
    redoStack = [];
    currentStroke = { tool: activeTool, width: strokeWidth, points: [pt] };
    drawSingleStroke(drawCtx, currentStroke);
    updateCanvasButtons();
  }

  function handlePointerMove(event) {
    if (!isDrawing || event.pointerId !== activePointerId || !currentStroke) {
      return;
    }
    event.preventDefault();
    const pt = getCanvasPoint(event);
    const prev = currentStroke.points[currentStroke.points.length - 1];
    const distSq = (pt.x - prev.x) ** 2 + (pt.y - prev.y) ** 2;
    if (distSq < 2.25) {
      return;
    }
    currentStroke.points.push(pt);
    redrawAllStrokes();
  }

  function finishStroke(event) {
    if (!isDrawing || (event && event.pointerId !== activePointerId)) {
      return;
    }
    if (event && drawCanvas.hasPointerCapture(event.pointerId)) {
      drawCanvas.releasePointerCapture(event.pointerId);
    }
    isDrawing = false;
    activePointerId = null;

    if (currentStroke && currentStroke.points.length > 0) {
      strokes.push(currentStroke);
      currentStroke = null;
      redrawAllStrokes();
      runPrediction();
    }
  }

  function clearDrawing(resetPredictions = true) {
    strokes = [];
    redoStack = [];
    currentStroke = null;
    isDrawing = false;
    activePointerId = null;
    redrawAllStrokes();
    resetPreviewSurface();
    if (resetPredictions) {
      renderIdlePredictions();
    }
  }

  function undoLastStroke() {
    if (strokes.length === 0) return;
    const removed = strokes.pop();
    redoStack.push(removed);
    redrawAllStrokes();
    if (strokes.length === 0) {
      resetPreviewSurface();
      renderIdlePredictions();
    } else {
      runPrediction();
    }
  }

  function redoLastStroke() {
    if (redoStack.length === 0) return;
    const restored = redoStack.pop();
    strokes.push(restored);
    redrawAllStrokes();
    runPrediction();
  }

  // ---------- Preprocessing Pipeline ----------
  // 1. Find tight bounding box of dark strokes on white canvas
  // 2. Pad bounding box into a centered square with white background (~4px margin at 64x64)
  // 3. Resize smoothly to 64x64 via 128x128 intermediate step
  // 4. Invert colors (white stroke on black background), boost contrast, & normalize to [0, 1]

  function preprocessCanvas() {
    const width = drawCanvas.width;
    const height = drawCanvas.height;
    const imgData = drawCtx.getImageData(0, 0, width, height);
    const data = imgData.data;

    let minX = width;
    let minY = height;
    let maxX = -1;
    let maxY = -1;

    for (let y = 0; y < height; y++) {
      const rowOffset = y * width * 4;
      for (let x = 0; x < width; x++) {
        const idx = rowOffset + x * 4;
        // Drawn strokes are black on white; treat pixels darker than 245 as ink
        if (data[idx] < 245 || data[idx + 1] < 245 || data[idx + 2] < 245) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    if (maxX < minX || maxY < minY) {
      return null;
    }

    const bboxW = maxX - minX + 1;
    const bboxH = maxY - minY + 1;
    const maxSide = Math.max(bboxW, bboxH);
    const pad = Math.max(4, Math.round(maxSide * BBOX_PADDING_RATIO));
    const squareSize = maxSide + pad * 2;

    squareCanvas.width = squareSize;
    squareCanvas.height = squareSize;
    squareCtx.fillStyle = "#ffffff";
    squareCtx.fillRect(0, 0, squareSize, squareSize);

    const offsetX = Math.floor((squareSize - bboxW) / 2);
    const offsetY = Math.floor((squareSize - bboxH) / 2);
    squareCtx.drawImage(
      drawCanvas,
      minX,
      minY,
      bboxW,
      bboxH,
      offsetX,
      offsetY,
      bboxW,
      bboxH
    );

    // Two-step smooth downsampling prevents thin stroke dropouts
    midCtx.fillStyle = "#ffffff";
    midCtx.fillRect(0, 0, midCanvas.width, midCanvas.height);
    midCtx.imageSmoothingEnabled = true;
    midCtx.imageSmoothingQuality = "high";
    midCtx.drawImage(squareCanvas, 0, 0, squareSize, squareSize, 0, 0, midCanvas.width, midCanvas.height);

    tinyCtx.fillStyle = "#ffffff";
    tinyCtx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
    tinyCtx.imageSmoothingEnabled = true;
    tinyCtx.imageSmoothingQuality = "high";
    tinyCtx.drawImage(midCanvas, 0, 0, midCanvas.width, midCanvas.height, 0, 0, INPUT_SIZE, INPUT_SIZE);

    const tinyData = tinyCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data;
    const normalized = new Float32Array(INPUT_SIZE * INPUT_SIZE);
    const previewImage = previewCtx.createImageData(INPUT_SIZE, INPUT_SIZE);

    for (let i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
      const p = i * 4;
      const gray = (tinyData[p] + tinyData[p + 1] + tinyData[p + 2]) / 3;
      // Invert to white-on-black, normalize to [0, 1], and boost stroke intensity to match Quick, Draw! .npy
      const rawNorm = Math.max(0, Math.min(1, (255 - gray) / 255.0));
      const boosted = Math.min(1.0, rawNorm * CONTRAST_BOOST);
      normalized[i] = boosted;

      const previewVal = Math.round(boosted * 255);
      previewImage.data[p] = previewVal;
      previewImage.data[p + 1] = previewVal;
      previewImage.data[p + 2] = previewVal;
      previewImage.data[p + 3] = 255;
    }

    previewCtx.putImageData(previewImage, 0, 0);
    return normalized;
  }

  // ---------- Inference & Predictions UI ----------

  function initPredictionsList() {
    predictionsList.innerHTML = "";
    for (let i = 0; i < 5; i++) {
      const li = document.createElement("li");
      li.className = "prediction-row";
      li.dataset.rank = String(i + 1);
      li.innerHTML = `
        <div class="prediction-row-header">
          <span class="prediction-name">
            <span class="prediction-rank">${i + 1}</span>
            <span class="prediction-emoji" aria-hidden="true">—</span>
            <span class="prediction-label">—</span>
          </span>
          <span class="prediction-pct">0.0%</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill"></div>
        </div>
      `;
      predictionsList.appendChild(li);
    }
  }

  function renderIdlePredictions() {
    lastPredictions = [];
    topGuessBanner.className = "top-guess-banner is-idle";
    topGuessBanner.innerHTML = `<span class="top-guess-label">Waiting for your first stroke…</span>`;
    predictionMeta.textContent = "Updates automatically after each stroke";

    const rows = predictionsList.querySelectorAll(".prediction-row");
    rows.forEach((row) => {
      row.classList.remove("is-top", "is-target", "is-win");
      row.querySelector(".prediction-emoji").textContent = "—";
      row.querySelector(".prediction-label").textContent = "—";
      row.querySelector(".prediction-pct").textContent = "0.0%";
      row.querySelector(".bar-fill").style.width = "0%";
    });

    highlightActiveChip(null);
  }

  function renderPredictions(top5, elapsedMs) {
    lastPredictions = top5;
    const best = top5[0];
    const isWinHit =
      gameMode &&
      targetClass &&
      best.label === targetClass &&
      best.prob > WIN_CONFIDENCE_THRESHOLD;

    if (isWinHit) {
      topGuessBanner.className = "top-guess-banner is-win";
      topGuessBanner.innerHTML = `
        <span>🎉 I see ${emojiFor(best.label)} <strong>${best.label}</strong>!</span>
        <span class="top-guess-pct">${(best.prob * 100).toFixed(1)}%</span>
      `;
    } else if (best.prob >= 0.5) {
      topGuessBanner.className = "top-guess-banner is-confident";
      topGuessBanner.innerHTML = `
        <span>I see ${emojiFor(best.label)} <strong>${best.label}</strong></span>
        <span class="top-guess-pct">${(best.prob * 100).toFixed(1)}%</span>
      `;
    } else {
      topGuessBanner.className = "top-guess-banner";
      topGuessBanner.innerHTML = `
        <span>Looks like ${emojiFor(best.label)} <strong>${best.label}</strong>?</span>
        <span class="top-guess-pct">${(best.prob * 100).toFixed(1)}%</span>
      `;
    }

    predictionMeta.textContent = `Predicted in ${elapsedMs.toFixed(1)} ms`;

    const rows = predictionsList.querySelectorAll(".prediction-row");
    top5.forEach((item, idx) => {
      const row = rows[idx];
      if (!row) return;
      const pct = (item.prob * 100).toFixed(1);
      row.classList.toggle("is-top", idx === 0);
      row.classList.toggle("is-target", gameMode && item.label === targetClass);
      row.classList.toggle("is-win", idx === 0 && isWinHit);
      row.querySelector(".prediction-emoji").textContent = emojiFor(item.label);
      row.querySelector(".prediction-label").textContent = item.label;
      row.querySelector(".prediction-pct").textContent = `${pct}%`;
      row.querySelector(".bar-fill").style.width = `${Math.max(1, item.prob * 100)}%`;
    });

    highlightActiveChip(best.label);
  }

  function renderClassChips() {
    if (classesTitle) {
      classesTitle.textContent = `${classes.length} Recognized Classes`;
    }
    if (canvasEmptyText) {
      canvasEmptyText.textContent = `Sketch anything from the ${classes.length} categories`;
    }
    classChips.innerHTML = "";
    for (const label of classes) {
      const chip = document.createElement("span");
      chip.className = "class-chip";
      chip.dataset.label = label;
      chip.textContent = `${emojiFor(label)} ${label}`;
      classChips.appendChild(chip);
    }
  }

  function highlightActiveChip(activeLabel) {
    const chips = classChips.querySelectorAll(".class-chip");
    chips.forEach((chip) => {
      chip.classList.toggle("is-active", Boolean(activeLabel) && chip.dataset.label === activeLabel);
    });
  }

  async function runPrediction() {
    if (!model || classes.length === 0 || predictionPending) {
      return;
    }

    const inputData = preprocessCanvas();
    if (!inputData) {
      resetPreviewSurface();
      renderIdlePredictions();
      return;
    }

    predictionPending = true;
    const t0 = performance.now();

    let outputTensor = null;
    try {
      outputTensor = tf.tidy(() => {
        const inputTensor = tf.tensor4d(inputData, [1, INPUT_SIZE, INPUT_SIZE, 1]);
        return model.predict(inputTensor);
      });
      const probs = await outputTensor.data();
      const elapsedMs = performance.now() - t0;

      const ranked = classes
        .map((label, idx) => ({ label, prob: probs[idx] || 0 }))
        .sort((a, b) => b.prob - a.prob)
        .slice(0, 5);

      renderPredictions(ranked, elapsedMs);
      checkGameWin(ranked);
    } catch (err) {
      console.error("Prediction error:", err);
      setStatus("error", "Prediction failed");
    } finally {
      if (outputTensor) {
        outputTensor.dispose();
      }
      predictionPending = false;
    }
  }

  // ---------- Game Mode ----------

  function pickRandomTarget() {
    if (classes.length === 0) return null;
    if (classes.length === 1) return classes[0];
    let candidate = classes[Math.floor(Math.random() * classes.length)];
    let guard = 0;
    while (candidate === lastTargetClass && guard < 10) {
      candidate = classes[Math.floor(Math.random() * classes.length)];
      guard++;
    }
    lastTargetClass = candidate;
    return candidate;
  }

  function stopTimer() {
    if (timerRafId !== null) {
      cancelAnimationFrame(timerRafId);
      timerRafId = null;
    }
  }

  function updateScoreDisplay() {
    gameScoreEl.textContent = String(score);
    gameHighScoreEl.textContent = String(highScore);
  }

  function updateTimerDisplay(remainingSec) {
    const clamped = Math.max(0, remainingSec);
    const pct = (clamped / GAME_ROUND_SECONDS) * 100;
    gameTimerText.textContent = `${clamped.toFixed(1)}s`;
    gameTimerBar.style.width = `${pct}%`;

    const isDanger = clamped <= 5;
    const isWarning = !isDanger && clamped <= 10;
    gameTimerText.classList.toggle("is-warning", isWarning);
    gameTimerText.classList.toggle("is-danger", isDanger);
    gameTimerBar.classList.toggle("is-warning", isWarning);
    gameTimerBar.classList.toggle("is-danger", isDanger);
  }

  function hideOverlay() {
    gameOverlay.classList.add("hidden");
    overlayNextAction = null;
  }

  function showOverlay({ emoji, title, message, buttonLabel, onAction }) {
    overlayEmoji.textContent = emoji;
    overlayTitle.textContent = title;
    overlayMessage.textContent = message;
    overlayActionBtn.textContent = buttonLabel;
    overlayNextAction = onAction;
    gameOverlay.classList.remove("hidden");
  }

  function startNewRound() {
    if (!gameMode || classes.length === 0) return;
    stopTimer();
    hideOverlay();
    setTool("pen");
    clearDrawing(true);

    targetClass = pickRandomTarget();
    gamePromptEmoji.textContent = emojiFor(targetClass);
    gamePromptWord.textContent = targetClass;
    updateScoreDisplay();

    gameActive = true;
    roundDeadlineMs = performance.now() + GAME_ROUND_SECONDS * 1000;
    updateTimerDisplay(GAME_ROUND_SECONDS);

    const tick = () => {
      if (!gameMode || !gameActive) return;
      const remaining = (roundDeadlineMs - performance.now()) / 1000;
      if (remaining <= 0) {
        updateTimerDisplay(0);
        handleRoundTimeout();
        return;
      }
      updateTimerDisplay(remaining);
      timerRafId = requestAnimationFrame(tick);
    };
    timerRafId = requestAnimationFrame(tick);
  }

  function checkGameWin(top5) {
    if (!gameMode || !gameActive || !targetClass || !top5.length) {
      return;
    }
    const top1 = top5[0];
    if (top1.label === targetClass && top1.prob > WIN_CONFIDENCE_THRESHOLD) {
      gameActive = false;
      stopTimer();

      score += 1;
      let newRecord = false;
      if (score > highScore) {
        highScore = score;
        saveHighScore(highScore);
        newRecord = true;
      }
      updateScoreDisplay();

      const pct = (top1.prob * 100).toFixed(1);
      showOverlay({
        emoji: newRecord ? "🏆" : "🎉",
        title: newRecord ? "New High Score!" : "Nailed it!",
        message: `Spotted "${targetClass}" at ${pct}% confidence. Score: ${score} (Best: ${highScore}).`,
        buttonLabel: "Next Doodle →",
        onAction: () => startNewRound(),
      });
    }
  }

  function handleRoundTimeout() {
    gameActive = false;
    stopTimer();
    const finalScore = score;

    showOverlay({
      emoji: "⏰",
      title: "Time's up!",
      message: `Couldn't spot "${targetClass}" above 60% in time. Final Score: ${finalScore} · Best: ${highScore}.`,
      buttonLabel: "Play Again",
      onAction: () => {
        score = 0;
        startNewRound();
      },
    });
  }

  function setGameMode(enabled) {
    gameMode = enabled;
    modeFreeBtn.classList.toggle("is-active", !enabled);
    modeFreeBtn.setAttribute("aria-pressed", String(!enabled));
    modeGameBtn.classList.toggle("is-active", enabled);
    modeGameBtn.setAttribute("aria-pressed", String(enabled));
    gameHud.classList.toggle("hidden", !enabled);

    stopTimer();
    hideOverlay();

    if (enabled) {
      score = 0;
      updateScoreDisplay();
      if (model && classes.length > 0) {
        startNewRound();
      }
    } else {
      gameActive = false;
      targetClass = null;
      clearDrawing(true);
    }
  }

  // ---------- Startup & Model Loading ----------

  async function initTfBackend() {
    try {
      await tf.setBackend("webgl");
      await tf.ready();
    } catch (webglErr) {
      console.warn("WebGL backend unavailable, falling back to CPU:", webglErr);
      await tf.setBackend("cpu");
      await tf.ready();
    }
  }

  async function initApp() {
    updatePenSizeUI(DEFAULT_STROKE_WIDTH);
    setTool("pen");
    resetCanvasSurface();
    resetPreviewSurface();
    initPredictionsList();
    renderIdlePredictions();
    updateScoreDisplay();

    setStatus("loading", "Loading model…");

    try {
      await initTfBackend();

      const [classesResp, loadedModel] = await Promise.all([
        fetch(CLASSES_URL).then((res) => {
          if (!res.ok) throw new Error(`Failed to fetch classes.json (${res.status})`);
          return res.json();
        }),
        tf.loadLayersModel(MODEL_URL),
      ]);

      classes = classesResp;
      model = loadedModel;
      renderClassChips();

      // Warm up WebGL/CPU shader pipeline once (with automatic CPU fallback if WebGL fails)
      try {
        tf.tidy(() => {
          const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 1]);
          model.predict(dummy);
        });
      } catch (warmupErr) {
        if (tf.getBackend() !== "cpu") {
          console.warn("WebGL warm-up failed, switching to CPU backend:", warmupErr);
          await tf.setBackend("cpu");
          await tf.ready();
          tf.tidy(() => {
            const dummy = tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 1]);
            model.predict(dummy);
          });
        } else {
          throw warmupErr;
        }
      }

      setStatus("ready", `Model ready (${classes.length} classes)`);

      if (gameMode) {
        startNewRound();
      }
    } catch (err) {
      console.error("Failed to initialize SketchSense model:", err);
      setStatus("error", "Model failed to load");
      topGuessBanner.className = "top-guess-banner is-idle";
      topGuessBanner.innerHTML = `<span class="top-guess-label">Could not load ./model/model.json. Serve web/ over HTTP.</span>`;
    }
  }

  // ---------- Event Listeners ----------

  drawCanvas.addEventListener("pointerdown", handlePointerDown);
  drawCanvas.addEventListener("pointermove", handlePointerMove);
  drawCanvas.addEventListener("pointerup", finishStroke);
  drawCanvas.addEventListener("pointercancel", finishStroke);

  if (penSizeSlider) {
    penSizeSlider.addEventListener("input", (event) => {
      updatePenSizeUI(Number(event.target.value));
    });
  }

  if (eraserBtn) {
    eraserBtn.addEventListener("click", () => {
      setTool(activeTool === "eraser" ? "pen" : "eraser");
    });
  }

  undoBtn.addEventListener("click", undoLastStroke);
  if (redoBtn) {
    redoBtn.addEventListener("click", redoLastStroke);
  }
  clearBtn.addEventListener("click", () => clearDrawing(true));

  modeFreeBtn.addEventListener("click", () => setGameMode(false));
  modeGameBtn.addEventListener("click", () => setGameMode(true));

  gameSkipBtn.addEventListener("click", () => {
    if (gameMode) {
      startNewRound();
    }
  });

  overlayActionBtn.addEventListener("click", () => {
    if (typeof overlayNextAction === "function") {
      overlayNextAction();
    }
  });

  window.addEventListener("keydown", (event) => {
    const key = event.key.toLowerCase();
    if ((event.ctrlKey || event.metaKey) && key === "z") {
      event.preventDefault();
      if (event.shiftKey) {
        redoLastStroke();
      } else {
        undoLastStroke();
      }
    } else if ((event.ctrlKey || event.metaKey) && key === "y") {
      event.preventDefault();
      redoLastStroke();
    } else if (event.key === "Escape") {
      if (!gameOverlay.classList.contains("hidden") && typeof overlayNextAction === "function") {
        overlayNextAction();
      } else {
        clearDrawing(true);
      }
    }
  });

  initApp();
})();
