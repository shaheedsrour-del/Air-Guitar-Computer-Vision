// app.js - camera, MediaPipe hand tracking, audio output, drawing and buttons.
import { FilesetResolver, HandLandmarker } from './vendor/vision_bundle.mjs';
import {
  GuitarEngine, CFG, HAND_CONNECTIONS, synthesizeNote, noteName,
} from './engine.js';

const $ = (id) => document.getElementById(id);
const stage = $('stage');
const g = stage.getContext('2d');
const video = $('cam');
const controls = $('controls');

const engine = new GuitarEngine();
const DEBUG = new URLSearchParams(location.search).has('debug');

const STEEL = '#cdd2d7';
const OUTLINE = '#232629';
const SIGNAL = '#6ee682';
const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';

const app = {
  started: false,
  landmarker: null,
  skeleton: true,
  manual: false,          // debug only: feed hands by hand instead of the camera
  w: 0,
  h: 0,
  fps: 0,
  lastDetect: 0,
  lastVideoTime: -1,
  detections: 0,
  detectFailed: false,
  cover: { ox: 0, oy: 0, dw: 1, dh: 1 },
  insets: { top: 0, right: 0, bottom: 0, left: 0 },
};

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const isNative = () => !!(window.Capacitor && window.Capacitor.isNativePlatform &&
                          window.Capacitor.isNativePlatform());

// ------------------------------------------------------------
// Audio
// ------------------------------------------------------------

class AudioOut {
  constructor() {
    this.ctx = null;
    this.cache = new Map();
    this.active = new Map();
  }

  // Must be called from a tap, or the browser keeps audio muted.
  init() {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) throw new Error('no-audio');
    this.ctx = new AC({ latencyHint: 'interactive' });

    this.master = this.ctx.createGain();
    this.master.gain.value = 0.9;
    const compressor = this.ctx.createDynamicsCompressor();
    this.master.connect(compressor);
    compressor.connect(this.ctx.destination);

    // iOS needs one sound started inside the tap to unlock audio.
    const unlock = this.ctx.createBufferSource();
    unlock.buffer = this.ctx.createBuffer(1, 1, this.ctx.sampleRate);
    unlock.connect(this.ctx.destination);
    unlock.start();
    if (this.ctx.resume) this.ctx.resume();
  }

  getBuffer(frequency) {
    const key = Math.round(frequency * 10) / 10;
    let buffer = this.cache.get(key);
    if (buffer) {
      this.cache.delete(key);
      this.cache.set(key, buffer);
      return buffer;
    }
    const data = synthesizeNote(frequency, this.ctx.sampleRate);
    buffer = this.ctx.createBuffer(1, data.length, this.ctx.sampleRate);
    buffer.copyToChannel(data, 0);
    this.cache.set(key, buffer);
    while (this.cache.size > 32) this.cache.delete(this.cache.keys().next().value);
    return buffer;
  }

  warmUp(frequency) {
    if (this.ctx) this.getBuffer(frequency);
  }

  play(frequency, velocity, id, pan) {
    if (!this.ctx) return;
    const level = clamp(velocity / CFG.velocityFullVolume, 0, 1);
    const volume = 0.3 + 0.7 * Math.pow(level, 0.7);
    const t = this.ctx.currentTime;

    // Plucking a string again softly ends its previous note.
    const previous = this.active.get(id);
    if (previous) {
      previous.gain.gain.cancelScheduledValues(t);
      previous.gain.gain.setTargetAtTime(0, t, 0.025);
      try { previous.source.stop(t + 0.25); } catch (e) { /* already stopped */ }
    }

    const source = this.ctx.createBufferSource();
    source.buffer = this.getBuffer(frequency);
    const gain = this.ctx.createGain();
    gain.gain.value = volume;
    source.connect(gain);

    let last = gain;
    if (this.ctx.createStereoPanner) {
      const panner = this.ctx.createStereoPanner();
      panner.pan.value = clamp(pan * 2 - 1, -1, 1) * 0.8;
      gain.connect(panner);
      last = panner;
    }
    last.connect(this.master);

    source.start();
    this.active.set(id, { source, gain });
    source.onended = () => {
      if (this.active.get(id) && this.active.get(id).source === source) this.active.delete(id);
      source.disconnect();
      gain.disconnect();
    };
  }

  stopAll() {
    if (!this.ctx) return;
    const t = this.ctx.currentTime;
    for (const { source, gain } of this.active.values()) {
      gain.gain.cancelScheduledValues(t);
      gain.gain.setTargetAtTime(0, t, 0.04);
      try { source.stop(t + 0.3); } catch (e) { /* already stopped */ }
    }
    this.active.clear();
  }
}

const audio = new AudioOut();

// ------------------------------------------------------------
// Camera + hand tracking
// ------------------------------------------------------------

async function createLandmarker() {
  const wasmPath = new URL('./vendor/wasm', import.meta.url).href;
  const modelPath = new URL('./models/hand_landmarker.bin', import.meta.url).href;
  const fileset = await FilesetResolver.forVisionTasks(wasmPath);

  const options = (delegate) => ({
    baseOptions: { modelAssetPath: modelPath, delegate },
    runningMode: 'VIDEO',
    numHands: CFG.maxHands,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    return await HandLandmarker.createFromOptions(fileset, options('GPU'));
  } catch (error) {
    console.warn('GPU hand tracking unavailable, using CPU.', error);
    return HandLandmarker.createFromOptions(fileset, options('CPU'));
  }
}

async function openCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
    audio: false,
  });
  video.srcObject = stream;
  await video.play();
  if (video.readyState < 2) {
    await new Promise((resolve) => { video.onloadeddata = resolve; });
  }
}

function friendlyError(error) {
  const name = error && error.name;
  if (error && error.message === 'insecure') {
    return 'The camera only works on pages opened with https. Open this app from its https link.';
  }
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera access is blocked. Allow the camera for this site in your browser or app settings, then tap Start playing again.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'No camera was found on this device.';
  }
  if (name === 'NotReadableError') {
    return 'The camera is being used by another app. Close that app, then tap Start playing again.';
  }
  return 'Could not start: ' + ((error && error.message) || 'unknown error') +
    '. Try Chrome on Android, then tap Start playing again.';
}

async function start() {
  const button = $('startBtn');
  const errorBox = $('error');
  errorBox.hidden = true;
  button.disabled = true;
  button.textContent = 'Loading hand tracking...';

  try {
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('insecure');
    }
    audio.init(); // inside the tap, before any await

    const [landmarker] = await Promise.all([createLandmarker(), openCamera()]);
    app.landmarker = landmarker;
    app.started = true;

    $('intro').hidden = true;
    controls.hidden = false;
    resize();
    requestWakeLock();

    const now = performance.now() / 1000;
    if (app.h > app.w) engine.toast('Turn your phone sideways to give your hands more room.', now, 6);
  } catch (error) {
    console.error(error);
    errorBox.textContent = friendlyError(error);
    errorBox.hidden = false;
    button.disabled = false;
    button.textContent = 'Try again';
    if (video.srcObject) {
      video.srcObject.getTracks().forEach((track) => track.stop());
      video.srcObject = null;
    }
  }
}

async function requestWakeLock() {
  try {
    if (navigator.wakeLock) await navigator.wakeLock.request('screen');
  } catch (e) { /* not important */ }
}

// ------------------------------------------------------------
// Frame loop
// ------------------------------------------------------------

function computeCover() {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return false;
  const k = Math.max(app.w / vw, app.h / vh);
  const dw = vw * k;
  const dh = vh * k;
  app.cover = { ox: (app.w - dw) / 2, oy: (app.h - dh) / 2, dw, dh };
  return true;
}

function handleEvents(events) {
  for (const event of events) {
    if (event.type === 'pluck') audio.play(event.frequency, event.velocity, event.id, event.pan);
    else if (event.type === 'locked') audio.warmUp(event.frequency);
  }
}

function processHands(handsPx, now) {
  handleEvents(engine.update(handsPx, now));
}

function detect(nowMs, now) {
  if (!app.started || app.manual) return;
  if (video.readyState < 2 || video.currentTime === app.lastVideoTime) return;
  app.lastVideoTime = video.currentTime;

  let result;
  try {
    result = app.landmarker.detectForVideo(video, nowMs);
  } catch (error) {
    console.error(error);
    if (!app.detectFailed) {
      app.detectFailed = true;
      engine.toast('Hand tracking stopped. Reload the page to try again.', now, 8);
    }
    return;
  }
  app.detections += 1;

  const { ox, oy, dw, dh } = app.cover;
  const hands = (result.landmarks || []).map((landmarks) =>
    landmarks.map((p) => [ox + (1 - p.x) * dw, oy + p.y * dh])); // mirrored, like a mirror

  const dt = now - app.lastDetect;
  app.lastDetect = now;
  if (dt > 0 && dt < 1) app.fps = app.fps ? 0.92 * app.fps + 0.08 / dt : 1 / dt;

  processHands(hands, now);
}

function frame() {
  requestAnimationFrame(frame);
  const nowMs = performance.now();
  const now = nowMs / 1000;
  computeCover();
  detect(nowMs, now);
  draw(now);
}

// ------------------------------------------------------------
// Drawing
// ------------------------------------------------------------

function roundRectPath(x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y);
  g.arcTo(x + w, y, x + w, y + h, r);
  g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r);
  g.arcTo(x, y, x + w, y, r);
  g.closePath();
}

function glassPanel(x, y, w, h) {
  roundRectPath(x, y, w, h, 10);
  g.fillStyle = 'rgba(16, 18, 21, 0.66)';
  g.fill();
  g.lineWidth = 1;
  g.strokeStyle = 'rgba(205, 210, 215, 0.25)';
  g.stroke();
}

function label(text, x, y, size = 13, color = '#eef1f3', align = 'left') {
  g.font = `500 ${size}px ${FONT}`;
  g.textAlign = align;
  g.textBaseline = 'alphabetic';
  g.lineWidth = 3;
  g.lineJoin = 'round';
  g.strokeStyle = 'rgba(0, 0, 0, 0.7)';
  g.strokeText(text, x, y);
  g.fillStyle = color;
  g.fillText(text, x, y);
}

function pill(text, cx, cy, size = 14) {
  g.font = `500 ${size}px ${FONT}`;
  const w = g.measureText(text).width + 28;
  const h = size + 18;
  glassPanel(cx - w / 2, cy - h / 2, w, h);
  g.fillStyle = '#eef1f3';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, cx, cy + 0.5);
}

function strokePath(points, color, width) {
  g.beginPath();
  points.forEach((p, i) => (i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])));
  g.strokeStyle = color;
  g.lineWidth = width;
  g.lineCap = 'round';
  g.lineJoin = 'round';
  g.stroke();
}

function drawVideo() {
  if (!video.videoWidth) {
    g.fillStyle = '#101215';
    g.fillRect(0, 0, app.w, app.h);
    return;
  }
  const { ox, oy, dw, dh } = app.cover;
  g.save();
  g.translate(ox + dw, oy);
  g.scale(-1, 1);
  g.drawImage(video, 0, 0, dw, dh);
  g.restore();
}

function drawSkeleton() {
  const s = engine.s;
  g.lineWidth = 1.5;
  g.strokeStyle = 'rgba(255, 255, 255, 0.4)';
  g.lineCap = 'round';
  for (const state of engine.current) {
    const pts = state.points;
    g.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      g.moveTo(pts[a][0] * s, pts[a][1] * s);
      g.lineTo(pts[b][0] * s, pts[b][1] * s);
    }
    g.stroke();
    g.fillStyle = 'rgba(255, 255, 255, 0.75)';
    for (const i of [4, 8, 12, 16, 20]) {
      g.beginPath();
      g.arc(pts[i][0] * s, pts[i][1] * s, 3, 0, Math.PI * 2);
      g.fill();
    }
  }
}

function drawString(guitarString, now, creating) {
  const s = engine.s;
  const points = guitarString.shape(now).map((p) => [p[0] * s, p[1] * s]);

  strokePath(points, OUTLINE, creating ? 6 : 5);
  strokePath(points, STEEL, creating ? 3 : 2);

  for (const end of [guitarString.start, guitarString.end]) {
    g.beginPath();
    g.arc(end[0] * s, end[1] * s, 6, 0, Math.PI * 2);
    g.fillStyle = OUTLINE;
    g.fill();
    g.beginPath();
    g.arc(end[0] * s, end[1] * s, 3.5, 0, Math.PI * 2);
    g.fillStyle = STEEL;
    g.fill();
  }

  // Note name, on the upper side of the string.
  const [sx, sy] = [guitarString.start[0] * s, guitarString.start[1] * s];
  const [ex, ey] = [guitarString.end[0] * s, guitarString.end[1] * s];
  const length = Math.max(Math.hypot(ex - sx, ey - sy), 1);
  let nx = -(ey - sy) / length;
  let ny = (ex - sx) / length;
  if (ny > 0) { nx = -nx; ny = -ny; }
  const pitch = engine.noteFrequency(guitarString);
  label(`${noteName(pitch)}  ${Math.round(pitch)} Hz`,
    (sx + ex) / 2 + nx * 18, (sy + ey) / 2 + ny * 18, 13, STEEL, 'center');
}

function drawHandMarkers(now) {
  const s = engine.s;
  for (const state of engine.current) {
    if (state.isPinching(now) && state.pinchPoint) {
      g.beginPath();
      g.arc(state.pinchPoint[0] * s, state.pinchPoint[1] * s, 9, 0, Math.PI * 2);
      g.lineWidth = 2;
      g.strokeStyle = '#eef1f3';
      g.stroke();
    } else if (state.tips[8]) {
      g.beginPath();
      g.arc(state.tips[8][0] * s, state.tips[8][1] * s, 4, 0, Math.PI * 2);
      g.fillStyle = 'rgba(238, 241, 243, 0.9)';
      g.fill();
    }
  }
}

function drawHud(now) {
  const { top, right, left } = app.insets;
  const x = 12 + left;
  const y = 12 + top;

  glassPanel(x, y, 214, 66);
  label('Strings', x + 12, y + 24, 13, '#8b929a');
  label(`${engine.strings.length} / ${CFG.maxStrings}`, x + 74, y + 24, 13);
  label('Scale', x + 12, y + 48, 13, '#8b929a');
  label(engine.scale.name, x + 74, y + 48, 13);

  // Hand indicators: green when a hand is in view.
  const hx = app.w - 14 - right;
  label('Hands', hx - 52, y + 18, 13, '#8b929a', 'right');
  [0, 1].forEach((id) => {
    g.beginPath();
    g.arc(hx - 34 + id * 22, y + 13, 7, 0, Math.PI * 2);
    g.fillStyle = engine.states[id].present(now) ? SIGNAL : '#50545a';
    g.fill();
  });
  if (app.fps) label(`${Math.round(app.fps)} fps`, hx, y + 40, 12, '#8b929a', 'right');

  if (engine.preview) {
    const pitch = engine.noteFrequency(engine.preview);
    pill(`Creating  ${noteName(pitch)}  ${Math.round(pitch)} Hz`, app.w / 2, y + 22);
  }

  const bottom = controls.hidden ? 0 : controls.offsetHeight;
  const py = app.h - bottom - 30;
  if (now < engine.toastUntil) {
    pill(engine.toastText, app.w / 2, py);
  } else if (!engine.strings.length && !engine.preview) {
    pill('Pinch thumb and index on both hands, pull apart, let go', app.w / 2, py, 13);
  }
}

function draw(now) {
  drawVideo();
  if (!app.started) return;
  if (app.skeleton) drawSkeleton();
  for (const s of engine.strings) drawString(s, now, false);
  if (engine.preview) drawString(engine.preview, now, true);
  drawHandMarkers(now);
  drawHud(now);
}

// ------------------------------------------------------------
// Layout
// ------------------------------------------------------------

function readInsets() {
  const probe = document.createElement('div');
  probe.style.cssText = 'position:fixed;visibility:hidden;padding:env(safe-area-inset-top) ' +
    'env(safe-area-inset-right) env(safe-area-inset-bottom) env(safe-area-inset-left)';
  document.body.append(probe);
  const cs = getComputedStyle(probe);
  app.insets = {
    top: parseFloat(cs.paddingTop) || 0,
    right: parseFloat(cs.paddingRight) || 0,
    bottom: parseFloat(cs.paddingBottom) || 0,
    left: parseFloat(cs.paddingLeft) || 0,
  };
  probe.remove();
}

function resize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const flipped = app.w && ((app.w > app.h) !== (w > h));

  stage.width = Math.round(w * dpr);
  stage.height = Math.round(h * dpr);
  stage.style.width = `${w}px`;
  stage.style.height = `${h}px`;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);

  app.w = w;
  app.h = h;
  readInsets();
  engine.setView(w, h);

  if (app.started && flipped) {
    engine.clear(performance.now() / 1000);
    audio.stopAll();
    engine.toast('Strings cleared after rotating', performance.now() / 1000);
  }
}

// ------------------------------------------------------------
// Buttons
// ------------------------------------------------------------

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(',')[1]);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function takePhoto() {
  const now = () => performance.now() / 1000;
  const blob = await new Promise((resolve) => stage.toBlob(resolve, 'image/png'));
  if (!blob) { engine.toast('Could not save the photo', now()); return; }
  const name = `air-guitar-${Date.now()}.png`;

  if (isNative()) {
    try {
      const Filesystem = window.Capacitor.registerPlugin('Filesystem');
      const Share = window.Capacitor.registerPlugin('Share');
      const saved = await Filesystem.writeFile({ path: name, data: await blobToBase64(blob), directory: 'CACHE' });
      await Share.share({ title: 'Air Guitar', files: [saved.uri] });
    } catch (error) {
      console.warn(error);
      engine.toast('Could not save the photo', now());
    }
    return;
  }

  const file = new File([blob], name, { type: 'image/png' });
  if (navigator.canShare && navigator.canShare({ files: [file] })) {
    try {
      await navigator.share({ files: [file], title: 'Air Guitar' });
      return;
    } catch (error) {
      if (error && error.name === 'AbortError') return;
    }
  }
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  engine.toast('Photo saved to your downloads', now());
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else document.documentElement.requestFullscreen({ navigationUI: 'hide' }).catch(() => {});
}

function wireButtons() {
  $('startBtn').addEventListener('click', start);

  $('clearBtn').addEventListener('click', () => {
    engine.clear(performance.now() / 1000);
    audio.stopAll();
  });
  $('scaleBtn').addEventListener('click', () => engine.cycleScale(performance.now() / 1000));
  $('skeletonBtn').addEventListener('click', (event) => {
    app.skeleton = !app.skeleton;
    event.currentTarget.setAttribute('aria-pressed', String(app.skeleton));
  });
  $('photoBtn').addEventListener('click', takePhoto);
  $('fullscreenBtn').addEventListener('click', toggleFullscreen);

  if (isNative() || !document.documentElement.requestFullscreen) $('fullscreenBtn').hidden = true;

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) {
      if (audio.ctx && audio.ctx.resume) audio.ctx.resume();
      if (app.started) requestWakeLock();
    }
  });
  window.addEventListener('resize', resize);
}

// ------------------------------------------------------------
// Intro: a single plucked string
// ------------------------------------------------------------

function setupIntroString() {
  const canvas = $('introString');
  const c = canvas.getContext('2d');
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let t0 = performance.now();
  let running = false;

  function size() {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.max(1, Math.round(rect.width * dpr));
    canvas.height = Math.max(1, Math.round(rect.height * dpr));
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function paint(elapsed) {
    const rect = canvas.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    const amp = reduceMotion ? 0 : 14 * Math.exp(-elapsed * 2.4) * Math.cos(2 * Math.PI * 9 * elapsed);
    c.clearRect(0, 0, w, h);
    c.beginPath();
    for (let i = 0; i <= 60; i++) {
      const t = i / 60;
      const x = 8 + (w - 16) * t;
      const y = h / 2 + amp * Math.sin(Math.PI * t);
      if (i) c.lineTo(x, y); else c.moveTo(x, y);
    }
    c.lineWidth = 2;
    c.strokeStyle = STEEL;
    c.lineCap = 'round';
    c.stroke();
    for (const x of [8, w - 8]) {
      c.beginPath();
      c.arc(x, h / 2, 4, 0, Math.PI * 2);
      c.fillStyle = STEEL;
      c.fill();
    }
  }

  function tick(ts) {
    const elapsed = (ts - t0) / 1000;
    paint(elapsed);
    if (elapsed < 2.6 && !$('intro').hidden) requestAnimationFrame(tick);
    else running = false;
  }

  function pluck() {
    t0 = performance.now();
    if (!running && !reduceMotion) { running = true; requestAnimationFrame(tick); }
  }

  size();
  paint(10);
  canvas.addEventListener('click', pluck);
  window.addEventListener('resize', () => { size(); paint(10); });
  setTimeout(pluck, 250);
}

// ------------------------------------------------------------
// Start-up
// ------------------------------------------------------------

resize();
wireButtons();
setupIntroString();
requestAnimationFrame(frame);

if ('serviceWorker' in navigator && !window.Capacitor && location.protocol.startsWith('http')) {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

if (DEBUG) {
  // Test hook: feed hands by hand instead of using the camera.
  window.__airGuitar = {
    engine, audio, app,
    feed(handsPx) {
      app.manual = true;
      processHands(handsPx, performance.now() / 1000);
    },
  };
}
