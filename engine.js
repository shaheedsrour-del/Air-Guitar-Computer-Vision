// engine.js - strings, hand gestures and note synthesis.
// No DOM in this file, so it can be tested in Node.
// All geometry runs in a 1280-wide "reference" space, so the same
// thresholds work on any phone screen size.

export const CFG = {
  maxHands: 2,
  minHandSize: 18,
  handLostGrace: 0.25,

  pinchOn: 0.32,
  pinchOff: 0.48,
  pinchOnFrames: 2,
  pinchOffFrames: 3,

  maxStrings: 6,
  minStringLength: 80,
  duplicateTolerance: 30,
  newStringQuietTime: 0.35,

  pluckFingers: [8, 12, 16, 20],
  minPluckMove: 3,
  minPluckVelocity: 140,
  pluckCooldown: 0.12,
  velocityFullVolume: 1800,

  referenceFrequency: 110,
  minFrequency: 80,
  maxFrequency: 1000,

  vibrationDuration: 2.0,
  visualDecay: 2.2,
  visualWobbleHz: 11,
  vibrationAmplitude: 9,
};

export const SCALES = [
  { name: 'Free (no snapping)', pitchClasses: null },
  { name: 'A Minor Pentatonic', pitchClasses: [9, 0, 2, 4, 7] },
  { name: 'A Major Pentatonic', pitchClasses: [9, 11, 1, 4, 6] },
  { name: 'A Natural Minor', pitchClasses: [9, 11, 0, 2, 4, 5, 7] },
];

export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
const mid = (p, q) => [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2];

// ------------------------------------------------------------
// Geometry and music helpers
// ------------------------------------------------------------

// Where does the finger path p0->p1 cross the string a->b? [x, y] or null.
export function segmentCrossing(p0, p1, a, b, margin = 0.04) {
  const rx = p1[0] - p0[0], ry = p1[1] - p0[1];
  const sx = b[0] - a[0], sy = b[1] - a[1];
  const denom = rx * sy - ry * sx;
  if (Math.abs(denom) < 1e-9) return null;

  const qx = a[0] - p0[0], qy = a[1] - p0[1];
  const u = (qx * sy - qy * sx) / denom; // along the finger path
  const t = (qx * ry - qy * rx) / denom; // along the string

  if (u >= 0 && u <= 1 && t >= -margin && t <= 1 + margin) {
    return [p0[0] + u * rx, p0[1] + u * ry];
  }
  return null;
}

export function noteName(frequency) {
  const midi = Math.round(69 + 12 * Math.log2(frequency / 440));
  const names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
  return names[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);
}

export function snapToScale(frequency, pitchClasses) {
  const midi = 69 + 12 * Math.log2(frequency / 440);
  const center = Math.round(midi);
  let best = center;
  let bestDistance = Infinity;
  for (let n = center - 12; n <= center + 12; n++) {
    if (pitchClasses.includes(((n % 12) + 12) % 12)) {
      const d = Math.abs(n - midi);
      if (d < bestDistance) { bestDistance = d; best = n; }
    }
  }
  return 440 * Math.pow(2, (best - 69) / 12);
}

// ------------------------------------------------------------
// Adaptive smoothing (One-Euro filter)
// ------------------------------------------------------------

class LowPass {
  constructor() { this.y = null; }
  filter(x, alpha) {
    this.y = this.y === null ? x : alpha * x + (1 - alpha) * this.y;
    return this.y;
  }
}

class OneEuro2D {
  constructor(minCutoff = 1.0, beta = 0.02, dCutoff = 1.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.filt = [new LowPass(), new LowPass()];
    this.dfilt = [new LowPass(), new LowPass()];
    this.t = null;
    this.prev = null;
  }

  static alpha(cutoff, dt) {
    const tau = 1 / (2 * Math.PI * cutoff);
    return 1 / (1 + tau / dt);
  }

  filter(p, t) {
    if (this.t === null) {
      this.t = t;
      this.prev = p;
      this.filt[0].y = p[0];
      this.filt[1].y = p[1];
      return [p[0], p[1]];
    }
    const dt = Math.max(t - this.t, 1e-3);
    this.t = t;
    const out = [0, 0];
    for (let i = 0; i < 2; i++) {
      const rawDerivative = (p[i] - this.prev[i]) / dt;
      const derivative = this.dfilt[i].filter(rawDerivative, OneEuro2D.alpha(this.dCutoff, dt));
      const cutoff = this.minCutoff + this.beta * Math.abs(derivative);
      out[i] = this.filt[i].filter(p[i], OneEuro2D.alpha(cutoff, dt));
    }
    this.prev = p;
    return out;
  }
}

// ------------------------------------------------------------
// Hands
// ------------------------------------------------------------

// Keeps each hand's ID (0 or 1) stable by following wrist positions.
class HandIdentity {
  constructor() { this.last = new Map(); }

  assign(wrists, now) {
    for (const [id, v] of this.last) {
      if (now - v.t >= 0.8) this.last.delete(id);
    }
    const n = wrists.length;
    if (n === 0) return [];

    const options = n === 1 ? [[0], [1]] : [[0, 1], [1, 0]];
    let best = options[0];
    let bestCost = Infinity;
    for (const combo of options) {
      let cost = 0;
      combo.forEach((id, i) => {
        const prev = this.last.get(id);
        cost += prev ? dist(wrists[i], prev.pos) : 250;
      });
      if (cost < bestCost) { bestCost = cost; best = combo; }
    }
    best.forEach((id, i) => this.last.set(id, { pos: wrists[i], t: now }));
    return best;
  }
}

export class HandState {
  constructor() {
    this.lastSeen = -1e9;
    this.reset();
  }

  reset() {
    this.points = null;
    this.dt = null;
    this.pinching = false;
    this.onCount = 0;
    this.offCount = 0;
    this.pinchPoint = null;
    this.pinchFilter = new OneEuro2D(1.2, 0.015);
    this.tipFilters = {};
    for (const f of CFG.pluckFingers) this.tipFilters[f] = new OneEuro2D(4.0, 0.08);
    this.tips = {};
    this.prevTips = {};
  }

  update(points, now) {
    if (now - this.lastSeen > CFG.handLostGrace * 2) {
      this.reset();
    } else {
      this.dt = clamp(now - this.lastSeen, 1 / 240, 0.2);
    }
    this.points = points;

    const handSize = Math.max(dist(points[0], points[9]), dist(points[5], points[17]));
    const pinchRatio = dist(points[4], points[8]) / Math.max(handSize, 1);

    // Pinch with hysteresis + debounce: no flicker.
    if (!this.pinching) {
      this.onCount = pinchRatio < CFG.pinchOn ? this.onCount + 1 : 0;
      if (this.onCount >= CFG.pinchOnFrames) { this.pinching = true; this.offCount = 0; }
    } else {
      this.offCount = pinchRatio > CFG.pinchOff ? this.offCount + 1 : 0;
      if (this.offCount >= CFG.pinchOffFrames) { this.pinching = false; this.onCount = 0; }
    }

    this.pinchPoint = this.pinchFilter.filter(mid(points[4], points[8]), now);

    this.prevTips = this.tips;
    this.tips = {};
    for (const f of CFG.pluckFingers) this.tips[f] = this.tipFilters[f].filter(points[f], now);

    this.lastSeen = now;
  }

  present(now) { return now - this.lastSeen <= CFG.handLostGrace; }
  isPinching(now) { return this.pinching && this.present(now); }
}

// ------------------------------------------------------------
// String
// ------------------------------------------------------------

let nextStringId = 1;

export class GuitarString {
  constructor(start, end, screenWidth) {
    this.id = nextStringId++;
    this.start = start;
    this.end = end;
    this.screenWidth = screenWidth;
    this.created = 0;
    this.lastPluckTime = -1e9;
    this.vibrationStart = -1e9;
    this.vibrationStrength = 0;
    this.frequency = this.calculateFrequency();
  }

  get length() { return Math.max(dist(this.start, this.end), 1); }

  calculateFrequency() {
    return clamp(CFG.referenceFrequency * this.screenWidth / this.length,
      CFG.minFrequency, CFG.maxFrequency);
  }

  updateEndpoints(start, end) {
    this.start = start;
    this.end = end;
    this.frequency = this.calculateFrequency();
  }

  pluck(now, velocity) {
    if (now - this.created < CFG.newStringQuietTime) return false;
    if (now - this.lastPluckTime < CFG.pluckCooldown) return false;
    this.lastPluckTime = now;
    this.vibrationStart = now;
    this.vibrationStrength = clamp(velocity / CFG.velocityFullVolume, 0.15, 1);
    return true;
  }

  // Points of the string (reference space). Two points when still.
  shape(now) {
    const [sx, sy] = this.start;
    const [ex, ey] = this.end;
    const dx = ex - sx, dy = ey - sy;
    const length = Math.max(Math.hypot(dx, dy), 1);
    const nx = -dy / length, ny = dx / length;
    const elapsed = now - this.vibrationStart;

    let energy = 0;
    if (this.vibrationStrength > 0 && elapsed >= 0 && elapsed < CFG.vibrationDuration) {
      energy = this.vibrationStrength * Math.exp(-elapsed * CFG.visualDecay);
    }
    if (energy < 0.01) return [[sx, sy], [ex, ey]];

    const amp = CFG.vibrationAmplitude * energy *
      Math.cos(2 * Math.PI * CFG.visualWobbleHz * elapsed);
    const pts = [];
    for (let i = 0; i < 48; i++) {
      const t = i / 47;
      const env = Math.sin(Math.PI * t); // ends stay fixed
      pts.push([sx + dx * t + nx * amp * env, sy + dy * t + ny * amp * env]);
    }
    return pts;
  }
}

// ------------------------------------------------------------
// Engine
// ------------------------------------------------------------

export class GuitarEngine {
  constructor() {
    this.strings = [];
    this.preview = null;
    this.scaleIndex = 0;
    this.states = [new HandState(), new HandState()];
    this.identity = new HandIdentity();
    this.setView(1280, 720);
    this.toastText = '';
    this.toastUntil = 0;
    this.current = [];
    this.events = [];
  }

  // Strings live in reference space; `s` converts reference -> screen pixels.
  setView(width, height) {
    this.viewW = width;
    this.viewH = height;
    this.s = Math.max(Math.max(width, height) / 1280, 0.2);
    this.refW = width / this.s;
  }

  toast(text, now, duration = 2.2) {
    this.toastText = text;
    this.toastUntil = now + duration;
  }

  get scale() { return SCALES[this.scaleIndex]; }

  noteFrequency(guitarString) {
    const pc = this.scale.pitchClasses;
    return pc ? snapToScale(guitarString.frequency, pc) : guitarString.frequency;
  }

  clear(now) {
    this.strings = [];
    this.preview = null;
    this.toast('All strings cleared', now);
  }

  cycleScale(now) {
    this.scaleIndex = (this.scaleIndex + 1) % SCALES.length;
    this.toast(`Scale: ${this.scale.name}`, now);
  }

  // rawHands: array of hands, each 21 [x, y] points in screen pixels.
  // Returns events: {type:'locked'|'pluck', ...}
  update(rawHands, now) {
    this.events = [];

    const hands = rawHands
      .map((h) => h.map((p) => [p[0] / this.s, p[1] / this.s]))
      .filter((h) => Math.max(dist(h[0], h[9]), dist(h[5], h[17])) >= CFG.minHandSize)
      .sort((a, b) => a[0][0] - b[0][0])
      .slice(0, CFG.maxHands);

    const ids = this.identity.assign(hands.map((h) => h[0]), now);
    this.current = [];
    hands.forEach((points, i) => {
      const state = this.states[ids[i]];
      state.update(points, now);
      this.current.push(state);
    });

    this.updateCreation(now);
    this.detectPlucks(now);
    return this.events;
  }

  updateCreation(now) {
    const pinching = this.states.filter((st) => st.isPinching(now) && st.pinchPoint);

    if (pinching.length === 2) {
      pinching.sort((a, b) => a.pinchPoint[0] - b.pinchPoint[0]);
      const start = pinching[0].pinchPoint;
      const end = pinching[1].pinchPoint;

      if (!this.preview) {
        if (this.strings.length >= CFG.maxStrings) {
          this.toast(`Maximum ${CFG.maxStrings} strings. Tap Clear to start over.`, now);
          return;
        }
        this.preview = new GuitarString(start, end, this.refW);
      } else {
        this.preview.updateEndpoints(start, end);
      }
      return;
    }

    if (this.preview) this.finalizePreview(now);
  }

  finalizePreview(now) {
    const candidate = this.preview;
    this.preview = null;

    if (candidate.length < CFG.minStringLength) {
      this.toast('String too short. Pull your hands further apart.', now);
      return;
    }
    for (const ex of this.strings) {
      if (dist(ex.start, candidate.start) < CFG.duplicateTolerance &&
          dist(ex.end, candidate.end) < CFG.duplicateTolerance) {
        this.toast('A string is already there', now);
        return;
      }
    }

    candidate.created = now;
    this.strings.push(candidate);
    const frequency = this.noteFrequency(candidate);
    this.events.push({ type: 'locked', frequency });
    this.toast(`String locked: ${noteName(frequency)}`, now);
  }

  detectPlucks(now) {
    if (this.preview) return;

    for (const st of this.current) {
      if (st.pinching || st.dt === null) continue;

      for (const f of CFG.pluckFingers) {
        const tip = st.tips[f];
        const prev = st.prevTips[f];
        if (!tip || !prev) continue;

        const movement = dist(prev, tip);
        if (movement < CFG.minPluckMove) continue;
        const velocity = movement / st.dt;
        if (velocity < CFG.minPluckVelocity) continue;

        for (const s of this.strings) {
          const hit = segmentCrossing(prev, tip, s.start, s.end);
          if (!hit) continue;
          if (!s.pluck(now, velocity)) continue;

          this.events.push({
            type: 'pluck',
            frequency: this.noteFrequency(s),
            velocity,
            id: s.id,
            pan: clamp(hit[0] / this.refW, 0, 1),
          });
        }
      }
    }
  }
}

// ------------------------------------------------------------
// Karplus-Strong note synthesis (plucked string)
// ------------------------------------------------------------

export function synthesizeNote(frequency, sampleRate, options = {}) {
  const duration = options.duration ?? 4.0;
  const decayTime = options.decayTime ?? 2.2;
  const sustainTime = options.sustainTime ?? 5.0;
  const attackTime = 0.002;
  const fadeOutTime = 0.3;

  const count = Math.floor(sampleRate * duration);
  const delay = Math.max(2, Math.round(sampleRate / frequency - 0.5));
  const loopGain = Math.exp(-(delay / sampleRate) / sustainTime);

  // The noise burst is the "pick"; one smoothing pass warms the attack.
  const noise = new Float32Array(delay);
  for (let i = 0; i < delay; i++) noise[i] = Math.random() * 2 - 1;
  let current = new Float32Array(delay);
  let following = new Float32Array(delay);
  for (let i = 0; i < delay; i++) current[i] = 0.5 * (noise[i] + noise[(i - 1 + delay) % delay]);

  const out = new Float32Array(count);
  for (let start = 0; start < count; start += delay) {
    const n = Math.min(delay, count - start);
    for (let i = 0; i < n; i++) out[start + i] = current[i];

    for (let i = 0; i < delay - 1; i++) following[i] = 0.5 * (current[i] + current[i + 1]);
    following[delay - 1] = 0.5 * (current[delay - 1] + following[0]);
    for (let i = 0; i < delay; i++) following[i] *= loopGain;

    const swap = current; current = following; following = swap;
  }

  // Normalise by the loudest part of the attack so every pitch starts equally strong.
  const attackWindow = Math.min(count, Math.floor(sampleRate * 0.05));
  let peak = 0;
  for (let i = 0; i < attackWindow; i++) peak = Math.max(peak, Math.abs(out[i]));
  const norm = peak > 0 ? 1 / peak : 1;

  const attackSamples = Math.max(1, Math.floor(sampleRate * attackTime));
  const fadeSamples = Math.floor(sampleRate * fadeOutTime);
  for (let i = 0; i < count; i++) {
    let env = Math.exp(-(i / sampleRate) / decayTime);
    if (i < attackSamples) env *= i / attackSamples;
    if (i >= count - fadeSamples) env *= (count - 1 - i) / fadeSamples;
    out[i] = clamp(out[i] * norm * env * 0.9, -1, 1);
  }
  return out;
}
