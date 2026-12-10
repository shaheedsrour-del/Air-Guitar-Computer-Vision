"""
VIRTUAL AIR GUITAR
==================
Pinch with BOTH hands, pull apart, release  -> a string is locked in place.
Move any finger across a string                -> it plays.

Keys:  Q quit | C clear | S scale | H skeleton | F fullscreen | P photo
"""

import itertools
import math
import os
import threading
import time
import urllib.request
from collections import OrderedDict

import cv2
import mediapipe as mp
import numpy as np
import pygame

# ============================================================
# CONFIGURATION
# ============================================================

WINDOW_NAME = "Virtual Air Guitar"

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- Hand tracking -------------------------------------------------
MAX_HANDS = 2                   # the app is built for exactly two hands
MODEL_COMPLEXITY = 1            # classic MediaPipe only: 0 = fastest, 1 = more accurate
DETECTION_CONFIDENCE = 0.55
TRACKING_CONFIDENCE = 0.50
MIN_HAND_SIZE_PX = 18           # ignore tiny false detections
HAND_LOST_GRACE = 0.25          # seconds a hand may vanish without losing its state

# Newer MediaPipe versions need this model file. It is downloaded once
# and saved next to this script.
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# --- Pinch (hysteresis = stable, no flicker) -----------------------
PINCH_ON = 0.32                 # pinch starts below this (relative to hand size)
PINCH_OFF = 0.48                # pinch ends above this
PINCH_ON_FRAMES = 2
PINCH_OFF_FRAMES = 3

# --- Strings -------------------------------------------------------
MAX_STRINGS = 6
MIN_STRING_LENGTH = 80          # px, shorter strings are discarded
DUPLICATE_TOLERANCE = 30        # px, avoids stacking two identical strings
NEW_STRING_QUIET_TIME = 0.35    # no accidental pluck right after locking

# --- Plucking ------------------------------------------------------
PLUCK_FINGERS = (8, 12, 16, 20)  # index, middle, ring, pinky (strumming works!)
MIN_PLUCK_MOVE = 3.0             # px per frame
MIN_PLUCK_VELOCITY = 140.0       # px per second
PLUCK_COOLDOWN = 0.12
VELOCITY_FOR_FULL_VOLUME = 1800.0

# --- Pitch ---------------------------------------------------------
REFERENCE_FREQUENCY = 110.0
MIN_FREQUENCY = 80.0
MAX_FREQUENCY = 1000.0

SCALES = [
    ("Free (no snapping)", None),
    ("A Minor Pentatonic", [9, 0, 2, 4, 7]),
    ("A Major Pentatonic", [9, 11, 1, 4, 6]),
    ("A Natural Minor", [9, 11, 0, 2, 4, 5, 7]),
]

# --- Sound shaping -------------------------------------------------
AUDIO_SAMPLE_RATE = 44100
NOTE_DURATION = 4.5
NOTE_DECAY_TIME = 2.2
STRING_SUSTAIN_TIME = 5.0
ATTACK_TIME = 0.002
FADE_OUT_TIME = 0.30
MIN_NOTE_VOLUME = 0.30
RETRIGGER_FADE_MS = 80
SOUND_CACHE_SIZE = 48

# --- String motion (visible vibration only; no glow or bloom) ------
VIBRATION_DURATION = 2.0
VISUAL_DECAY_RATE = 2.2
VISUAL_WOBBLE_HZ = 11.0
VIBRATION_AMPLITUDE = 6.0

FONT = cv2.FONT_HERSHEY_DUPLEX

# ============================================================
# COLORS (BGR)
# ============================================================

ACCENT = (190, 196, 202)
ACCENT_DIM = (115, 121, 128)
WHITE = (245, 245, 245)
STRING_COLOR = (205, 210, 215)
STRING_OUTLINE = (35, 38, 42)

# ============================================================
# GEOMETRY / MUSIC HELPERS
# ============================================================


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def midpoint(p1, p2):
    return ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)


def segment_crossing(p0, p1, a, b, margin=0.04):
    """
    Where does the finger path p0->p1 cross the string a->b?
    Returns the crossing point or None. Works at any finger speed,
    and the string is extended slightly (margin) so edge hits still count.
    """

    rx, ry = p1[0] - p0[0], p1[1] - p0[1]
    sx, sy = b[0] - a[0], b[1] - a[1]

    denom = rx * sy - ry * sx

    if abs(denom) < 1e-9:
        return None

    qx, qy = a[0] - p0[0], a[1] - p0[1]

    u = (qx * sy - qy * sx) / denom      # position along the finger path
    t = (qx * ry - qy * rx) / denom      # position along the string

    if 0.0 <= u <= 1.0 and -margin <= t <= 1.0 + margin:
        return (p0[0] + u * rx, p0[1] + u * ry)

    return None


def note_name(frequency):
    midi = round(69 + 12 * math.log2(frequency / 440.0))
    names = ["C", "C#", "D", "D#", "E", "F",
             "F#", "G", "G#", "A", "A#", "B"]
    return f"{names[midi % 12]}{midi // 12 - 1}"


def snap_to_scale(frequency, pitch_classes):
    midi = 69 + 12 * math.log2(frequency / 440.0)
    center = round(midi)

    candidates = [
        n for n in range(center - 12, center + 13)
        if n % 12 in pitch_classes
    ]

    nearest = min(candidates, key=lambda n: abs(n - midi))

    return 440.0 * (2 ** ((nearest - 69) / 12))


# ============================================================
# DRAWING HELPERS
# ============================================================


def put_text(frame, text, org, scale=0.5, color=WHITE, thickness=1):
    cv2.putText(frame, text, org, FONT, scale, (0, 0, 0),
                thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, org, FONT, scale, color,
                thickness, cv2.LINE_AA)


def text_size(text, scale=0.5, thickness=1):
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    return w, h


def glass_rect(frame, p1, p2, alpha=0.55, fill=(18, 16, 14),
               border=None, thickness=1):
    """Semi-transparent dark 'glass' panel."""

    h, w = frame.shape[:2]

    x1 = int(clamp(p1[0], 0, w - 1))
    y1 = int(clamp(p1[1], 0, h - 1))
    x2 = int(clamp(p2[0], 0, w - 1))
    y2 = int(clamp(p2[1], 0, h - 1))

    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]

    roi[:] = cv2.addWeighted(
        roi, 1.0 - alpha,
        np.full_like(roi, fill), alpha, 0
    )

    if border is not None:
        cv2.rectangle(frame, (x1, y1), (x2, y2),
                      border, thickness, cv2.LINE_AA)


def draw_pill(frame, text, center, accent, scale=0.5):
    tw, th = text_size(text, scale)
    pad = 9

    x = int(center[0] - tw / 2)
    y = int(center[1] + th / 2)

    glass_rect(frame,
               (x - pad, y - th - pad + 2),
               (x + tw + pad, y + pad),
               alpha=0.62, border=accent)

    cv2.putText(frame, text, (x, y), FONT, scale,
                WHITE, 1, cv2.LINE_AA)


# ============================================================
# ADAPTIVE SMOOTHING (One-Euro filter)
# ============================================================
# Slow movement -> heavy smoothing (no jitter).
# Fast movement -> light smoothing (no lag). Perfect for plucking.


class LowPass:

    def __init__(self):
        self.y = None

    def __call__(self, x, alpha):
        self.y = x if self.y is None else alpha * x + (1 - alpha) * self.y
        return self.y


class OneEuro2D:

    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

        self.filt = [LowPass(), LowPass()]
        self.dfilt = [LowPass(), LowPass()]

        self.t = None
        self.prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, p, t):

        if self.t is None:
            self.t = t
            self.prev = p
            self.filt[0].y, self.filt[1].y = p
            return p

        dt = max(t - self.t, 1e-3)

        self.t = t

        out = []

        for i in range(2):

            raw_derivative = (p[i] - self.prev[i]) / dt

            derivative = self.dfilt[i](
                raw_derivative, self._alpha(self.d_cutoff, dt)
            )

            cutoff = self.min_cutoff + self.beta * abs(derivative)

            out.append(self.filt[i](p[i], self._alpha(cutoff, dt)))

        self.prev = p

        return (out[0], out[1])


# ============================================================
# CAMERA (threaded, low latency, auto-reconnect)
# ============================================================


class CameraStream:

    def __init__(self, index, width, height):
        self.index = index
        self.width = width
        self.height = height

        self.cap = None
        self.frame = None

        self.lock = threading.Lock()
        self.event = threading.Event()
        self.running = False
        self.thread = None

    def _open(self):

        order = [self.index] + [i for i in range(4) if i != self.index]

        for idx in order:

            # MJPG gives more FPS, but a few cameras refuse it,
            # so if no frame arrives we retry with the camera's default.
            for use_mjpg in (True, False):

                cap = cv2.VideoCapture(idx)

                if not cap.isOpened():
                    cap.release()
                    break

                if use_mjpg:
                    cap.set(cv2.CAP_PROP_FOURCC,
                            cv2.VideoWriter_fourcc(*"MJPG"))

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, _ = cap.read()

                if ok:
                    self.cap = cap
                    print(f"[Camera] Using camera index {idx}.")
                    return True

                cap.release()

        return False

    def start(self):

        if not self._open():
            return False

        self.running = True

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

        return True

    def _loop(self):

        failures = 0

        while self.running:

            if self.cap is None:

                if not self._open():
                    time.sleep(1.0)

                continue

            ok, frame = self.cap.read()

            if not ok:

                failures += 1

                if failures > 30:
                    print("[Camera] Connection lost. Reconnecting...")
                    self.cap.release()
                    self.cap = None
                    failures = 0
                else:
                    time.sleep(0.01)

                continue

            failures = 0

            with self.lock:
                self.frame = frame

            self.event.set()

    def read(self, timeout=1.0):

        if not self.event.wait(timeout):
            return None

        self.event.clear()

        with self.lock:
            return self.frame

    def stop(self):

        self.running = False

        if self.thread is not None:
            self.thread.join(timeout=1.0)

        if self.cap is not None:
            self.cap.release()


# ============================================================
# HAND TRACKING
# ============================================================
# Older MediaPipe versions provide mp.solutions.hands. Newer ones
# (0.10.31+) removed it and use the HandLandmarker "tasks" API instead.
# The app picks whichever one is available.


class ClassicHandBackend:

    def __init__(self):

        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            model_complexity=MODEL_COMPLEXITY,
            min_detection_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        )

    def detect(self, rgb_frame, now):

        rgb_frame.flags.writeable = False

        results = self.hands.process(rgb_frame)

        return [
            [(lm.x, lm.y) for lm in hand.landmark]
            for hand in (results.multi_hand_landmarks or [])
        ]

    def close(self):
        self.hands.close()


def ensure_hand_model():
    """Returns the path of the hand model, downloading it once if needed."""

    if os.path.isfile(HAND_MODEL_PATH) and os.path.getsize(HAND_MODEL_PATH) > 1_000_000:
        return HAND_MODEL_PATH

    print("[Tracking] Downloading the hand model (one time only)...")

    temp_path = HAND_MODEL_PATH + ".part"

    try:

        with urllib.request.urlopen(HAND_MODEL_URL, timeout=30) as response:
            data = response.read()

        with open(temp_path, "wb") as file:
            file.write(data)

        os.replace(temp_path, HAND_MODEL_PATH)

    except Exception as error:

        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise RuntimeError(
            f"Could not download the hand model ({error}).\n"
            f"Please download it manually from:\n  {HAND_MODEL_URL}\n"
            f"and save it next to this script as:\n  {HAND_MODEL_PATH}"
        ) from error

    return HAND_MODEL_PATH


class TasksHandBackend:

    def __init__(self):

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=ensure_hand_model()
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=MAX_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=TRACKING_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE
        )

        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp_ms = 0

    def detect(self, rgb_frame, now):

        # VIDEO mode needs strictly increasing timestamps.
        timestamp_ms = max(self.last_timestamp_ms + 1, int(now * 1000))
        self.last_timestamp_ms = timestamp_ms

        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        result = self.landmarker.detect_for_video(image, timestamp_ms)

        return [
            [(lm.x, lm.y) for lm in hand]
            for hand in result.hand_landmarks
        ]

    def close(self):
        self.landmarker.close()


class HandTracker:

    def __init__(self):

        self.backend = None

        if hasattr(mp, "solutions"):

            try:
                self.backend = ClassicHandBackend()
                print("[Tracking] Using MediaPipe Hands.")
            except Exception as error:
                print(f"[Tracking] MediaPipe Hands failed ({error}). "
                      "Trying the newer HandLandmarker...")

        if self.backend is None:
            self.backend = TasksHandBackend()
            print("[Tracking] Using MediaPipe HandLandmarker.")

    def process(self, frame, now):
        """Returns a list of hands (21 pixel points each), left-to-right."""

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w = frame.shape[:2]

        hands = []

        for landmarks in self.backend.detect(rgb_frame, now):

            points = [(x * w, y * h) for x, y in landmarks]

            size = max(
                distance(points[0], points[9]),
                distance(points[5], points[17])
            )

            if size < MIN_HAND_SIZE_PX:
                continue

            hands.append(points)

        hands.sort(key=lambda pts: pts[0][0])

        return hands

    def close(self):
        self.backend.close()


class HandIdentity:
    """
    Keeps each hand's identity stable (ID 0 or 1) by following wrist
    positions. This avoids MediaPipe's left/right label mix-ups
    (two hands labelled 'Left', or labels swapping) that break strings.
    """

    NEW_ID_COST = 250.0

    def __init__(self):
        self.last = {}

    def assign(self, wrists, now):

        self.last = {
            k: v for k, v in self.last.items() if now - v[1] < 0.8
        }

        n = len(wrists)

        if n == 0:
            return []

        best, best_cost = None, float("inf")

        for combo in itertools.permutations((0, 1), n):

            cost = 0.0

            for wrist, hand_id in zip(wrists, combo):

                if hand_id in self.last:
                    cost += distance(wrist, self.last[hand_id][0])
                else:
                    cost += self.NEW_ID_COST

            if cost < best_cost:
                best, best_cost = combo, cost

        for wrist, hand_id in zip(wrists, best):
            self.last[hand_id] = (wrist, now)

        return list(best)


class HandState:
    """Persistent, filtered state for one hand."""

    def __init__(self):
        self.last_seen = -1e9
        self.reset()

    def reset(self):
        self.points = None
        self.dt = None

        self.pinching = False
        self.on_count = 0
        self.off_count = 0
        self.pinch_point = None
        self.pinch_filter = OneEuro2D(min_cutoff=1.2, beta=0.015)

        self.tip_filters = {
            f: OneEuro2D(min_cutoff=4.0, beta=0.08) for f in PLUCK_FINGERS
        }
        self.tips = {}
        self.prev_tips = {}

    def update(self, points, now):

        if now - self.last_seen > HAND_LOST_GRACE * 2:
            self.reset()
        else:
            self.dt = clamp(now - self.last_seen, 1 / 240, 0.2)

        self.points = points

        hand_size = max(
            distance(points[0], points[9]),
            distance(points[5], points[17])
        )

        pinch_ratio = distance(points[4], points[8]) / max(hand_size, 1.0)

        # --- pinch with hysteresis + debounce ---
        if not self.pinching:

            self.on_count = self.on_count + 1 if pinch_ratio < PINCH_ON else 0

            if self.on_count >= PINCH_ON_FRAMES:
                self.pinching = True
                self.off_count = 0

        else:

            self.off_count = self.off_count + 1 if pinch_ratio > PINCH_OFF else 0

            if self.off_count >= PINCH_OFF_FRAMES:
                self.pinching = False
                self.on_count = 0

        self.pinch_point = self.pinch_filter(
            midpoint(points[4], points[8]), now
        )

        # --- filtered fingertips for plucking ---
        self.prev_tips = self.tips
        self.tips = {
            f: self.tip_filters[f](points[f], now) for f in PLUCK_FINGERS
        }

        self.last_seen = now

    def present(self, now):
        return (now - self.last_seen) <= HAND_LOST_GRACE

    def is_pinching(self, now):
        return self.pinching and self.present(now)


class HandManager:

    def __init__(self):
        self.states = {0: HandState(), 1: HandState()}
        self.identity = HandIdentity()

    def update(self, raw_hands, now):

        # Never process more hands than the two HandState objects can hold.
        raw_hands = raw_hands[:MAX_HANDS]

        ids = self.identity.assign([pts[0] for pts in raw_hands], now)

        current = {}

        for points, hand_id in zip(raw_hands, ids):
            state = self.states[hand_id]
            state.update(points, now)
            current[hand_id] = state

        return current


# ============================================================
# GUITAR STRING
# ============================================================


class GuitarString:

    def __init__(self, start, end, screen_width):
        self.start = start
        self.end = end
        self.screen_width = screen_width

        self.created = 0.0
        self.last_pluck_time = -1e9
        self.vibration_start = -1e9
        self.vibration_strength = 0.0
        self.frequency = self.calculate_frequency()

    @property
    def length(self):
        return max(distance(self.start, self.end), 1.0)

    def calculate_frequency(self):
        frequency = REFERENCE_FREQUENCY * self.screen_width / self.length
        return clamp(frequency, MIN_FREQUENCY, MAX_FREQUENCY)

    def update_endpoints(self, start, end):
        self.start = start
        self.end = end
        self.frequency = self.calculate_frequency()

    def pluck(self, now, velocity):

        if now - self.created < NEW_STRING_QUIET_TIME:
            return False

        if now - self.last_pluck_time < PLUCK_COOLDOWN:
            return False

        self.last_pluck_time = now
        self.vibration_start = now
        self.vibration_strength = clamp(
            velocity / VELOCITY_FOR_FULL_VOLUME, 0.15, 1.0
        )
        return True

    def shape(self, now):
        """Return a gently damped string curve."""

        sx, sy = self.start
        ex, ey = self.end
        dx, dy = ex - sx, ey - sy
        length = max(math.hypot(dx, dy), 1.0)

        # Unit vector perpendicular to the string.
        nx, ny = -dy / length, dx / length
        elapsed = now - self.vibration_start

        energy = 0.0
        if self.vibration_strength > 0 and 0.0 <= elapsed < VIBRATION_DURATION:
            energy = self.vibration_strength * math.exp(
                -elapsed * VISUAL_DECAY_RATE
            )

        if energy < 0.01:
            return np.array([[sx, sy], [ex, ey]], dtype=np.int32)

        # The ends stay fixed while the middle oscillates, like a plucked string.
        t = np.linspace(0.0, 1.0, 48, dtype=np.float32)
        envelope = np.sin(np.pi * t)
        oscillation = math.cos(2.0 * math.pi * VISUAL_WOBBLE_HZ * elapsed)
        amplitude = VIBRATION_AMPLITUDE * energy * oscillation

        px = sx + dx * t + nx * amplitude * envelope
        py = sy + dy * t + ny * amplitude * envelope

        return np.stack((px, py), axis=1).astype(np.int32)

    def draw_body(self, frame, now, pitch, creating=False):
        """Draw a plain string; only its shape moves when plucked."""

        points = self.shape(now)

        # Flat dark edge + flat grey center. No glow, bloom, or light effects.
        outer_width = 4 if creating else 3
        inner_width = 2 if creating else 1

        cv2.polylines(frame, [points], False, STRING_OUTLINE,
                      outer_width, cv2.LINE_AA)
        cv2.polylines(frame, [points], False, STRING_COLOR,
                      inner_width, cv2.LINE_AA)

        # Fixed end anchors: the string bends between them, not at the ends.
        for point in (self.start, self.end):
            anchor = (int(point[0]), int(point[1]))
            cv2.circle(frame, anchor, 4, STRING_OUTLINE, -1, cv2.LINE_AA)
            cv2.circle(frame, anchor, 2, STRING_COLOR, -1, cv2.LINE_AA)

        # Note label, placed on the upper side of the string.
        mx = (self.start[0] + self.end[0]) / 2
        my = (self.start[1] + self.end[1]) / 2
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = max(math.hypot(dx, dy), 1.0)
        nx, ny = -dy / length, dx / length

        if ny > 0:
            nx, ny = -nx, -ny

        label = f"{note_name(pitch)}  {pitch:.0f} Hz"

        put_text(frame, label, (int(mx + nx * 18), int(my + ny * 18)),
                 0.48, STRING_COLOR, 1)


# ============================================================
# AUDIO ENGINE
# ============================================================


class AudioEngine:

    def __init__(self):

        self.enabled = False
        self.sample_rate = AUDIO_SAMPLE_RATE
        self.channels = 2

        self.sound_cache = OrderedDict()
        self.active_channels = {}

        # Try smaller buffers first (low latency), then safer ones.
        for buffer_size in (256, 512, 1024):

            try:

                pygame.mixer.quit()

                pygame.mixer.pre_init(
                    frequency=AUDIO_SAMPLE_RATE,
                    size=-16,
                    channels=2,
                    buffer=buffer_size
                )

                pygame.mixer.init()
                pygame.mixer.set_num_channels(32)

                actual = pygame.mixer.get_init()

                self.sample_rate = actual[0]
                self.channels = actual[2]

                self.enabled = True

                print(f"[Audio] Ready ({self.sample_rate} Hz, "
                      f"{self.channels} ch, buffer {buffer_size}).")

                break

            except Exception as error:
                print(f"[Audio] Buffer {buffer_size} failed: {error}")

        if not self.enabled:
            print("[Audio] Continuing without sound.")

    def _karplus_strong(self, frequency, sample_count):

        sample_rate = self.sample_rate

        delay = max(2, int(round(sample_rate / frequency - 0.5)))

        loop_gain = math.exp(-(delay / sample_rate) / STRING_SUSTAIN_TIME)

        excitation = np.random.uniform(-1.0, 1.0, delay).astype(np.float32)
        excitation = 0.5 * (excitation + np.roll(excitation, 1))

        block_count = math.ceil(sample_count / delay)

        output = np.empty(block_count * delay, dtype=np.float32)

        current = excitation

        for block in range(block_count):

            output[block * delay:(block + 1) * delay] = current

            following = np.empty_like(current)

            following[:-1] = 0.5 * (current[:-1] + current[1:])
            following[-1] = 0.5 * (current[-1] + following[0])

            current = following * loop_gain

        return output[:sample_count]

    def synthesize(self, frequency):

        sample_rate = self.sample_rate

        sample_count = int(sample_rate * NOTE_DURATION)

        raw = self._karplus_strong(frequency, sample_count)

        attack_window = raw[:int(sample_rate * 0.05)]

        peak = float(np.max(np.abs(attack_window))) if attack_window.size else 0.0

        if peak > 0:
            raw = raw / peak

        t = np.arange(sample_count, dtype=np.float32) / sample_rate

        envelope = np.exp(-t / NOTE_DECAY_TIME)

        attack_samples = max(1, int(sample_rate * ATTACK_TIME))

        envelope[:attack_samples] *= np.linspace(
            0.0, 1.0, attack_samples, dtype=np.float32
        )

        fade_samples = int(sample_rate * FADE_OUT_TIME)

        if fade_samples > 0:
            envelope[-fade_samples:] *= np.linspace(
                1.0, 0.0, fade_samples, dtype=np.float32
            )

        output = np.clip(raw * envelope * 0.9, -1, 1)

        mono = (output * 32767).astype(np.int16)

        if self.channels >= 2:
            return np.ascontiguousarray(np.column_stack((mono, mono)))

        return mono

    def get_sound(self, frequency):

        key = round(frequency, 1)

        sound = self.sound_cache.get(key)

        if sound is not None:
            self.sound_cache.move_to_end(key)
            return sound

        samples = self.synthesize(frequency)

        sound = pygame.mixer.Sound(buffer=samples.tobytes())

        self.sound_cache[key] = sound

        while len(self.sound_cache) > SOUND_CACHE_SIZE:
            self.sound_cache.popitem(last=False)

        return sound

    def warm_up(self, frequency):

        if not self.enabled:
            return

        try:
            self.get_sound(frequency)
        except Exception as error:
            print(f"[Audio] Warm-up error: {error}")

    def play_note(self, frequency, velocity, string_id, pan):

        if not self.enabled:
            return

        try:

            level = clamp(velocity / VELOCITY_FOR_FULL_VOLUME, 0.0, 1.0)

            volume = MIN_NOTE_VOLUME + (1.0 - MIN_NOTE_VOLUME) * level ** 0.7

            sound = self.get_sound(frequency)

            previous = self.active_channels.get(string_id)

            if previous is not None:

                old_channel, old_sound = previous

                if old_channel.get_busy() and old_channel.get_sound() is old_sound:
                    old_channel.fadeout(RETRIGGER_FADE_MS)

            channel = sound.play()

            if channel is None:
                return

            # Equal-power stereo pan: strings on the left sound on the left.
            angle = clamp(pan, 0.0, 1.0) * math.pi / 2

            left = min(1.0, 1.25 * math.cos(angle))
            right = min(1.0, 1.25 * math.sin(angle))

            channel.set_volume(left * volume, right * volume)

            self.active_channels[string_id] = (channel, sound)

        except Exception as error:
            print(f"[Audio] Playback error: {error}")

    def stop_all(self, fade_ms=150):

        if self.enabled:
            try:
                pygame.mixer.fadeout(fade_ms)
            except Exception:
                pass

    def close(self):

        if self.enabled:
            pygame.mixer.quit()
            self.enabled = False


# ============================================================
# APPLICATION
# ============================================================


class App:

    def __init__(self):

        self.tracker = HandTracker()
        self.hands = HandManager()
        self.audio = AudioEngine()

        self.strings = []
        self.preview = None

        self.scale_index = 0
        self.show_skeleton = True
        self.fullscreen = False

        self.width = FRAME_WIDTH
        self.height = FRAME_HEIGHT

        self.fps = 0.0
        self.last_time = time.perf_counter()

        self.toast_text = ""
        self.toast_until = 0.0

        self.running = True
        self.current_hands = {}

    # --------------------------------------------------------
    # SMALL UTILITIES
    # --------------------------------------------------------

    def toast(self, text, now, duration=2.2):
        self.toast_text = text
        self.toast_until = now + duration

    def note_frequency(self, guitar_string):

        frequency = guitar_string.frequency

        pitch_classes = SCALES[self.scale_index][1]

        if pitch_classes:
            frequency = snap_to_scale(frequency, pitch_classes)

        return frequency

    # --------------------------------------------------------
    # STRING CREATION
    # --------------------------------------------------------

    def update_creation(self, now):

        pinching = [
            state for state in self.hands.states.values()
            if state.is_pinching(now) and state.pinch_point is not None
        ]

        if len(pinching) == 2:

            ordered = sorted(pinching, key=lambda s: s.pinch_point[0])

            start = ordered[0].pinch_point
            end = ordered[1].pinch_point

            if self.preview is None:

                if len(self.strings) >= MAX_STRINGS:
                    self.toast(
                        f"Maximum {MAX_STRINGS} strings - press C to clear", now
                    )
                    return

                self.preview = GuitarString(start, end, self.width)

            else:
                self.preview.update_endpoints(start, end)

            return

        if self.preview is not None:
            self.finalize_preview(now)

    def finalize_preview(self, now):

        candidate = self.preview
        self.preview = None

        if candidate.length < MIN_STRING_LENGTH:
            self.toast("String too short - pull your hands further apart", now)
            return

        for existing in self.strings:

            same = (
                distance(existing.start, candidate.start) < DUPLICATE_TOLERANCE
                and distance(existing.end, candidate.end) < DUPLICATE_TOLERANCE
            )

            if same:
                self.toast("A string is already there", now)
                return

        candidate.created = now

        self.strings.append(candidate)

        self.audio.warm_up(self.note_frequency(candidate))

        self.toast(
            f"String locked  -  {note_name(self.note_frequency(candidate))}",
            now
        )

    # --------------------------------------------------------
    # PLUCKING
    # --------------------------------------------------------

    def detect_plucks(self, hands, now):

        if self.preview is not None:
            return

        for state in hands.values():

            if state.pinching or state.dt is None:
                continue

            for finger, tip in state.tips.items():

                prev = state.prev_tips.get(finger)

                if prev is None:
                    continue

                movement = distance(prev, tip)

                if movement < MIN_PLUCK_MOVE:
                    continue

                velocity = movement / state.dt

                if velocity < MIN_PLUCK_VELOCITY:
                    continue

                for guitar_string in self.strings:

                    hit = segment_crossing(
                        prev, tip, guitar_string.start, guitar_string.end
                    )

                    if hit is None:
                        continue

                    if not guitar_string.pluck(now, velocity):
                        continue

                    frequency = self.note_frequency(guitar_string)

                    self.audio.play_note(
                        frequency, velocity,
                        id(guitar_string), hit[0] / max(self.width, 1)
                    )

                    print(f"[Pluck] {note_name(frequency)}  "
                          f"{frequency:.1f} Hz")

    # --------------------------------------------------------
    # RENDERING
    # --------------------------------------------------------

    def draw_skeleton(self, frame, hands):

        for state in hands.values():

            pts = [(int(x), int(y)) for x, y in state.points]

            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], (120, 120, 120),
                         1, cv2.LINE_AA)

            for i, p in enumerate(pts):
                radius = 3 if i in PLUCK_FINGERS or i == 4 else 2
                cv2.circle(frame, p, radius, (190, 190, 190), -1, cv2.LINE_AA)

    def draw_hand_markers(self, frame, now):

        for state in self.current_hands.values():

            if state.is_pinching(now) and state.pinch_point is not None:
                point = tuple(map(int, state.pinch_point))
                cv2.circle(frame, point, 6, (235, 235, 235), 1, cv2.LINE_AA)

            elif state.tips:
                tip = tuple(map(int, state.tips[8]))
                cv2.circle(frame, tip, 3, (215, 215, 215), -1, cv2.LINE_AA)

    def draw_hud(self, frame, now):

        h, w = frame.shape[:2]

        glass_rect(frame, (16, 16), (340, 140), alpha=0.58, border=ACCENT_DIM)
        put_text(frame, "AIR GUITAR", (32, 48), 0.85, ACCENT, 1)
        cv2.line(frame, (32, 58), (150, 58), ACCENT_DIM, 1, cv2.LINE_AA)

        rows = [
            f"Strings   {len(self.strings)} / {MAX_STRINGS}",
            f"Scale     {SCALES[self.scale_index][0]}",
            f"FPS       {self.fps:.0f}",
        ]

        for i, text in enumerate(rows):
            put_text(frame, text, (32, 84 + i * 24), 0.5, (225, 225, 225))

        put_text(frame, "HANDS", (w - 150, 38), 0.5, (225, 225, 225))

        for hand_id in (0, 1):
            state = self.hands.states[hand_id]
            color = (110, 230, 130) if state.present(now) else (80, 80, 90)
            cv2.circle(frame, (w - 62 + hand_id * 26, 33), 8, color,
                       -1, cv2.LINE_AA)

        if not self.audio.enabled:
            put_text(frame, "AUDIO OFF", (w - 150, 68), 0.5, (80, 80, 255))

        if self.preview is not None:
            pitch = self.note_frequency(self.preview)
            draw_pill(
                frame, f"CREATING   {note_name(pitch)}   {pitch:.0f} Hz",
                (w / 2, 40), ACCENT, 0.6
            )

        if now < self.toast_until:
            draw_pill(frame, self.toast_text, (w / 2, h - 66), ACCENT, 0.6)

        elif not self.strings and self.preview is None:
            draw_pill(
                frame,
                "Pinch thumb + index with BOTH hands, pull apart, release",
                (w / 2, h - 66), ACCENT_DIM, 0.55
            )

        controls = ("Q quit  |  C clear  |  S scale  |  H skeleton  |  "
                    "F fullscreen  |  P photo")

        tw, _ = text_size(controls, 0.43)

        put_text(frame, controls, (int(w / 2 - tw / 2), h - 22),
                 0.43, (175, 175, 175))

    # --------------------------------------------------------
    # ONE FRAME
    # --------------------------------------------------------

    def step(self, frame, now):

        h, w = frame.shape[:2]
        self.width, self.height = w, h

        dt = clamp(now - self.last_time, 1 / 240, 0.1)
        self.last_time = now

        raw_hands = self.tracker.process(frame, now)
        hands = self.hands.update(raw_hands, now)
        self.current_hands = hands

        self.update_creation(now)
        self.detect_plucks(hands, now)

        if self.show_skeleton:
            self.draw_skeleton(frame, hands)

        for guitar_string in self.strings:
            guitar_string.draw_body(
                frame, now, self.note_frequency(guitar_string)
            )

        if self.preview is not None:
            self.preview.draw_body(
                frame, now, self.note_frequency(self.preview), creating=True
            )

        self.draw_hand_markers(frame, now)
        self.draw_hud(frame, now)

        return frame, dt

    # --------------------------------------------------------
    # KEYBOARD (Q C S H F P only)
    # --------------------------------------------------------

    def handle_key(self, key, frame, now):

        key = chr(key).lower()      # works with Caps Lock too

        if key == 'q':
            self.running = False

        elif key == 'c':
            self.strings.clear()
            self.preview = None
            self.audio.stop_all()
            self.toast("All strings cleared", now)

        elif key == 's':
            self.scale_index = (self.scale_index + 1) % len(SCALES)
            self.toast(f"Scale: {SCALES[self.scale_index][0]}", now)

        elif key == 'h':
            self.show_skeleton = not self.show_skeleton

        elif key == 'f':
            self.fullscreen = not self.fullscreen
            try:
                cv2.setWindowProperty(
                    WINDOW_NAME, cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if self.fullscreen
                    else cv2.WINDOW_NORMAL
                )
            except cv2.error:
                pass

        elif key == 'p':
            name = f"air_guitar_{int(time.time())}.png"

            if cv2.imwrite(name, frame):
                self.toast(f"Saved {name}", now)
            else:
                self.toast("Could not save the photo", now)

    @staticmethod
    def window_closed():
        try:
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    # --------------------------------------------------------
    # MAIN LOOP
    # --------------------------------------------------------

    def run(self):

        camera = CameraStream(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)

        if not camera.start():
            print("[Camera] ERROR: Could not open any webcam.")
            self.close()
            return

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

        print("\n========== AIR GUITAR ==========")
        print("Pinch with both hands -> pull apart -> release to lock.")
        print("Move any finger across a string to play / strum.")
        print("Q quit | C clear | S scale | H skeleton | F fullscreen | P photo")
        print("================================\n")

        try:

            while self.running:

                frame = camera.read(timeout=1.0)

                if frame is None:
                    print("[Camera] Waiting for frames...")
                    continue

                frame = cv2.flip(frame, 1)

                now = time.perf_counter()

                output, dt = self.step(frame, now)

                current = 1.0 / dt
                self.fps = (
                    current if self.fps == 0
                    else 0.92 * self.fps + 0.08 * current
                )

                cv2.imshow(WINDOW_NAME, output)

                key = cv2.waitKey(1) & 0xFF

                if key != 255:
                    self.handle_key(key, output, now)

                if self.window_closed():
                    break

        except KeyboardInterrupt:
            print("\n[App] Interrupted by user.")

        finally:
            camera.stop()
            self.close()

    def close(self):

        self.tracker.close()
        self.audio.close()
        cv2.destroyAllWindows()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    App().run()
