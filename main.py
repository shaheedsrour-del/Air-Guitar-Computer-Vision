import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import math
from collections import OrderedDict

# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_INDEX = 0

MAX_HANDS = 2
MAX_STRINGS = 6

PINCH_THRESHOLD = 0.35
SMOOTHING_ALPHA = 0.30

REFERENCE_FREQUENCY = 110.0
MIN_FREQUENCY = 80.0
MAX_FREQUENCY = 1000.0

PLUCK_COOLDOWN = 0.150

# --- Sound shaping -------------------------------------------------
NOTE_DURATION = 4.5          # total length of each note (seconds)
NOTE_DECAY_TIME = 2.2        # envelope time constant: bigger = longer ring
STRING_SUSTAIN_TIME = 5.0    # how long the simulated string itself rings
ATTACK_TIME = 0.002          # tiny fade-in (removes the click at the start)
FADE_OUT_TIME = 0.30         # smooth fade at the very end (no cut-off click)
MIN_NOTE_VOLUME = 0.30       # even a gentle pluck stays clearly audible
RETRIGGER_FADE_MS = 80       # replucking a string softly cuts its old note
SOUND_CACHE_SIZE = 48        # number of synthesized notes kept in memory

# --- Visuals (kept in sync with the sound) -------------------------
VIBRATION_DURATION = 3.5     # how long the string animation lasts
VISUAL_DECAY_RATE = 1.3      # how fast the wobble fades (matches the audio)
VISUAL_WOBBLE_HZ = 14.0      # visual oscillation speed

INTERSECTION_TOLERANCE = 12
AUDIO_SAMPLE_RATE = 44100

# ============================================================
# COLORS (BGR)
# ============================================================

COLORS = [
    (255, 120, 80),
    (80, 220, 120),
    (220, 100, 220),
    (80, 200, 255),
    (255, 220, 80),
    (180, 120, 255)
]

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def distance(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

def midpoint(p1, p2):
    return (
        (p1[0] + p2[0]) / 2,
        (p1[1] + p2[1]) / 2
    )

def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))

def lerp_point(old, new, alpha):
    return (
        old[0] + alpha * (new[0] - old[0]),
        old[1] + alpha * (new[1] - old[1])
    )

def orientation(a, b, c):
    return (
        (b[0] - a[0]) * (c[1] - a[1])
        - (b[1] - a[1]) * (c[0] - a[0])
    )

def segments_intersect(a, b, c, d):
    """Check whether segment AB intersects segment CD."""

    o1 = orientation(a, b, c)
    o2 = orientation(a, b, d)
    o3 = orientation(c, d, a)
    o4 = orientation(c, d, b)

    return (
        ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0))
        and
        ((o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0))
    )

def point_to_segment_distance(p, a, b):
    """Distance between a point and a line segment."""

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    length_squared = dx * dx + dy * dy

    if length_squared == 0:
        return distance(p, a)

    t = (
        (p[0] - a[0]) * dx
        + (p[1] - a[1]) * dy
    ) / length_squared

    t = clamp(t, 0.0, 1.0)

    projection = (
        a[0] + t * dx,
        a[1] + t * dy
    )

    return distance(p, projection)

def path_crosses_string(previous, current, start, end):
    """
    Check whether a fingertip path crosses a string.

    Also allows a small tolerance around the string.
    """

    if segments_intersect(previous, current, start, end):
        return True

    # Handle small gaps caused by camera tracking noise.
    return (
        point_to_segment_distance(previous, start, end)
        <= INTERSECTION_TOLERANCE
        or
        point_to_segment_distance(current, start, end)
        <= INTERSECTION_TOLERANCE
    ) and segments_intersect(
        previous,
        current,
        (
            start[0] - 1,
            start[1] - 1
        ),
        (
            end[0] + 1,
            end[1] + 1
        )
    )

# ============================================================
# HAND TRACKER
# ============================================================

class HandTracker:

    def __init__(self):

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_HANDS,
            model_complexity=0,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

    def process(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb)

        detected_hands = {}

        if results.multi_hand_landmarks:

            for index, hand_landmarks in enumerate(
                results.multi_hand_landmarks
            ):

                handedness = results.multi_handedness[index]
                label = handedness.classification[0].label

                h, w = frame.shape[:2]

                points = []

                for landmark in hand_landmarks.landmark:

                    x = int(landmark.x * w)
                    y = int(landmark.y * h)

                    points.append((x, y))

                detected_hands[label] = points

                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing.DrawingSpec(
                        color=(100, 180, 100),
                        thickness=1,
                        circle_radius=2
                    ),
                    self.mp_drawing.DrawingSpec(
                        color=(100, 100, 100),
                        thickness=1
                    )
                )

        return detected_hands

    def close(self):
        self.hands.close()

# ============================================================
# GESTURE DETECTOR
# ============================================================

class GestureDetector:

    def __init__(self):

        self.smoothed_points = {}
        self.was_pinching = False

    def is_pinching(self, points):

        # Landmark 4 = Thumb tip
        # Landmark 8 = Index finger tip
        # Landmark 0 = Wrist
        # Landmark 9 = Middle finger MCP

        thumb = points[4]
        index = points[8]

        wrist = points[0]
        middle_mcp = points[9]

        pinch_distance = distance(thumb, index)

        hand_size = distance(wrist, middle_mcp)

        if hand_size < 1:
            return False

        normalized_distance = pinch_distance / hand_size

        return normalized_distance < PINCH_THRESHOLD

    def get_pinch_point(self, points):

        return midpoint(points[4], points[8])

    def update(self, detected_hands):

        pinch_points = {}
        pinch_states = {}

        for hand_name, points in detected_hands.items():

            pinching = self.is_pinching(points)

            pinch_states[hand_name] = pinching

            if pinching:

                raw_point = self.get_pinch_point(points)

                if hand_name in self.smoothed_points:

                    smoothed = lerp_point(
                        self.smoothed_points[hand_name],
                        raw_point,
                        SMOOTHING_ALPHA
                    )

                else:
                    smoothed = raw_point

                self.smoothed_points[hand_name] = smoothed

                pinch_points[hand_name] = smoothed

        both_pinching = (
            len(pinch_points) == 2
            and all(pinch_states.values())
        )

        return both_pinching, pinch_points, pinch_states

# ============================================================
# GUITAR STRING
# ============================================================

class GuitarString:

    def __init__(self, start, end, color, screen_width):

        self.start = start
        self.end = end

        self.color = color

        self.screen_width = screen_width

        self.last_pluck_time = 0

        self.vibration_start = 0
        self.vibration_strength = 0

        self.frequency = self.calculate_frequency()

    @property
    def length(self):

        return max(distance(self.start, self.end), 1)

    def calculate_frequency(self):

        # Longer string = lower frequency.
        # Shorter string = higher frequency.

        frequency = (
            REFERENCE_FREQUENCY
            * self.screen_width
            / self.length
        )

        return clamp(
            frequency,
            MIN_FREQUENCY,
            MAX_FREQUENCY
        )

    def update_endpoints(self, start, end):

        self.start = start
        self.end = end

        self.frequency = self.calculate_frequency()

    def get_note_name(self):

        midi = round(
            69 + 12 * math.log2(self.frequency / 440.0)
        )

        note_names = [
            "C", "C#", "D", "D#", "E", "F",
            "F#", "G", "G#", "A", "A#", "B"
        ]

        note = note_names[midi % 12]

        octave = midi // 12 - 1

        return f"{note}{octave}"

    def set_frequency(self, frequency):

        self.frequency = frequency

    def pluck(self, velocity):

        now = time.monotonic()

        if now - self.last_pluck_time < PLUCK_COOLDOWN:
            return False

        self.last_pluck_time = now

        self.vibration_start = now

        self.vibration_strength = clamp(
            velocity / 1800.0,
            0.15,
            1.0
        )

        return True

    def draw(self, frame, now):

        start = tuple(map(int, self.start))
        end = tuple(map(int, self.end))

        elapsed = now - self.vibration_start

        if elapsed < VIBRATION_DURATION:

            decay = math.exp(-elapsed * VISUAL_DECAY_RATE)

            wobble = math.cos(
                2 * math.pi * VISUAL_WOBBLE_HZ * elapsed
            )

            amplitude = (
                13
                * self.vibration_strength
                * decay
                * wobble
            )

            # Perpendicular vector to the string.

            dx = self.end[0] - self.start[0]
            dy = self.end[1] - self.start[1]

            length = max(math.hypot(dx, dy), 1)

            nx = -dy / length
            ny = dx / length

            wave_points = []

            for i in range(41):

                t = i / 40

                base_x = (
                    self.start[0] + dx * t
                )

                base_y = (
                    self.start[1] + dy * t
                )

                wave = (
                    amplitude
                    * math.sin(t * math.pi * 8)
                    * math.sin(math.pi * t)
                )

                wave_points.append((
                    int(base_x + nx * wave),
                    int(base_y + ny * wave)
                ))

            cv2.polylines(
                frame,
                [np.array(wave_points, dtype=np.int32)],
                False,
                self.color,
                3,
                cv2.LINE_AA
            )

        else:

            cv2.line(
                frame,
                start,
                end,
                self.color,
                2,
                cv2.LINE_AA
            )

        # Endpoints

        cv2.circle(frame, start, 5, self.color, -1)
        cv2.circle(frame, end, 5, self.color, -1)

        # String label

        center = (
            int((self.start[0] + self.end[0]) / 2),
            int((self.start[1] + self.end[1]) / 2)
        )

        label = (
            f"{self.get_note_name()} "
            f"{self.frequency:.0f} Hz"
        )

        cv2.putText(
            frame,
            label,
            (center[0] + 8, center[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            self.color,
            1,
            cv2.LINE_AA
        )

# ============================================================
# AUDIO ENGINE
# ============================================================

class AudioEngine:

    def __init__(self):

        self.enabled = False
        self.sample_rate = AUDIO_SAMPLE_RATE

        # Synthesized notes are cached so each pitch is built only once.
        self.sound_cache = OrderedDict()

        # Last playing note per string (used for soft re-trigger).
        self.active_channels = {}

        try:

            pygame.mixer.pre_init(
                frequency=self.sample_rate,
                size=-16,
                channels=1,
                buffer=256
            )

            pygame.mixer.init()

            pygame.mixer.set_num_channels(32)

            self.enabled = True

            print("[Audio] Audio engine initialized.")

        except Exception as error:

            print(f"[Audio] Initialization failed: {error}")
            print("[Audio] Continuing without sound.")

    def _karplus_strong(self, frequency, sample_count):

        """
        Vectorized Karplus-Strong string model.

        Works one string-period at a time with NumPy instead of one
        sample at a time in Python, so even a 3.5 second note is built
        in a few milliseconds and never freezes the camera loop.
        """

        sample_rate = self.sample_rate

        # The two-point averaging filter adds half a sample of delay,
        # so subtract 0.5 to keep the pitch accurate.
        delay = max(
            2,
            int(round(sample_rate / frequency - 0.5))
        )

        # Per-period loss chosen so every pitch rings for about the
        # same time (low and high strings sustain equally).

        loop_gain = math.exp(
            -(delay / sample_rate) / STRING_SUSTAIN_TIME
        )

        # Noise burst = the "pick". One light smoothing pass softens
        # the harshest hiss for a warmer attack.

        excitation = np.random.uniform(
            -1.0, 1.0, delay
        ).astype(np.float32)

        excitation = 0.5 * (
            excitation + np.roll(excitation, 1)
        )

        block_count = math.ceil(sample_count / delay)

        output = np.empty(
            block_count * delay,
            dtype=np.float32
        )

        current = excitation

        for block in range(block_count):

            output[block * delay:(block + 1) * delay] = current

            following = np.empty_like(current)

            following[:-1] = 0.5 * (
                current[:-1] + current[1:]
            )

            following[-1] = 0.5 * (
                current[-1] + following[0]
            )

            current = following * loop_gain

        return output[:sample_count]

    def synthesize(self, frequency):

        """
        Build one guitar note at full level.

        Shape: very loud at the start, then a smooth gradual fade
        over NOTE_DURATION seconds. Final loudness is applied at play
        time from the pluck velocity.
        """

        sample_rate = self.sample_rate

        sample_count = int(sample_rate * NOTE_DURATION)

        raw = self._karplus_strong(frequency, sample_count)

        # Normalize using the loudest part of the attack so every
        # pitch starts at the same strong level.

        attack_window = raw[:int(sample_rate * 0.05)]

        peak = (
            float(np.max(np.abs(attack_window)))
            if attack_window.size
            else 0.0
        )

        if peak > 0:
            raw = raw / peak

        # Envelope: instant strong start -> long smooth decay.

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

        output = raw * envelope * 0.9

        output = np.clip(output, -1, 1)

        return (output * 32767).astype(np.int16)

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

        """Pre-build a note so the first pluck has zero delay."""

        if not self.enabled:
            return

        try:
            self.get_sound(frequency)

        except Exception as error:
            print(f"[Audio] Warm-up error: {error}")

    def play_note(self, frequency, velocity, string_id=None):

        if not self.enabled:
            return

        try:

            level = clamp(velocity / 1800.0, 0.0, 1.0)

            volume = (
                MIN_NOTE_VOLUME
                + (1.0 - MIN_NOTE_VOLUME) * level ** 0.7
            )

            sound = self.get_sound(frequency)

            # Replucking a string softly ends its previous note,
            # like a real string being re-struck.

            previous = self.active_channels.get(string_id)

            if previous is not None:

                old_channel, old_sound = previous

                if (
                    old_channel.get_busy()
                    and old_channel.get_sound() is old_sound
                ):
                    old_channel.fadeout(RETRIGGER_FADE_MS)

            channel = sound.play()

            if channel is None:
                return

            # Channel volume must be set after play().

            channel.set_volume(volume)

            if string_id is not None:
                self.active_channels[string_id] = (channel, sound)

        except Exception as error:

            print(f"[Audio] Playback error: {error}")

    def close(self):

        if self.enabled:
            pygame.mixer.quit()

# ============================================================
# APPLICATION
# ============================================================

class App:

    def __init__(self):

        self.tracker = HandTracker()

        self.gesture = GestureDetector()

        self.audio = AudioEngine()

        self.strings = []

        self.preview_string = None

        self.scale_enabled = False

        self.previous_fingertips = {}

        self.fps = 0

        self.last_frame_time = time.monotonic()

        self.running = True

        self.width = 1280
        self.height = 720

    # --------------------------------------------------------
    # MUSICAL SCALE
    # --------------------------------------------------------

    def snap_to_pentatonic(self, frequency):

        # A minor pentatonic:
        # A, C, D, E, G

        allowed_notes = [9, 0, 2, 4, 7]

        midi = (
            69 + 12 * math.log2(frequency / 440.0)
        )

        center = round(midi)

        candidates = []

        for note in range(center - 12, center + 13):

            if note % 12 in allowed_notes:
                candidates.append(note)

        nearest = min(
            candidates,
            key=lambda note: abs(note - midi)
        )

        return 440.0 * (2 ** ((nearest - 69) / 12))

    def note_frequency(self, guitar_string):

        frequency = guitar_string.frequency

        if self.scale_enabled:
            frequency = self.snap_to_pentatonic(frequency)

        return frequency

    # --------------------------------------------------------
    # STRING CREATION
    # --------------------------------------------------------

    def create_or_update_string(self, points, both_pinching):

        if both_pinching:

            # Sort points from left to right.

            ordered = sorted(
                points.values(),
                key=lambda point: point[0]
            )

            start = ordered[0]
            end = ordered[1]

            if self.preview_string is None:

                self.preview_string = GuitarString(
                    start,
                    end,
                    COLORS[len(self.strings) % len(COLORS)],
                    self.width
                )

            else:

                self.preview_string.update_endpoints(
                    start,
                    end
                )

            return

        # If the user releases either pinch,
        # lock the last previewed string.

        if self.preview_string is not None:

            if len(self.strings) < MAX_STRINGS:

                self.strings.append(
                    self.preview_string
                )

                # Build the sound now so the first pluck is instant.

                self.audio.warm_up(
                    self.note_frequency(self.preview_string)
                )

                print(
                    f"[Guitar] String created: "
                    f"{self.preview_string.frequency:.1f} Hz"
                )

            else:

                print("[Guitar] Maximum string limit reached.")

            self.preview_string = None

    # --------------------------------------------------------
    # STRING PLUCKING
    # --------------------------------------------------------

    def detect_plucks(self, detected_hands, pinch_states):

        current_fingertips = {}

        now = time.monotonic()

        for hand_name, points in detected_hands.items():

            fingertip = points[8]

            current_fingertips[hand_name] = fingertip

            # Only pluck when this hand is NOT pinching.

            if pinch_states.get(hand_name, False):
                continue

            previous = self.previous_fingertips.get(hand_name)

            if previous is None:
                continue

            movement = distance(
                previous,
                fingertip
            )

            velocity = movement / max(
                now - self.last_frame_time,
                0.001
            )

            # Ignore very small tracking movements.

            if movement < 3:
                continue

            for guitar_string in self.strings:

                crossed = path_crosses_string(
                    previous,
                    fingertip,
                    guitar_string.start,
                    guitar_string.end
                )

                if crossed:

                    if guitar_string.pluck(velocity):

                        frequency = self.note_frequency(
                            guitar_string
                        )

                        guitar_string.set_frequency(
                            frequency
                        )

                        self.audio.play_note(
                            frequency,
                            velocity,
                            string_id=id(guitar_string)
                        )

                        print(
                            f"[Pluck] "
                            f"{frequency:.1f} Hz | "
                            f"{guitar_string.get_note_name()}"
                        )

        self.previous_fingertips = current_fingertips

    # --------------------------------------------------------
    # HUD
    # --------------------------------------------------------

    def draw_hud(self, frame):

        h, w = frame.shape[:2]

        cv2.rectangle(
            frame,
            (10, 10),
            (365, 142),
            (25, 25, 25),
            -1
        )

        info = [
            f"FPS: {self.fps:.1f}",
            f"Strings: {len(self.strings)}/{MAX_STRINGS}",
            f"Scale snapping: {'ON' if self.scale_enabled else 'OFF'}",
            "Q: Quit | C: Clear | U: Undo | S: Scale"
        ]

        for i, text in enumerate(info):

            cv2.putText(
                frame,
                text,
                (22, 37 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        if self.preview_string:

            cv2.putText(
                frame,
                "CREATING STRING...",
                (w // 2 - 100, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )

        if not self.audio.enabled:

            cv2.putText(
                frame,
                "AUDIO DISABLED",
                (w - 230, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

    # --------------------------------------------------------
    # MAIN LOOP
    # --------------------------------------------------------

    def run(self):

        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():

            print("[Camera] ERROR: Could not open webcam.")

            self.close()
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

        print("\n========== AIR GUITAR ==========")
        print("Pinch with both hands to create a string.")
        print("Release to lock the string.")
        print("Move your index finger across a string to play.")
        print("Q = Quit | C = Clear | U = Undo | S = Scale")
        print("================================\n")

        try:

            while self.running:

                success, frame = cap.read()

                if not success:

                    print("[Camera] Failed to read frame.")
                    break

                # Mirror the camera.

                frame = cv2.flip(frame, 1)

                self.height, self.width = frame.shape[:2]

                frame_start = time.monotonic()

                detected_hands = self.tracker.process(frame)

                (
                    both_pinching,
                    pinch_points,
                    pinch_states
                ) = self.gesture.update(detected_hands)

                # Detect and lock strings.

                self.create_or_update_string(
                    pinch_points,
                    both_pinching
                )

                # Detect finger crossings.

                self.detect_plucks(
                    detected_hands,
                    pinch_states
                )

                now = time.monotonic()

                # Draw locked strings.

                for guitar_string in self.strings:

                    guitar_string.draw(
                        frame,
                        now
                    )

                # Draw live preview.

                if self.preview_string:

                    start = tuple(
                        map(int, self.preview_string.start)
                    )

                    end = tuple(
                        map(int, self.preview_string.end)
                    )

                    cv2.line(
                        frame,
                        start,
                        end,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA
                    )

                # Draw pinch points.

                for point in pinch_points.values():

                    cv2.circle(
                        frame,
                        tuple(map(int, point)),
                        8,
                        (0, 255, 255),
                        -1
                    )

                # Calculate FPS.

                elapsed = time.monotonic() - frame_start

                if elapsed > 0:

                    current_fps = 1.0 / elapsed

                    self.fps = (
                        0.9 * self.fps
                        + 0.1 * current_fps
                        if self.fps > 0
                        else current_fps
                    )

                self.last_frame_time = now

                self.draw_hud(frame)

                cv2.imshow(
                    "Virtual Air Guitar",
                    frame
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord('q'):

                    self.running = False

                elif key == ord('c'):

                    self.strings.clear()
                    self.preview_string = None

                    print("[Guitar] All strings cleared.")

                elif key == ord('u'):

                    if self.strings:

                        self.strings.pop()

                        print("[Guitar] Last string removed.")

                elif key == ord('s'):

                    self.scale_enabled = not self.scale_enabled

                    print(
                        f"[Guitar] Scale snapping: "
                        f"{self.scale_enabled}"
                    )

        except KeyboardInterrupt:

            print("\n[App] Interrupted by user.")

        finally:

            cap.release()

            cv2.destroyAllWindows()

            self.close()

    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    def close(self):

        self.tracker.close()

        self.audio.close()

        cv2.destroyAllWindows()

# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    app = App()

    app.run()