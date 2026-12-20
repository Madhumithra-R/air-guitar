#!/usr/bin/env python3
"""
Iron Man style air guitar + drums, v2.

  * Left hand  (ROLES["Left"]  = "guitar"): pinch-drag to draw a string, sweep a fingertip across it to pluck.
  * Right hand (ROLES["Right"] = "drums"):  tap in the air. High = hi-hat, middle = snare, low = kick.
  * Either hand can pinch-draw strings.
  * R: record a loop / stop recording.   P: play or pause the loop.   X: clear the loop.
  * Every hit spawns glowing sparks.

If the roles look swapped (your left hand plays drums), swap the two entries in ROLES.

Requires Python 3.11, mediapipe==0.10.21, opencv-contrib-python, numpy, pygame.
"""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import math
import random
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import pygame

# ----------------------------- Configuration -----------------------------
CAM_INDEX = 0
CAM_WIDTH, CAM_HEIGHT = 1280, 720
CAMERA_RETRY_SECONDS = 60

# Which instrument each hand plays. Swap these if your hands are reported the other way round.
ROLES = {"Left": "guitar", "Right": "drums"}

PINCH_ON = 0.35
PINCH_OFF = 0.60
MIN_STRING_FRAC = 0.08
FULL_RANGE_FRAC = 0.60
PLUCK_COOLDOWN = 0.20
VIBRATE_SECONDS = 1.2
VISUAL_VIBRATE_HZ = 12.0

TAP_MIN_VEL_FRAC = 0.015   # downward speed (fraction of frame height per frame) needed to start a tap
TAP_STOP_RATIO = 0.5       # tap fires when downward speed drops below this fraction of its peak
TAP_COOLDOWN = 0.18

DARKEN_ALPHA = 0.35
BLOOM_SIGMA = 8

SAMPLE_RATE = 44100
PLUCK_DURATION = 1.5
KS_DECAY = 0.996
DRUM_NAMES = ["kick", "snare", "hihat"]

PENTATONIC_MIDI = [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79]

CYAN = (255, 255, 0)           # BGR
STRING_COLOR = (0, 180, 255)   # BGR, warm orange
SPARK_STRING = (80, 220, 255)  # gold sparks for guitar
SPARK_DRUM = (255, 110, 255)   # magenta sparks for drums
TEXT_COLOR = (230, 230, 230)
REC_COLOR = (70, 70, 255)      # BGR red

mp_hands = mp.solutions.hands
HAND_CONNECTIONS = mp_hands.HAND_CONNECTIONS


# ----------------------------- Geometry helpers -----------------------------
def dist(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def to_px(p):
    return (int(round(p[0])), int(round(p[1])))


def _ccw(a, b, c):
    return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])


def segments_intersect(p1, p2, q1, q2):
    return (_ccw(p1, q1, q2) != _ccw(p2, q1, q2)) and (_ccw(p1, p2, q1) != _ccw(p1, p2, q2))


def intersection_point(p1, p2, q1, q2):
    """Crossing point of two segments (assumes they intersect)."""
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))


# ----------------------------- Audio synthesis -----------------------------
def midi_to_freq(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def to_int16(samples):
    peak = float(np.max(np.abs(samples))) or 1.0
    return (samples / peak * 0.7 * 32767).astype(np.int16)


def karplus_strong(freq, duration=PLUCK_DURATION, sr=SAMPLE_RATE, decay=KS_DECAY):
    n = int(sr * duration)
    period = max(2, int(round(sr / freq)))
    buf = np.random.uniform(-1.0, 1.0, period).tolist()
    out = [0.0] * n
    idx = 0
    for i in range(n):
        out[i] = buf[idx]
        nxt = idx + 1
        if nxt == period:
            nxt = 0
        buf[idx] = decay * 0.5 * (buf[idx] + buf[nxt])
        idx = nxt
    return to_int16(np.asarray(out, dtype=np.float64))


def make_kick(sr=SAMPLE_RATE):
    n = int(sr * 0.45)
    t = np.arange(n) / sr
    freq = 45 + 110 * np.exp(-t * 18)               # pitch drops fast: the "thump"
    phase = 2 * np.pi * np.cumsum(freq) / sr
    body = np.sin(phase) * np.exp(-t * 7)
    click = np.random.uniform(-1, 1, n) * np.exp(-t * 300) * 0.3
    return to_int16(body + click)


def make_snare(sr=SAMPLE_RATE):
    n = int(sr * 0.25)
    t = np.arange(n) / sr
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t * 30) * 0.45
    noise = np.random.uniform(-1, 1, n) * np.exp(-t * 18) * 0.8
    return to_int16(tone + noise)


def make_hihat(sr=SAMPLE_RATE):
    n = int(sr * 0.12)
    t = np.arange(n) / sr
    noise = np.random.uniform(-1, 1, n)
    bright = np.diff(noise, prepend=0.0)            # crude high-pass: keeps the hiss
    return to_int16(bright * np.exp(-t * 60))


DRUM_MAKERS = {"kick": make_kick, "snare": make_snare, "hihat": make_hihat}


class Synth:
    def __init__(self):
        # Open the mixer in stereo. Mono sound arrays are converted to stereo in _make().
        pygame.mixer.quit()
        pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512)
        pygame.mixer.set_num_channels(24)
        self.notes = {}
        self.drums = {}

    def _make(self, samples):
        stereo = np.column_stack([samples, samples]).copy()  # mono -> stereo, contiguous
        return pygame.sndarray.make_sound(stereo)

    def note(self, midi):
        if midi not in self.notes:
            self.notes[midi] = self._make(karplus_strong(midi_to_freq(midi)))
        return self.notes[midi]

    def drum(self, name):
        if name not in self.drums:
            self.drums[name] = self._make(DRUM_MAKERS[name]())
        return self.drums[name]


def note_for_length(length, diag):
    frac = min(1.0, length / (FULL_RANGE_FRAC * diag))
    idx = int(round((1.0 - frac) * (len(PENTATONIC_MIDI) - 1)))
    return PENTATONIC_MIDI[idx]


# ----------------------------- Camera -----------------------------
def open_camera():
    if sys.platform == "darwin":
        backend = cv2.CAP_AVFOUNDATION
    elif sys.platform.startswith("win"):
        backend = cv2.CAP_DSHOW
    else:
        backend = cv2.CAP_ANY

    deadline = time.time() + CAMERA_RETRY_SECONDS
    announced = False
    while True:
        cap = cv2.VideoCapture(CAM_INDEX, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
        if time.time() > deadline:
            raise RuntimeError(
                "Could not open the webcam after 60 seconds. On macOS, allow camera access "
                "for your terminal in System Settings > Privacy & Security > Camera, then restart it."
            )
        if not announced:
            print("Waiting for camera... (on macOS, grant camera permission to your terminal app)")
            announced = True
        time.sleep(1.0)


# ----------------------------- Glow drawing -----------------------------
def draw_hand(layer, pts):
    for start, end in HAND_CONNECTIONS:
        cv2.line(layer, to_px(pts[start]), to_px(pts[end]), CYAN, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(layer, to_px(p), 5, CYAN, -1, cv2.LINE_AA)


def draw_string(layer, s, now):
    a, b = s["a"], s["b"]
    t = (now - s["vib"]) if s["vib"] is not None else None
    if t is None or t > VIBRATE_SECONDS:
        cv2.line(layer, to_px(a), to_px(b), STRING_COLOR, 3, cv2.LINE_AA)
        return
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / length, dx / length
    amp = s["amp"] * math.exp(-3.0 * t)
    phase = math.cos(2 * math.pi * VISUAL_VIBRATE_HZ * t)
    pts = []
    steps = 60
    for i in range(steps + 1):
        u = i / steps
        off = amp * math.sin(math.pi * u) * phase
        pts.append((int(a[0] + dx * u + nx * off), int(a[1] + dy * u + ny * off)))
    cv2.polylines(layer, [np.array(pts, np.int32)], False, STRING_COLOR, 3, cv2.LINE_AA)


def spawn_sparks(sparks, pt, color, n=28):
    for _ in range(n):
        ang = random.uniform(0, 2 * math.pi)
        speed = random.uniform(2.0, 9.0)
        life = random.uniform(0.35, 0.9)
        sparks.append({
            "x": float(pt[0]), "y": float(pt[1]),
            "vx": math.cos(ang) * speed, "vy": math.sin(ang) * speed,
            "life": life, "max": life, "color": color,
        })


def update_sparks(layer, sparks, dt):
    alive = []
    for p in sparks:
        p["life"] -= dt
        if p["life"] <= 0:
            continue
        p["x"] += p["vx"]
        p["y"] += p["vy"]
        p["vy"] += 0.35          # gravity
        p["vx"] *= 0.96
        p["vy"] *= 0.96
        f = p["life"] / p["max"]
        color = tuple(int(c * f) for c in p["color"])
        cv2.circle(layer, (int(p["x"]), int(p["y"])), max(1, int(1 + 2 * f)), color, -1, cv2.LINE_AA)
        alive.append(p)
    sparks[:] = alive


def put_text(img, text, org, scale=0.6, color=TEXT_COLOR):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


HELP_LINES = [
    "Left hand: pinch-drag to draw a string, sweep a fingertip across it to pluck",
    "Right hand: tap in the air (high = hi-hat, middle = snare, low = kick)",
    "C clear strings  U undo  R record/stop  P loop play/pause  X clear loop  B dark  Q quit",
]


def add_string(strings, p1, p2, min_len, diag):
    length = dist(p1, p2)
    if length < min_len:
        return
    strings.append({
        "a": p1, "b": p2,
        "midi": note_for_length(length, diag),
        "last": 0.0, "vib": None,
        "amp": min(18.0, 0.06 * length),
    })


# ----------------------------- Main -----------------------------
def main():
    cap = open_camera()
    synth = Synth()
    print("Generating sounds...")
    for m in PENTATONIC_MIDI:
        synth.note(m)
    for name in DRUM_NAMES:
        synth.drum(name)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    strings = []
    sparks = []
    pinch = {}          # label -> {"on", "start", "cur"}
    prev_tips = {}      # (label, tip_id) -> (x, y)
    prev_vy = {}        # label -> last frame's vertical index-tip speed
    last_tap = {}       # label -> time of last tap
    rec = {"on": False, "start": 0.0, "events": []}
    loop = {"events": [], "len": 0.0, "playing": False, "start": 0.0, "last": 0.0}
    dark = True
    last_t = time.time()

    window = "Air Guitar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def play_event(kind, payload):
        """Make sound and sparks for an event. Used for live hits and loop playback."""
        if kind == "pluck":
            midi, pt = payload
            synth.note(midi).play()
            spawn_sparks(sparks, pt, SPARK_STRING, 28)
        else:  # "drum"
            name, pt = payload
            synth.drum(name).play()
            spawn_sparks(sparks, pt, SPARK_DRUM, 36)

    def hit(kind, payload, now):
        """A live hit: play it and record it if recording."""
        play_event(kind, payload)
        if rec["on"]:
            rec["events"].append((now - rec["start"], kind, payload))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            diag = math.hypot(w, h)
            min_len = MIN_STRING_FRAC * w
            now = time.time()
            dt = now - last_t
            last_t = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            glow = np.zeros_like(frame)
            seen = set()

            if result.multi_hand_landmarks and result.multi_handedness:
                for lm_set, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
                    label = handed.classification[0].label
                    role = ROLES.get(label, "guitar")
                    seen.add(label)
                    pts = [(lm.x * w, lm.y * h) for lm in lm_set.landmark]
                    draw_hand(glow, pts)

                    prev8 = prev_tips.get((label, 8))  # fingertip position last frame

                    # ---- Pinch to draw strings (either hand) ----
                    hand_size = dist(pts[0], pts[9]) or 1.0
                    thumb, index = pts[4], pts[8]
                    ratio = dist(thumb, index) / hand_size
                    mid = ((thumb[0] + index[0]) / 2.0, (thumb[1] + index[1]) / 2.0)
                    st = pinch.setdefault(label, {"on": False, "start": None, "cur": None})
                    if not st["on"]:
                        if ratio < PINCH_ON:
                            st["on"], st["start"], st["cur"] = True, mid, mid
                    else:
                        st["cur"] = mid
                        if ratio > PINCH_OFF:
                            add_string(strings, st["start"], st["cur"], min_len, diag)
                            st["on"], st["start"], st["cur"] = False, None, None

                    # ---- Guitar hand: pluck strings with fingertip crossings ----
                    if role == "guitar":
                        for tip_id in (8, 12):
                            cur = pts[tip_id]
                            prev = prev_tips.get((label, tip_id))
                            if prev is not None:
                                for s in strings:
                                    if now - s["last"] < PLUCK_COOLDOWN:
                                        continue
                                    if segments_intersect(prev, cur, s["a"], s["b"]):
                                        pt = intersection_point(prev, cur, s["a"], s["b"])
                                        s["last"] = now
                                        s["vib"] = now
                                        hit("pluck", (s["midi"], pt), now)

                    # ---- Drum hand: air taps (index fingertip stops a fast downward move) ----
                    vy = (pts[8][1] - prev8[1]) if prev8 is not None else 0.0
                    if role == "drums" and not st["on"] and prev8 is not None:
                        vy_prev = prev_vy.get(label, 0.0)
                        if (vy_prev > TAP_MIN_VEL_FRAC * h
                                and vy < TAP_STOP_RATIO * vy_prev
                                and now - last_tap.get(label, 0.0) > TAP_COOLDOWN):
                            x, y = pts[8]
                            if y < h * 0.4:
                                name = "hihat"
                            elif y < h * 0.7:
                                name = "snare"
                            else:
                                name = "kick"
                            hit("drum", (name, (x, y)), now)
                            last_tap[label] = now
                    prev_vy[label] = vy

                    for tip_id in (8, 12):
                        prev_tips[(label, tip_id)] = pts[tip_id]

            # Hands that left the frame: finish in-progress drags, forget their state.
            for label, st in pinch.items():
                if label not in seen and st["on"]:
                    add_string(strings, st["start"], st["cur"], min_len, diag)
                    st["on"], st["start"], st["cur"] = False, None, None
            for key in list(prev_tips):
                if key[0] not in seen:
                    del prev_tips[key]
            for label in list(prev_vy):
                if label not in seen:
                    prev_vy[label] = 0.0

            # ---- Loop playback ----
            if loop["playing"] and loop["events"]:
                pos = (now - loop["start"]) % loop["len"]
                a = loop["last"]
                for t, kind, payload in loop["events"]:
                    if (a <= t < pos) if pos >= a else (t >= a or t < pos):
                        play_event(kind, payload)  # not re-recorded
                loop["last"] = pos

            # ---- Draw strings, previews and sparks on the glow layer ----
            for s in strings:
                draw_string(glow, s, now)
            for label, st in pinch.items():
                if st["on"] and st["start"] is not None:
                    cv2.line(glow, to_px(st["start"]), to_px(st["cur"]), STRING_COLOR, 2, cv2.LINE_AA)
                    cv2.circle(glow, to_px(st["start"]), 6, STRING_COLOR, 2, cv2.LINE_AA)
            update_sparks(glow, sparks, dt)

            # ---- Compose: darkened video + glow + bloom ----
            base = cv2.convertScaleAbs(frame, alpha=DARKEN_ALPHA, beta=0) if dark else frame.copy()
            bloom = cv2.GaussianBlur(glow, (0, 0), sigmaX=BLOOM_SIGMA)
            out = cv2.add(base, glow)
            out = cv2.add(out, bloom)

            # ---- HUD ----
            y = 30
            for line in HELP_LINES:
                put_text(out, line, (16, y), 0.55)
                y += 26
            status = f"Strings: {len(strings)}   Dark: {'on' if dark else 'off'}"
            if loop["events"]:
                status += f"   Loop: {loop['len']:.1f}s {'playing' if loop['playing'] else 'paused'}"
            put_text(out, status, (16, h - 16), 0.6)
            if rec["on"]:
                cv2.circle(out, (w - 40, 40), 10, REC_COLOR, -1, cv2.LINE_AA)
                put_text(out, "REC", (w - 110, 48), 0.7, REC_COLOR)

            cv2.imshow(window, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("c"):
                strings.clear()
            elif key == ord("u"):
                if strings:
                    strings.pop()
            elif key == ord("b"):
                dark = not dark
            elif key == ord("r"):
                if not rec["on"]:
                    rec["on"], rec["start"], rec["events"] = True, now, []
                else:
                    rec["on"] = False
                    length = now - rec["start"]
                    if length > 0.3 and rec["events"]:
                        loop["events"] = rec["events"]
                        loop["len"] = length
                        loop["playing"] = True
                        loop["start"] = now
                        loop["last"] = 0.0
                    rec["events"] = []
            elif key == ord("p"):
                if loop["events"]:
                    if loop["playing"]:
                        loop["playing"] = False
                    else:
                        loop["playing"] = True
                        loop["start"] = now - loop["last"]  # resume where we paused
            elif key == ord("x"):
                loop["events"] = []
                loop["playing"] = False
                loop["len"] = 0.0
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()