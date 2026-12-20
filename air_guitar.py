#!/usr/bin/env python3
"""
Iron Man style air guitar.

  * Pinch thumb + index finger, drag, release  -> draws a guitar string.
  * Sweep your index or middle fingertip across a string -> plucks it.
  * Longer strings sound lower (A minor pentatonic).

Requires Python 3.11, mediapipe==0.10.21, opencv-python, numpy, pygame.
"""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import math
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

PINCH_ON = 0.35          # pinch starts when thumb-index gap / hand size drops below this
PINCH_OFF = 0.60         # pinch ends when the ratio rises above this (hysteresis)
MIN_STRING_FRAC = 0.08   # strings shorter than this fraction of frame width are ignored
FULL_RANGE_FRAC = 0.60   # string length (as fraction of frame diagonal) that maps to full pitch range
PLUCK_COOLDOWN = 0.20    # seconds before the same string can sound again
VIBRATE_SECONDS = 1.2
VISUAL_VIBRATE_HZ = 12.0
DARKEN_ALPHA = 0.35      # video brightness when dark mode is on
BLOOM_SIGMA = 8

SAMPLE_RATE = 44100
PLUCK_DURATION = 1.5
KS_DECAY = 0.996

# A minor pentatonic (A C D E G), low to high, about three octaves.
PENTATONIC_MIDI = [45, 48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 74, 76, 79]

CYAN = (255, 255, 0)          # BGR
STRING_COLOR = (0, 180, 255)  # BGR, warm orange
TEXT_COLOR = (230, 230, 230)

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
    """True if segment p1-p2 crosses segment q1-q2."""
    return (_ccw(p1, q1, q2) != _ccw(p2, q1, q2)) and (_ccw(p1, p2, q1) != _ccw(p1, p2, q2))


# ----------------------------- Audio -----------------------------
def midi_to_freq(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def karplus_strong(freq, duration=PLUCK_DURATION, sr=SAMPLE_RATE, decay=KS_DECAY):
    """Generate a plucked-string sample with the Karplus-Strong algorithm."""
    n = int(sr * duration)
    period = max(2, int(round(sr / freq)))
    buf = np.random.uniform(-1.0, 1.0, period).tolist()  # Python list is faster than NumPy scalar access here
    out = [0.0] * n
    idx = 0
    for i in range(n):
        out[i] = buf[idx]
        nxt = idx + 1
        if nxt == period:
            nxt = 0
        buf[idx] = decay * 0.5 * (buf[idx] + buf[nxt])
        idx = nxt
    samples = np.asarray(out, dtype=np.float64)
    peak = float(np.max(np.abs(samples))) or 1.0
    return (samples / peak * 0.6 * 32767).astype(np.int16)


class Synth:
    def __init__(self):
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 1, 512)  # mono, 16-bit
        pygame.mixer.init()
        pygame.mixer.set_num_channels(16)
        self.cache = {}

    def sound(self, midi):
        if midi not in self.cache:
            samples = karplus_strong(midi_to_freq(midi))
            self.cache[midi] = pygame.sndarray.make_sound(samples)
        return self.cache[midi]

    def pluck(self, midi):
        self.sound(midi).play()


def note_for_length(length, diag):
    frac = min(1.0, length / (FULL_RANGE_FRAC * diag))
    idx = int(round((1.0 - frac) * (len(PENTATONIC_MIDI) - 1)))  # longer -> lower index -> lower pitch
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


# ----------------------------- Drawing -----------------------------
def draw_hand(layer, pts):
    for c in HAND_CONNECTIONS:
        cv2.line(layer, to_px(pts[c.start]), to_px(pts[c.end]), CYAN, 2, cv2.LINE_AA)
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
    amp = s["amp"] * math.exp(-3.0 * t)           # fading amplitude
    phase = math.cos(2 * math.pi * VISUAL_VIBRATE_HZ * t)
    pts = []
    steps = 60
    for i in range(steps + 1):
        u = i / steps
        off = amp * math.sin(math.pi * u) * phase  # standing wave, pinned at both ends
        pts.append((int(a[0] + dx * u + nx * off), int(a[1] + dy * u + ny * off)))
    cv2.polylines(layer, [np.array(pts, np.int32)], False, STRING_COLOR, 3, cv2.LINE_AA)


def put_text(img, text, org, scale=0.6, color=TEXT_COLOR):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


HELP_LINES = [
    "Pinch thumb + index, drag, release: draw a string",
    "Sweep index or middle fingertip across a string: pluck it",
    "C: clear   U: undo   B: toggle dark video   Q: quit",
]


# ----------------------------- Main -----------------------------
def add_string(strings, p1, p2, min_len, diag):
    length = dist(p1, p2)
    if length < min_len:
        return  # too short, ignore
    strings.append({
        "a": p1,
        "b": p2,
        "midi": note_for_length(length, diag),
        "last": 0.0,
        "vib": None,
        "amp": min(18.0, 0.06 * length),
    })


def main():
    cap = open_camera()
    synth = Synth()
    print("Generating guitar sounds...")
    for m in PENTATONIC_MIDI:
        synth.sound(m)  # pre-render so the first pluck has no delay

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    strings = []
    pinch = {}       # hand label -> {"on", "start", "cur"}
    prev_tips = {}   # (hand label, tip id) -> previous (x, y)
    dark = True
    window = "Air Guitar"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)  # mirror so it behaves like a mirror
            h, w = frame.shape[:2]
            diag = math.hypot(w, h)
            min_len = MIN_STRING_FRAC * w
            now = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = hands.process(rgb)
            rgb.flags.writeable = True

            glow = np.zeros_like(frame)  # separate layer for glowing elements
            seen = set()

            if result.multi_hand_landmarks and result.multi_handedness:
                for lm_set, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
                    label = handed.classification[0].label
                    seen.add(label)
                    pts = [(lm.x * w, lm.y * h) for lm in lm_set.landmark]
                    draw_hand(glow, pts)

                    # ---- Pinch drawing with hysteresis relative to hand size ----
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

                    # ---- Plucking: fingertip segment crossing a string ----
                    for tip_id in (8, 12):  # index and middle fingertips
                        cur = pts[tip_id]
                        key = (label, tip_id)
                        prev = prev_tips.get(key)
                        if prev is not None:
                            for s in strings:
                                if now - s["last"] < PLUCK_COOLDOWN:
                                    continue
                                if segments_intersect(prev, cur, s["a"], s["b"]):
                                    synth.pluck(s["midi"])
                                    s["last"] = now
                                    s["vib"] = now
                        prev_tips[key] = cur

            # Hands that disappeared: finish any in-progress drag, forget their fingertips.
            for label, st in pinch.items():
                if label not in seen and st["on"]:
                    add_string(strings, st["start"], st["cur"], min_len, diag)
                    st["on"], st["start"], st["cur"] = False, None, None
            for key in list(prev_tips):
                if key[0] not in seen:
                    del prev_tips[key]

            # Strings and in-progress preview go on the glow layer.
            for s in strings:
                draw_string(glow, s, now)
            for label, st in pinch.items():
                if st["on"] and st["start"] is not None:
                    cv2.line(glow, to_px(st["start"]), to_px(st["cur"]), STRING_COLOR, 2, cv2.LINE_AA)
                    cv2.circle(glow, to_px(st["start"]), 6, STRING_COLOR, 2, cv2.LINE_AA)

            # ---- Compose: darkened video + sharp glow + bloom ----
            base = cv2.convertScaleAbs(frame, alpha=DARKEN_ALPHA, beta=0) if dark else frame.copy()
            bloom = cv2.GaussianBlur(glow, (0, 0), sigmaX=BLOOM_SIGMA)
            out = cv2.add(base, glow)
            out = cv2.add(out, bloom)

            # ---- HUD ----
            y = 30
            for line in HELP_LINES:
                put_text(out, line, (16, y), 0.6)
                y += 28
            put_text(out, f"Strings: {len(strings)}   Dark: {'on' if dark else 'off'}",
                     (16, h - 16), 0.6)

            cv2.imshow(window, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                strings.clear()
            elif key == ord("u"):
                if strings:
                    strings.pop()
            elif key == ord("b"):
                dark = not dark
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()
        pygame.mixer.quit()


if __name__ == "__main__":
    main()
