"""
sign_detector.py  (updated for mediapipe 0.10.30+ / Python 3.13)
-----------------------------------------------------------------
Uses the new mediapipe Tasks API (HandLandmarker).
On first run it auto-downloads the hand landmark model (~8 MB).
"""

import math
import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from collections import Counter

# ── Model download ────────────────────────────────────────────────────────────
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

if not os.path.exists(MODEL_PATH):
    print("First-time setup: downloading hand landmark model (~8 MB)…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model saved to:", MODEL_PATH)

# ── Landmark indices ──────────────────────────────────────────────────────────
WRIST       = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP  = 1, 2, 3, 4
INDEX_MCP,  INDEX_PIP,  INDEX_DIP,  INDEX_TIP  = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP,   RING_PIP,   RING_DIP,   RING_TIP   = 13, 14, 15, 16
PINKY_MCP,  PINKY_PIP,  PINKY_DIP,  PINKY_TIP  = 17, 18, 19, 20

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),(5,9),(9,13),(13,17),
]


class SignDetector:
    BUFFER_SIZE   = 22
    CONFIRM_RATIO = 0.65

    def __init__(self):
        options = vision.HandLandmarkerOptions(
            base_options   = BaseOptions(model_asset_path=MODEL_PATH),
            num_hands      = 1,
            min_hand_detection_confidence = 0.80,
            min_hand_presence_confidence  = 0.60,
            min_tracking_confidence       = 0.60,
            running_mode   = vision.RunningMode.IMAGE,
        )
        self._landmarker       = vision.HandLandmarker.create_from_options(options)
        self._buffer           = []
        self.word              = ""
        self.sentence_words    = []

    def detect(self, frame) -> dict:
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)

        raw = ""
        if result.hand_landmarks and result.handedness:
            lm         = result.hand_landmarks[0]
            handedness = result.handedness[0][0].category_name  # "Left" or "Right"
            is_right   = (handedness == "Left")   # frame is mirrored
            raw        = self._recognize(lm, is_right)
            self._draw_landmarks(frame, lm)

        self._buffer.append(raw)
        if len(self._buffer) > self.BUFFER_SIZE:
            self._buffer.pop(0)

        stable, confidence = "", 0
        if self._buffer:
            counts     = Counter(self._buffer)
            top, cnt   = counts.most_common(1)[0]
            confidence = int(cnt / self.BUFFER_SIZE * 100)
            if cnt >= int(self.BUFFER_SIZE * self.CONFIRM_RATIO) and top:
                stable = top

        return {"letter": stable, "confidence": confidence,
                "word": self.word, "sentence": " ".join(self.sentence_words)}

    def add_letter(self, letter):
        if letter:
            self.word += letter.split()[0]

    def add_space(self):
        if self.word:
            self.sentence_words.append(self.word)
            self.word = ""

    def backspace(self):
        if self.word:
            self.word = self.word[:-1]
        elif self.sentence_words:
            self.word = self.sentence_words.pop()

    def clear_all(self):
        self.word = ""
        self.sentence_words = []

    def _draw_landmarks(self, frame, lm):
        h, w = frame.shape[:2]
        pts  = [(int(p.x * w), int(p.y * h)) for p in lm]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (140, 100, 255), 1, cv2.LINE_AA)
        for idx, (x, y) in enumerate(pts):
            tip    = idx in (4, 8, 12, 16, 20)
            color  = (255, 200, 80) if tip else (200, 160, 255)
            cv2.circle(frame, (x, y), 5 if tip else 3, color, -1, cv2.LINE_AA)

    @staticmethod
    def _dist(a, b):
        return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

    def _finger_states(self, lm, is_right):
        thumb = lm[THUMB_TIP].x < lm[THUMB_IP].x if is_right else lm[THUMB_TIP].x > lm[THUMB_IP].x
        return (thumb,
                lm[INDEX_TIP].y  < lm[INDEX_PIP].y,
                lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y,
                lm[RING_TIP].y   < lm[RING_PIP].y,
                lm[PINKY_TIP].y  < lm[PINKY_PIP].y)

    def _recognize(self, lm, is_right):
        t, i, m, r, p = self._finger_states(lm, is_right)
        ref  = self._dist(lm[WRIST], lm[MIDDLE_MCP]) + 1e-6
        d_ti = self._dist(lm[THUMB_TIP], lm[INDEX_TIP])  / ref
        d_im = self._dist(lm[INDEX_TIP], lm[MIDDLE_TIP]) / ref

        if t and i and m and r and p:                             return "E"
        if t and not i and not m and not r and p:                 return "Y"
        if t and i and not m and not r and not p:                 return "L"
        if t and i and m and not r and not p:                     return "K"
        if not t and i and m and r and not p:                     return "W"
        if not t and i and m and r and p:                         return "B"
        if not t and i and m and not r and not p:
            if d_im < 0.12: return "U"
            if d_im < 0.20: return "R"
            return "V"
        if not t and not i and not m and not r and p:             return "I"
        if not t and i and not m and not r and not p:
            return "D" if d_ti < 0.28 else "G"
        if t and i and not m and not r and not p and d_ti > 0.35: return "G"
        if not t and not i and m and r and p and d_ti < 0.22:     return "F"
        if not i and not m and not r and not p and not t and d_ti < 0.22: return "O"
        if t and not i and not m and not r and not p:             return "A"
        if not t and not i and not m and not r and not p:
            return "S"
        if not t and i and m and not r and not p:                 return "H"
        if not t and not i and not m and r and p:                 return "M"
        if not t and not i and m and not r and not p:             return "N"
        if not i and not m and not r and not p:                   return "T"
        if not t and not m and not r and not p and d_ti < 0.30:   return "X"
        return ""