"""Fruit Cutter - slice falling fruits by swiping your hand in front of the webcam.

Controls:  SPACE = start / play again,  Q or ESC = quit
"""
import math
import random
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
GAME_SECONDS = 180
FRAME_W, FRAME_H = 1280, 720
INDEX_TIP = 8
TRAIL_LEN = 12
MIN_SLICE_SPEED = 600          # px/sec; slower hand movement does not cut
MAX_FRUITS = 6
WINDOW = "Fruit Cutter"

# name: (BGR body colour, BGR inner/flesh colour, radius)
FRUITS = {
    "apple": ((50, 50, 220), (200, 230, 250), 42),
    "orange": ((0, 140, 255), (120, 200, 255), 45),
    "lemon": ((0, 230, 250), (180, 245, 250), 38),
    "kiwi": ((40, 140, 90), (60, 220, 150), 36),
    "watermelon": ((60, 150, 40), (90, 90, 240), 60),
    "plum": ((140, 40, 110), (130, 120, 230), 34),
}


class Fruit:
    def __init__(self):
        self.kind = random.choice(list(FRUITS))
        self.body, self.flesh, self.r = FRUITS[self.kind]
        self.x = random.uniform(self.r + 20, FRAME_W - self.r - 20)
        self.y = -self.r
        self.vx = random.uniform(-60, 60)
        self.vy = random.uniform(180, 320)

    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 120 * dt          # light gravity

    @property
    def off_screen(self):
        return self.y - self.r > FRAME_H

    def draw(self, img):
        c = (int(self.x), int(self.y))
        cv2.circle(img, c, self.r, self.body, -1, cv2.LINE_AA)
        cv2.circle(img, c, self.r, (255, 255, 255), 2, cv2.LINE_AA)
        hl = (c[0] - self.r // 3, c[1] - self.r // 3)
        cv2.circle(img, hl, self.r // 5, (255, 255, 255), -1, cv2.LINE_AA)


class Half:
    """One half of a sliced fruit, flying apart."""

    def __init__(self, fruit, slice_angle_deg, side):
        self.fruit = fruit
        self.x, self.y = fruit.x, fruit.y
        self.angle = slice_angle_deg
        self.side = side                       # 0 or 1
        nx = -math.sin(math.radians(slice_angle_deg))
        ny = math.cos(math.radians(slice_angle_deg))
        sign = 1 if side == 0 else -1
        self.vx = fruit.vx + sign * nx * 160
        self.vy = fruit.vy + sign * ny * 160 - 80
        self.rot = sign * 90
        self.age = 0.0

    def update(self, dt):
        self.age += dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vy += 700 * dt
        self.angle += self.rot * dt

    @property
    def done(self):
        return self.y - self.fruit.r > FRAME_H or self.age > 2.0

    def draw(self, img):
        f = self.fruit
        c = (int(self.x), int(self.y))
        start, end = (0, 180) if self.side == 0 else (180, 360)
        cv2.ellipse(img, c, (f.r, f.r), self.angle, start, end, f.body, -1, cv2.LINE_AA)
        cv2.ellipse(img, c, (f.r - 6, f.r - 6), self.angle, start, end, f.flesh, -1, cv2.LINE_AA)


class Popup:
    def __init__(self, x, y):
        self.x, self.y, self.age = x, y, 0.0

    def draw(self, img, dt):
        self.age += dt
        y = int(self.y - 60 * self.age)
        cv2.putText(img, "+1", (int(self.x) - 15, y), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 255), 3, cv2.LINE_AA)

    @property
    def done(self):
        return self.age > 0.7


def seg_hits_circle(p1, p2, cx, cy, r):
    """True if segment p1-p2 passes within r of (cx, cy)."""
    (x1, y1), (x2, y2) = p1, p2
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((cx - x1) * dx + (cy - y1) * dy) / L2))
    px, py = x1 + t * dx, y1 + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2 <= r * r


def put_text(img, text, org, scale=1.0, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def center_text(img, text, y, scale=1.0, color=(255, 255, 255), thick=2):
    w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]
    put_text(img, text, ((FRAME_W - w) // 2, y), scale, color, thick)


def dim(img):
    return cv2.addWeighted(img, 0.4, np.zeros_like(img), 0.6, 0)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera.")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    state = "menu"                 # menu | playing | over
    score, start_time = 0, 0.0
    fruits, halves, popups = [], [], []
    trail = []                     # [(x, y, t)]
    next_spawn = 0.0
    last = time.time()
    last_ts = -1

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            now = time.time()
            dt = min(now - last, 0.1)
            last = now

            # --- hand tracking ---
            ts = int(now * 1000)
            ts = max(ts, last_ts + 1)
            last_ts = ts
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
            if result.hand_landmarks:
                tip = result.hand_landmarks[0][INDEX_TIP]
                trail.append((tip.x * FRAME_W, tip.y * FRAME_H, now))
                trail = trail[-TRAIL_LEN:]
            else:
                trail = []

            # --- game logic ---
            if state == "playing":
                remaining = GAME_SECONDS - (now - start_time)
                if remaining <= 0:
                    remaining, state = 0, "over"
                    fruits.clear()

                if now >= next_spawn and len(fruits) < MAX_FRUITS:
                    fruits.append(Fruit())
                    next_spawn = now + random.uniform(0.4, 1.1)

                for f in fruits:
                    f.update(dt)
                fruits = [f for f in fruits if not f.off_screen]

                # slice check using the latest hand segment
                if len(trail) >= 2:
                    (x1, y1, t1), (x2, y2, t2) = trail[-2], trail[-1]
                    speed = math.hypot(x2 - x1, y2 - y1) / max(t2 - t1, 1e-3)
                    if speed >= MIN_SLICE_SPEED:
                        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                        for f in fruits[:]:
                            if seg_hits_circle((x1, y1), (x2, y2), f.x, f.y, f.r):
                                fruits.remove(f)
                                halves += [Half(f, angle, 0), Half(f, angle, 1)]
                                popups.append(Popup(f.x, f.y))
                                score += 1

            for h in halves:
                h.update(dt)
            halves = [h for h in halves if not h.done]

            # --- drawing ---
            if state != "playing":
                frame = dim(frame)
            for f in fruits:
                f.draw(frame)
            for h in halves:
                h.draw(frame)
            for p in popups[:]:
                p.draw(frame, dt)
                if p.done:
                    popups.remove(p)

            # hand trail
            for i in range(1, len(trail)):
                th = max(1, int(10 * i / len(trail)))
                cv2.line(frame, (int(trail[i - 1][0]), int(trail[i - 1][1])),
                         (int(trail[i][0]), int(trail[i][1])), (255, 255, 200), th, cv2.LINE_AA)
            if trail:
                cv2.circle(frame, (int(trail[-1][0]), int(trail[-1][1])), 10, (0, 255, 255), -1, cv2.LINE_AA)

            if state == "playing":
                put_text(frame, f"Score: {score}", (20, 50), 1.3, (0, 255, 255), 3)
                txt = f"Time: {int(math.ceil(remaining))}s"
                w = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0][0]
                put_text(frame, txt, (FRAME_W - w - 20, 50), 1.3, (255, 255, 255), 3)
            elif state == "menu":
                center_text(frame, "FRUIT CUTTER", 250, 2.5, (0, 200, 255), 5)
                center_text(frame, "Swipe your hand (index finger) through the falling fruits", 340, 1.0)
                center_text(frame, f"You have {GAME_SECONDS} seconds. 1 point per fruit.", 385, 1.0)
                center_text(frame, "Press SPACE to start   |   Q to quit", 470, 1.1, (120, 255, 120), 2)
            else:
                center_text(frame, "TIME'S UP!", 260, 2.5, (0, 200, 255), 5)
                center_text(frame, f"Final score: {score}", 360, 1.8, (0, 255, 255), 3)
                center_text(frame, "Press SPACE to play again   |   Q to quit", 460, 1.1, (120, 255, 120), 2)

            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and state in ("menu", "over"):
                state, score = "playing", 0
                start_time = time.time()
                fruits, halves, popups = [], [], []
                next_spawn = 0.0
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
