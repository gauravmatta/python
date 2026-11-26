"""
Gesture Fruit Ninja
-------------------
Swipe your index finger in front of the webcam to slice falling fruit.
Avoid the black bombs. Miss 3 fruits (or hit a bomb) and it's game over.

Install:  pip install opencv-python "mediapipe==0.10.14"
Run:      python fruit_ninja.py
Keys:     q = quit, r = restart
"""
import math
import random
import time
from collections import deque

import cv2
import mediapipe as mp

# ---------- settings ----------
CAM_INDEX = 0
WIDTH, HEIGHT = 960, 540
GRAVITY = 900            # px/s^2
MIN_SLICE_SPEED = 18     # px per frame the fingertip must move to count as a swipe
SPAWN_EVERY = (0.5, 1.2) # seconds between spawns (min, max)
BOMB_CHANCE = 0.15
MAX_LIVES = 3
TRAIL_LEN = 10

FRUIT_COLORS = [
    (60, 60, 230),    # red (BGR)
    (0, 165, 255),    # orange
    (0, 220, 255),    # yellow
    (60, 200, 60),    # green
    (200, 60, 160),   # purple
]


def point_to_segment_dist(px, py, ax, ay, bx, by):
    """Shortest distance from point P to segment AB."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


class Fruit:
    def __init__(self, w):
        self.r = random.randint(26, 40)
        self.x = random.randint(self.r, w - self.r)
        self.y = -self.r
        self.vx = random.uniform(-80, 80)
        self.vy = random.uniform(50, 200)
        self.bomb = random.random() < BOMB_CHANCE
        self.color = (30, 30, 30) if self.bomb else random.choice(FRUIT_COLORS)

    def update(self, dt):
        self.vy += GRAVITY * dt
        self.x += self.vx * dt
        self.y += self.vy * dt

    def draw(self, img):
        c = (int(self.x), int(self.y))
        cv2.circle(img, c, self.r, self.color, -1)
        cv2.circle(img, c, self.r, (255, 255, 255), 2)
        if self.bomb:
            cv2.putText(img, "X", (c[0] - 10, c[1] + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)


class Particle:
    """A half-fruit or juice splash after a slice."""
    def __init__(self, x, y, vx, vy, color, r):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.color, self.r, self.life = color, r, 1.0

    def update(self, dt):
        self.vy += GRAVITY * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.life -= dt * 1.5

    def draw(self, img):
        if self.life > 0:
            cv2.circle(img, (int(self.x), int(self.y)), max(2, int(self.r * self.life)),
                       self.color, -1)


def new_game():
    return dict(fruits=[], particles=[], score=0, lives=MAX_LIVES,
                next_spawn=time.time() + 1.0, over=False)


def main():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        raise SystemExit("Could not open camera. Try a different CAM_INDEX.")

    hands = mp.solutions.hands.Hands(
        max_num_hands=2, model_complexity=0,
        min_detection_confidence=0.6, min_tracking_confidence=0.5)

    g = new_game()
    prev_tips = {}                       # hand index -> (x, y)
    trails = {}                          # hand index -> deque of points
    last = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)       # mirror so it feels natural
        h, w = frame.shape[:2]

        now = time.time()
        dt = min(now - last, 0.05)
        last = now

        # ---- hand tracking ----
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        tips = {}
        if res.multi_hand_landmarks:
            for i, hand in enumerate(res.multi_hand_landmarks):
                lm = hand.landmark[8]    # index fingertip
                tips[i] = (lm.x * w, lm.y * h)

        # ---- game logic ----
        if not g["over"]:
            if now >= g["next_spawn"]:
                g["fruits"].append(Fruit(w))
                g["next_spawn"] = now + random.uniform(*SPAWN_EVERY)

            for f in g["fruits"][:]:
                f.update(dt)

                # slice check
                sliced = False
                for i, (cx, cy) in tips.items():
                    if i in prev_tips:
                        px, py = prev_tips[i]
                        speed = math.hypot(cx - px, cy - py)
                        if speed > MIN_SLICE_SPEED and \
                           point_to_segment_dist(f.x, f.y, px, py, cx, cy) < f.r:
                            sliced = True
                            break

                if sliced:
                    g["fruits"].remove(f)
                    if f.bomb:
                        g["lives"] = 0
                        g["over"] = True
                    else:
                        g["score"] += 1
                        for sgn in (-1, 1):   # two halves
                            g["particles"].append(Particle(
                                f.x, f.y, sgn * random.uniform(80, 180),
                                random.uniform(-150, 0), f.color, f.r // 2 + 4))
                        for _ in range(8):    # juice
                            g["particles"].append(Particle(
                                f.x, f.y, random.uniform(-200, 200),
                                random.uniform(-250, 50), (255, 255, 255), 4))
                elif f.y - f.r > h:
                    g["fruits"].remove(f)
                    if not f.bomb:
                        g["lives"] -= 1
                        if g["lives"] <= 0:
                            g["over"] = True

        for p in g["particles"][:]:
            p.update(dt)
            if p.life <= 0:
                g["particles"].remove(p)

        prev_tips = tips

        # ---- drawing ----
        for i, pt in tips.items():
            trails.setdefault(i, deque(maxlen=TRAIL_LEN)).append((int(pt[0]), int(pt[1])))
        for i in list(trails):
            if i not in tips:
                trails[i].clear()
                continue
            pts = list(trails[i])
            for a, b, k in zip(pts, pts[1:], range(len(pts))):
                cv2.line(frame, a, b, (255, 255, 0), 2 + k // 2)

        for f in g["fruits"]:
            f.draw(frame)
        for p in g["particles"]:
            p.draw(frame)

        cv2.putText(frame, f"Score: {g['score']}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(frame, "Lives: " + "<3 " * g["lives"], (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 80, 255), 2)
        if g["over"]:
            cv2.putText(frame, "GAME OVER - press R", (w // 2 - 230, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 4)

        cv2.imshow("Gesture Fruit Ninja", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            g = new_game()

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()