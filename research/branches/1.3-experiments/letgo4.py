"""At each let-go: the last second (every 5th tick): tilt, speed, closeness, per-channel forecast error / usual error."""
import sys
import numpy as np
from collections import deque
from lab.life import live, Life, Phase
from lab.brains.reflex import Reflex
np.set_printoptions(precision=1, suppress=True, linewidth=250)
seed, minutes, course, shown = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
b = Reflex(seed)
hist = deque(maxlen=60)
info = {}
orig = b._check
def check(z, d, y, u, up):
    if b.model is not None and b.engaged:
        m = b.model
        e2 = (y[m["channels"]] - b._predict(m, z, d, u, up)) ** 2
        info["r"] = e2 / np.maximum(b.usual_error, m["noise"])
    orig(z, d, y, u, up)
b._check = check
cnt = {"n": 0, "prev": 0}
def watch(t, w, s, a, v):
    tilt = np.degrees(np.arccos(np.clip(w.rot[2, 2], -1, 1)))
    close = b._closeness(b.board.read(s)) if b.model is not None else 0
    hist.append(f"{(t+1)*.02:7.2f} tilt {tilt:5.1f} speed {np.linalg.norm(w.vel):.2f} close {close:.2f} fail {b.failing:6.1f} ratio {np.sqrt(info.get('r', np.zeros(1)))}")
    if b.letgo > cnt["prev"]:
        cnt["prev"] = b.letgo
        if cnt["n"] < shown:
            cnt["n"] += 1
            print("=== let go"); print("\n".join(list(hist)[::5]))
live(Life("x", (Phase("quad", minutes, {"course": course}),)), seed, b, watch=watch)
