"""Robustness, measurement only: a quad whose senses carry noise and whose rescues are never alike.
python rough.py seed minutes noise jitter [brain] [course]   (noise: sense noise std; jitter: 1 = tilt up to 5 deg, height 1.2-1.8 m, small spin/speed)
Patches the world class inside this process only; lab/worlds is not changed."""
import sys
import numpy as np
from lab.worlds import quad as Q
seed, minutes, noise, jitter = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
rng = np.random.default_rng([seed, 999])
orig_sense, orig_launch = Q.Quad.sense, Q.Quad._launch
def sense(self):
    out = orig_sense(self)
    if noise > 0:
        out = {k: v + noise * rng.standard_normal(v.shape) for k, v in out.items()}
    return out
def launch(self, where):
    orig_launch(self, where)
    if jitter > 0:
        axis = rng.standard_normal(3); axis[2] = 0; axis /= np.linalg.norm(axis)
        angle = np.radians(5) * jitter * rng.uniform()
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
        self.rot = R @ self.rot
        self.pos = self.pos + np.array([0, 0, 0.3 * jitter * rng.uniform(-1, 1)])
        self.vel = 0.1 * jitter * rng.standard_normal(3)
        self.omega = 0.2 * jitter * rng.standard_normal(3)
Q.Quad.sense, Q.Quad._launch = sense, launch
spec = sys.argv[5] if len(sys.argv) > 5 else "reflex"
course = sys.argv[6] if len(sys.argv) > 6 else "open"
sys.argv = [sys.argv[0], spec, course, str(minutes), str(seed), "2"]
exec(open(__import__("os").path.dirname(__import__("os").path.abspath(__file__)) + "/fly.py").read())
