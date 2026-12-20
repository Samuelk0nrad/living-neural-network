"""Measure the body-frame response after a planner warm-up in the open room.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3.1-experiments/requests.py \
        [layer spec, default reflex2] [seed] [minutes before the test] [rounds] [full]

The instrument takes a copy after the last warm-up tick. It replaces only the
inner brain, applies each signed command for exactly 100 ticks, then zero for
100 more. "full" sets reach to its maximum once at the start of the test.
Subsequent falls and refits still change the loop. The original life can carry
on with the planner unchanged, so fly.py can share the warm-up.
"""
from copy import deepcopy
import sys

import numpy as np

from lab.api import Brain
from lab.brains import load
from lab.life import Life, Phase, Wiring, live


class Script(Brain):
    def step(self, senses, valence, dt):
        return {self.port: self.command}


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cosine(a, b):
    return (a * b).sum(axis=-1) / np.maximum(norm(a) * norm(b), 1e-12)


def measure(layer, world, valence, seed, rounds=2, full=True):
    script = Script(seed)
    b = deepcopy(layer, {id(layer.inner): script})
    w = deepcopy(world)
    wiring = Wiring(seed, "#0")
    for p in w.ports():
        wiring.plug(p)
    actuator, = motors = [p for p in w.ports() if p.kind == "actuator"]
    script.port = wiring.plug(actuator)[0]
    assert actuator.size == 4 and w.course == "open"
    if full and hasattr(b, "reach_max"):
        b.reach = b.reach_max
    print(f"  request test starts after {layer.tick} ticks, seed {seed}, "
          f"reach {getattr(b, 'reach', None)}, held {b.engaged}, rounds {rounds}")
    rows = []
    start_crashes = w.crashes
    for _ in range(rounds):
        for j in range(4):
            for sign in (1, -1):
                command = np.zeros(4)
                command[j] = sign
                script.command = command
                z0 = w.pos[2]
                velocities = {0: w.rot.T @ w.vel}
                tilts, held, down = [], True, False
                for tick in range(1, 201):
                    if tick == 101:
                        script.command = np.zeros(4)
                    seen = wiring.to_brain(w.sense())
                    commands = b.step(seen, valence, 0.02)
                    valence = w.step(wiring.to_body(commands, motors))
                    if tick in (5, 12, 25, 50, 100, 200):
                        velocities[tick] = w.rot.T @ w.vel
                    if tick == 100:
                        dz, turn = w.pos[2] - z0, w.omega[2]
                    tilts.append(np.degrees(np.arccos(np.clip(w.rot[2, 2], -1, 1))))
                    down |= bool(w.down)
                    held &= bool(b.engaged)
                rows.append(dict(v=velocities, held=held, down=down, spin=norm(w.omega)))
                print(f"  channel {j} {sign:+d} " +
                      " ".join(f"{t/50:g}s {np.round(velocities[t], 3)}" for t in (5, 12, 25, 50, 100)) +
                      f" (speed {norm(velocities[100]):.3f}) yaw {turn:+.3f} dz {dz:+.3f} "
                      f"| after 2s rest {np.round(velocities[200], 3)} ({norm(velocities[200]):.3f}) "
                      f"tilt max {max(tilts):.1f}{' DOWN' if down else ''}{'' if held else ' let-go'}")
    if wiring.faults:
        raise RuntimeError(f"{wiring.faults} command faults")
    for length in sorted(set((8, len(rows)))):
        part = rows[:length]
        vel = {t: np.array([row["v"][t] for row in part]) for t in rows[0]["v"]}
        end = vel[100]
        speeds, stops = norm(end), norm(vel[200])
        print(f"  first {length} requests: speed at 2 s min {speeds.min():.3f} median {np.median(speeds):.3f}, "
              f">= 0.5 m/s {sum(speeds >= 0.5)}. After 2 s rest max {stops.max():.3f} median {np.median(stops):.3f}, "
              f"< 0.1 m/s {sum(stops < 0.1)}, median spin {np.median([r['spin'] for r in part]):.3f} rad/s. "
              f"Held {sum(r['held'] for r in part)}, down {sum(r['down'] for r in part)}.")
        print("    median speed, ticks 0/5/12/25/50/100:",
              np.round([np.median(norm(vel[t])) for t in (0, 5, 12, 25, 50, 100)], 4))
        print("    median change from start projected onto end direction, ticks 5/12/25/50/100:",
              np.round([np.median(((vel[t] - vel[0]) * end).sum(1) / np.maximum(speeds, 1e-12))
                        for t in (5, 12, 25, 50, 100)], 4))
        print("    singular values of first eight end velocities:", np.round(np.linalg.svd(end[:8], compute_uv=False), 4))
        print("    opposite requests, cosine:", np.round(cosine(end[::2], end[1::2]), 4))
        if length > 8:
            diff = norm(end[8:] - end[:-8]) / np.maximum(speeds[:-8], 1e-12)
            cos = cosine(end[8:], end[:-8])
            print(f"    repeat: median relative difference {np.median(diff):.4f}, max {diff.max():.4f}. "
                  f"Cosine median {np.median(cos):.4f}, min {cos.min():.4f}")
    print(f"  crashes during test {w.crashes - start_crashes}, final reach {getattr(b, 'reach', None)}")


if __name__ == "__main__":
    spec = sys.argv[1] if len(sys.argv) > 1 else "reflex2"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    minutes = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
    rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    full = len(sys.argv) > 5 and sys.argv[5] == "full"
    layer = load(spec)(seed)
    assert minutes > 0 and rounds > 0

    def watch(t, w, s, a, v):
        if t + 1 == round(minutes * 3000):
            measure(layer, w, v, seed, rounds, full)

    print(spec)
    rec = live(Life("requests", (Phase("quad", minutes, {"course": "open"}),)), seed, layer, watch=watch)
    if rec.error or rec.faults:
        raise RuntimeError(rec.error or f"{rec.faults} command faults")
