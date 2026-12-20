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


def copy_for_test(layer, world, seed):
    script = Script(seed)
    b = deepcopy(layer, {id(layer.inner): script})
    w = deepcopy(world)
    wiring = Wiring(seed, "#0")
    for p in w.ports():
        wiring.plug(p)
    actuator, = motors = [p for p in w.ports() if p.kind == "actuator"]
    script.port = wiring.plug(actuator)[0]
    assert actuator.size == 4 and w.course == "open"
    return b, w, script, wiring, motors


def coast(layer, world, valence, seed, seconds):
    """Zero all requests on a copy, keeping the earned reach and all learning."""
    b, w, script, wiring, motors = copy_for_test(layer, world, seed)
    script.command = np.zeros(4)
    crashes = w.crashes
    log = []
    for tick in range(round(50 * seconds)):
        commands = b.step(wiring.to_brain(w.sense()), valence, 0.02)
        valence = w.step(wiring.to_body(commands, motors))
        if tick == 249:
            baseline = w.pos.copy()
        if tick >= 250:
            log.append((norm(w.vel), norm(w.omega), b.engaged and not w.down))
    if wiring.faults:
        raise RuntimeError(f"{wiring.faults} command faults")
    speed, spin, held = np.asarray(log).T
    print(f"  {seconds:g} s zero request, excluding first 5 s: median speed {np.median(speed):.5f} m/s, "
          f"spin {np.median(spin):.5f} rad/s, displacement {norm(w.pos - baseline):.4f} m, "
          f"held in air {100*held.mean():.2f}%, crashes including settling {w.crashes - crashes}")


def sustain(layer, world, valence, seed):
    """Branch from one state into zero and eight signed, four-second commands."""
    def trace(command):
        b, w, script, wiring, motors = copy_for_test(layer, world, seed)
        script.command = command
        felt, held = valence, b.engaged and not w.down
        velocity = []
        for _ in range(200):
            commands = b.step(wiring.to_brain(w.sense()), felt, 0.02)
            felt = w.step(wiring.to_body(commands, motors))
            velocity.append(w.rot.T @ w.vel)
            held &= bool(b.engaged and not w.down)
        if wiring.faults:
            raise RuntimeError(f"{wiring.faults} command faults")
        return np.array(velocity), w.pos.copy(), held, w.crashes - world.crashes

    baseline, rest, ok, down = trace(np.zeros(4))
    print(f"  sustained requests at tick {layer.tick}, seed {seed}, reach {layer.reach:.4f}, "
          f"zero held {ok}, zero crashes {down}")
    for channel in range(4):
        for sign in (1, -1):
            vel, end, held, crashes = trace(sign * np.eye(4)[channel])
            if not ok or not held:
                print(f"    wire {channel} {sign:+d} interrupted, held {held}, crashes {crashes}")
                continue
            delta = vel - baseline
            early = delta[24]
            # Compare the motion in seconds 2–4 with the direction of the
            # half-second response, rather than choosing a direction afterwards.
            projection = delta[100:].mean(axis=0) @ early / max(norm(early), 1e-12)
            print(f"    wire {channel} {sign:+d} at 0.5 s {norm(early):.4f} m/s, "
                  f"2–4 s projected {projection:+.4f} m/s, "
                  f"position separation at 4 s {norm(end - rest):.4f} m")


def measure(layer, world, valence, seed, rounds=2, full=True):
    b, w, script, wiring, motors = copy_for_test(layer, world, seed)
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
