"""How close is the belief to the truth? One tracker life, one seed.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.4-experiments/track.py <spec> <life> <minutes> <seed> [rows]

<spec> is any brain with a `Belief` somewhere inside ("belief", "belief:inner='steady'",
"reflex:inner='belief'", ...), or a plain brain (then only the raw readings are scored).
<life> is a one-phase tracker life: blink, plug_sensor, lose_sensor, tracker, junk.
<minutes> shrinks the life to that length; <rows> prints that many time slices (default:
one per segment).

For every sense of the tracker that has a true value (camera, sonar: where the target is
relative to the puck; motion: the puck's velocity / 2), it compares what the inner brain
sees (the belief) and what the body sent (the raw reading) with the truth, in the
brain's own scrambled coordinates. The truth comes from the world (a measuring script may
look; a brain may not). Also: mean valence, the share of time pinned at a wall, and the
share of ticks the inner brain did not see a port at all.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from lab.brains import load
from lab.life import Wiring, live
from lab.suite import LIVES


def make(spec, seed):
    """`spec`, or `outer+inner` with a test brain from inners.py inside ("belief+hand", "none+hand")."""
    if "+" not in spec:
        return load(spec)(seed)
    import os

    sys.path.insert(0, os.path.dirname(__file__))
    import inners

    outer, inner = spec.split("+")
    name, _, options = inner.partition(":")
    kwargs = dict(item.split("=") for item in filter(None, options.split(",")))
    test = getattr(inners, name.capitalize())(seed, **{k: float(v) for k, v in kwargs.items()})
    if outer == "none":
        return test
    module, _, opts = outer.partition(":")
    from ast import literal_eval
    from importlib import import_module

    kw = {k: literal_eval(v) for k, v in (item.split("=") for item in filter(None, opts.split(",")))}
    return import_module(f"lab.brains.{module}").BRAIN(seed=seed, inner=test, **kw)


def find_belief(brain):
    while brain is not None:
        if type(brain).__name__ == "Belief":
            return brain
        brain = getattr(brain, "inner", None)
    return None


def truth_of(world):
    offset = world.target - world.pos
    out = {"motion": world.vel / 2, "sonar": offset}
    out["camera"] = np.append(offset, 1.0) if world.blink else offset
    return out


def main():
    spec, life_name, minutes, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    rows = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    base = LIVES[life_name]
    total = sum(p.minutes for p in base.phases)
    life = base.scaled(minutes / total)
    assert len(life.phases) == 1 and life.phases[0].world == "tracker"

    brain = make(spec, seed)
    belief = find_belief(brain)
    wiring = Wiring(seed, "#0")  # the same scrambling as the life's own cable
    raw_log, seen_log = [], []
    if belief is not None:
        outer_step, inner_step = belief.step, belief.inner.step

        def bstep(senses, valence, dt):
            raw_log.append({k: np.array(v, dtype=float) for k, v in senses.items()})
            return outer_step(senses, valence, dt)

        def istep(senses, valence, dt):
            seen_log.append({k: np.array(v, dtype=float) for k, v in senses.items()})
            return inner_step(senses, valence, dt)

        belief.step, belief.inner.step = bstep, istep

    truth, hidden, wall, valence = [], [], [], []

    def watch(tick, world, senses, actions, v):
        t = {}
        for port in world.ports():
            if port.kind != "sensor" or port.modality != "vector":
                continue
            values = truth_of(world)
            if port.name not in values:
                continue
            alias, order, sign = wiring.plug(port)
            keep = order < 2  # the two position wires (the camera of `blink` has a third: visible)
            t[alias] = (port.name, values[port.name][order] * sign, keep)
        truth.append(t)
        hidden.append(not world.visible)
        wall.append(bool(np.any(np.abs(world.pos) >= 1.5)))
        valence.append(v)

    rec = live(life, seed, brain=brain, watch=watch)
    if rec.error:
        print(rec.error)
    n = len(valence)
    # brain step t saw the world as it was after step t-1 (= watch t-1)
    bounds = [(s.start, s.stop, s.label) for s in rec.segments]
    if rows:
        edges = np.linspace(0, n, rows + 1).astype(int)
        bounds = [(edges[i], edges[i + 1], f"{edges[i] * 0.02:.0f}s") for i in range(rows)]
    print(f"{spec}  {life_name}  {minutes} min  seed {seed}")
    for start, stop, label in bounds:
        acc = defaultdict(lambda: np.zeros(7))  # sq err belief, sq err raw, count, missing, abs err belief, abs err raw, wins
        for t in range(max(start, 1), min(stop, len(raw_log) if raw_log else stop)):
            for alias, (role, true, keep) in truth[t - 1].items():
                keys = [role]
                if life_name == "blink" and role == "camera":
                    keys.append("camera/hidden" if hidden[t - 1] else "camera/visible")
                raw = raw_log[t].get(alias) if raw_log else None
                seen = seen_log[t].get(alias) if seen_log else None
                for k in keys:
                    a = acc[k]
                    a[2] += 1
                    if raw is not None:
                        a[1] += np.mean((raw[keep] - true[keep]) ** 2)
                        a[5] += np.mean(np.abs(raw[keep] - true[keep]))
                    if seen is None:
                        a[3] += 1
                    else:
                        a[0] += np.mean((seen[keep] - true[keep]) ** 2)
                        a[4] += np.mean(np.abs(seen[keep] - true[keep]))
                        if raw is not None:
                            a[6] += np.mean(np.abs(seen[keep] - true[keep])) < np.mean(np.abs(raw[keep] - true[keep]))
        v = np.mean(valence[start:stop])
        hid = [valence[t] for t in range(start, stop) if t and hidden[t - 1]] if life_name == "blink" else []
        if hid:
            parts_v = f"  (hidden {np.mean(hid):+.3f})"
        else:
            parts_v = ""
        w = np.mean(wall[start:stop])
        parts = []
        for k in sorted(acc):
            a = acc[k]
            shown = a[2] - a[3]
            b = np.sqrt(a[0] / shown) if shown else float("nan")
            r = np.sqrt(a[1] / a[2]) if a[2] else float("nan")
            miss = f" gone {a[3] / a[2]:.2f}" if a[3] else ""
            mb = a[4] / shown if shown else float("nan")
            mr = a[5] / a[2] if a[2] else float("nan")
            parts.append(f"{k} rms {b:.3f}/{r:.3f} mean|e| {mb:.3f}/{mr:.3f} wins {a[6] / max(shown, 1):.2f}{miss}")
        print(f"  {label:>14}  valence {v:+.3f}{parts_v}  wall {w:.2f}  |  " + "  ".join(parts))
    if belief is not None:
        print("  stats:", {k: round(v, 3) for k, v in belief.stats().items() if k.startswith("belief")})


if __name__ == "__main__":
    main()
