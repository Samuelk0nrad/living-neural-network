"""What does an uninformative camera cost a body that was already driving?

Run two copies of the ordinary tracker per seed, both with the default Eyes
controller. One gets an extra 32 x 32 RGB port after three minutes. The port
stays plugged in but shows a uniform grey image forever. This is diagnostic
instrumentation only. Neither controller receives any world truth.

    PYTHONPATH=. uv run python research/branches/1.2.1-experiments/late_camera.py --jobs 3
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from lab.api import Brain, Port
from lab.brains.eyes import Eyes
from lab.layers import Layer
from lab.life import Life, Phase, live
from lab.worlds import DT

MINUTE = round(60 / DT)
PLUG = 3 * MINUTE
END = 8 * MINUTE
STOP = 10 * MINUTE
PERIODS = {"before": slice(0, PLUG), "exploration": slice(PLUG, END), "after": slice(END, STOP)}
CAMERA = Port("extra-camera", "sensor", 32 * 32 * 3, "image", (32, 32, 3))
GREY = np.full(CAMERA.size, 0.5)
LIFE = Life("tracker", (Phase("tracker", 10),))


class Meter(Layer):
    """Observe the commands that steady intended, before movement is added."""

    def step(self, senses, valence, dt):
        self.intended = super().step(senses, valence, dt)
        return self.intended


class Trial(Brain):
    def __init__(self, seed, plug):
        super().__init__(seed)
        self.meter = Meter(seed, inner="steady")
        self.controller = Eyes(seed, inner=self.meter)
        self.plug = plug
        self.t = 0
        self.motor = np.empty((STOP, 3))

    def attach(self, port):
        self.controller.attach(port)

    def detach(self, name):
        self.controller.detach(name)

    def step(self, senses, valence, dt):
        if self.plug and self.t >= PLUG:
            if self.t == PLUG:
                self.controller.attach(CAMERA)
            senses = {**senses, CAMERA.name: GREY}
        commands = self.controller.step(senses, valence, dt)
        sent = np.concatenate(list(commands.values()))
        intended = np.concatenate([self.meter.intended[n] for n in commands])
        self.motor[self.t] = np.mean(sent**2), np.mean((sent - intended) ** 2), np.mean(np.abs(sent) >= 1)
        self.t += 1
        return commands


def run(seed, plug):
    brain = Trial(seed, plug)
    record = live(LIFE, seed, brain=brain)
    if record.error or record.faults:
        raise RuntimeError(record.error or f"{record.faults} bad commands")
    eye = brain.controller.eyes.get(CAMERA.name)
    if eye and eye.ready:
        raise RuntimeError("an unchanging grey image selected a template")
    if np.any(brain.motor[END:, 1]):
        raise RuntimeError("exploration continued beyond five minutes")
    results = {}
    for period, steps in PERIODS.items():
        power, error, limited = brain.motor[steps].mean(0)
        results[period] = {
            "mean_valence": float(record.valence[steps].mean()),
            "motor_rms": float(np.sqrt(power)),
            "change_rms": float(np.sqrt(error)),
            "at_limit": float(limited),
            "changed_ticks": int(np.count_nonzero(brain.motor[steps, 1])),
        }
    return results, record.valence[:PLUG]


def pair(seed):
    baseline, before = run(seed, False)
    added, matched = run(seed, True)
    np.testing.assert_array_equal(before, matched)
    return {"baseline": baseline, "grey_camera": added}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    seeds = (0, 1, 2)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = dict(zip(seeds, pool.map(pair, seeds)))
    for kind in ("baseline", "grey_camera"):
        for key in PERIODS:
            group = [r[kind][key] for r in rows.values()]
            print(kind, key, {k: round(float(np.mean([r[k] for r in group])), 4) for k in group[0]})
    out = Path(__file__).with_name("late-camera.json")
    draft = out.with_suffix(f".{os.getpid()}.tmp")
    data = {"life": LIFE.name, "plug_tick": PLUG, "end_exploration": END, "ticks": STOP, "rows": rows}
    draft.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    draft.replace(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
