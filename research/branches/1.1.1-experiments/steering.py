"""Measure command-effect prediction while the core is driving itself.

This is an external measurement harness, never imported by a brain. Every N ticks
after a warm-up, compare two held commands in independent clones of the current
body. Measure the error of their predicted difference against the true delayed,
noise-free readings. Both clones must have remained up at the chosen span. Do
not filter out command pairs in which the core predicted one would fall.
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from lab.brains import load
from lab.life import Wiring, live
from lab.suite import LIVES
from lab.worlds import DT

ROUGH = ("rough_drone", "rough_arm", "rough_cartpole")


class Observer:
    def __init__(self, core, seed, every, start, spans):
        self.core = core
        self.rng = np.random.default_rng([seed, 954])
        self.wiring = Wiring(seed, "#0")
        self.every, self.start, self.spans = every, start, spans
        self.trials = {s: [] for s in spans}
        self.probes = self.down = self.ticks = 0
        self.pending = None

    def __call__(self, tick, world, senses, actions, valence):
        # The model here just chose an action at *the previous state*. Clone
        # that state at t-1 for the comparison, before this action took effect.
        if self.pending is not None:
            self.measure(self.pending)
            self.pending = None
        if tick == 0:
            self.motors = [p for p in world.ports() if p.kind == "actuator"]
            for port in world.ports():
                self.wiring.plug(port)
        self.ticks += 1
        self.down += int(bool(world.tag()))
        if tick >= self.start and tick % self.every == 0 and not world.tag():
            self.pending = copy.deepcopy(world)

    def measure(self, world):
        core, wiring = self.core, self.wiring
        if not core.motion or core.motion.warm < 100:
            return
        model = core.motion
        max_span = max(self.spans)
        commands = self.rng.uniform(-1, 1, (2, core.board.motor_size))
        plans = np.repeat(commands[:, None], max_span, axis=1)
        predictions = {t + model.stride: z for t, z in model.imagine(plans)}
        vmask = core.val_layout.active(set(core._channels(core.board.mask("sensor"), core.board.mask("actuator"))))
        wv = core.val_layout.spread(core.val.W[0], vmask)
        worlds = [world, copy.deepcopy(world)]
        pair = [wiring.to_body(core.board.write(command), self.motors) for command in commands]
        self.probes += 1
        for step in range(1, max_span + 1):
            values = np.array([w.step(action) for w, action in zip(worlds, pair)])
            if any(w.tag() for w in worlds):
                break
            if step not in self.spans:
                continue
            actual = np.stack([core.board.read(wiring.to_brain(w.nerves[0])) for w in worlds])
            pred = predictions[step]
            diff, estimated = actual[0] - actual[1], pred[0] - pred[1]
            score = core.basis(pred) @ wv
            self.trials[step].append([
                (diff**2).mean(), ((estimated - diff)**2).mean(), ((pred - actual)**2).mean(),
                values[0] - values[1], score[0] - score[1],
            ])

    def summary(self):
        results = {}
        for span, rows in self.trials.items():
            entry = {"pairs": len(rows)}
            if rows:
                power, error, mse, gap, predicted = np.array(rows).T
                # Ignore nearly identical outcome pairs when comparing order.
                decisive = np.abs(gap) > .01
                entry["pred_rmse"] = float(np.sqrt(mse.mean()))
                entry["effect"] = float(np.sqrt(power.mean()))
                entry["relative"] = float(np.sqrt(error.mean() / power.mean())) if power.mean() > 0 else None
                entry["ranking_pairs"] = int(decisive.sum())
                entry["ranking_accuracy"] = float((gap[decisive] * predicted[decisive] > 0).mean()) if decisive.any() else None
            results[span] = entry
        return dict(total=self.probes, down=self.down / self.ticks, comparison=results)


def job(item):
    spec, name, seed, seconds, every, warm, spans = item
    brain = load(spec)(seed)
    assert all(t % brain.kw["stride"] == 0 for t in spans)
    observer = Observer(brain, seed, every, int(warm / DT), spans)
    rec = live(LIVES[name].scaled(seconds / 1200), seed, brain=brain, watch=observer)
    assert not rec.error and not rec.faults, (rec.error, rec.faults)
    return dict(spec=spec, life=name, seed=seed, seconds=seconds, every=every, warm=warm,
                raw=float(rec.valence.mean()), **observer.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("specs", nargs="+")
    p.add_argument("--jobs", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--seeds", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--seconds", type=int, default=240)
    p.add_argument("--warm", type=int, default=120)
    p.add_argument("--every", type=int, default=23)
    p.add_argument("--spans", type=int, nargs="+", default=[5, 10, 25])
    p.add_argument("--out")
    args = p.parse_args()
    work = [(spec, name, seed, args.seconds, args.every, args.warm, args.spans)
            for seed in range(args.seeds) for spec in args.specs for name in ROUGH]
    with ProcessPoolExecutor(args.jobs) as pool:
        for fut in as_completed([pool.submit(job, x) for x in work]):
            result = fut.result()
            if args.out:
                with open(args.out, "a") as f:
                    print(json.dumps(result), file=f)
            print(json.dumps(result), flush=True)
