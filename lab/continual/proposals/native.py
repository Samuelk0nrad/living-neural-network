"""Paired native driving studies that use only the ordinary and delayed conditions."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check, proposal_sampling, timing_check
from ..attention import transfer_confirm
from ..trust import generate
from . import policy, spec

FIELDS = ("mean", "early", "late", "crashes", "calls")
EXTRA = ("saturated", "power", "additional")
DELAYS = (0, 40)


def drive(net, name, delay, seed, *, details=False):
    body = motion_check.body(name, seed)
    if delay:
        body = timing_check.Delay(body, delay // 20)
    a = net.make_agent(seed)
    before = np.append(body.observation, 0.0)
    a.connect(len(before), body.motors)
    rewards = []
    stats = []
    count = 0
    for menu in proposal_sampling.menus(seed, body.motors, "radius-square"):
        command = a.choose(before, menu, horizon=2)
        reward = body.step(command, ticks=4)
        after = np.append(body.observation, reward)
        a.observe(command, after - before, before=before)
        before = after
        rewards.append(reward)
        count += len(a.last_options)
        if details:
            shared = policy.probe_indices(len(menu)) if a.case == "baseline" else range(9)
            added = np.delete(a.last_options, shared, axis=0)
            stats.append(((abs(added) >= 0.99).mean(), (command**2).mean(), a.last_index not in shared))
    ticks = np.repeat(rewards, 4)
    if len(rewards) != 250:
        raise ValueError("Expected 250 decisions")
    output = [np.mean(rewards), ticks[:250].mean(), ticks[500:].mean(), body.crashes, count]
    return output + np.mean(stats, axis=0).tolist() if details else output


@dataclass(frozen=True)
class Study:
    folder: Path
    output: Path
    cases: tuple
    seeds: Callable
    load: Callable
    calls: Callable
    details: bool = False

    def file(self, case, init, seed):
        return self.folder / f"{case}-{init}-{seed}.npz"

    def read_block(self, case, init, seed):
        with np.load(self.file(case, init, seed), allow_pickle=False) as data:
            if (
                data["source"] != self.load(init, case)[1]
                or data["seed"] != seed
                or data["digest"] != generate.digest({"values": data["values"]})
            ):
                raise ValueError("Wrong method or changed measurements")
            return data["values"]

    def run(self, case, init, seed, resume):
        dest = self.file(case, init, seed)
        if resume and dest.exists():
            self.read_block(case, init, seed)
            return
        net, digest = self.load(init, case)
        values = np.array([[drive(net, b, d, seed, details=self.details) for d in DELAYS] for b in spec.BODIES])
        if not np.all(values[..., 4] == self.calls(case)):
            raise ValueError("Unexpected number of forecasts")
        with dest.with_suffix(".part").open("wb") as stream:
            np.savez(stream, source=digest, seed=seed, values=values, digest=generate.digest({"values": values}))
        dest.with_suffix(".part").replace(dest)

    def metadata(self):
        return {
            "sources": np.array([[self.load(i, k)[1] for i in spec.FITS] for k in self.cases]),
            "seeds": np.array([list(self.seeds(i)) for i in spec.FITS]),
        }

    def assemble(self):
        values = np.array([[[self.read_block(k, i, s) for s in self.seeds(i)] for i in spec.FITS] for k in self.cases])
        return dict(values=values, **self.metadata())

    def validate(self, data):
        x = data["values"]
        fields = FIELDS + EXTRA if self.details else FIELDS
        if (
            x.shape != (len(self.cases), len(spec.FITS), 8, len(spec.BODIES), len(DELAYS), len(fields))
            or not np.isfinite(x).all()
        ):
            raise ValueError("Incomplete native study")
        if (
            any(not np.array_equal(data[k], v) for k, v in self.metadata().items())
            or np.any(x[..., 3] < 0)
            or np.any(x[..., 3] % 1)
        ):
            raise ValueError("Changed weights, simulator allocation or failures")
        if self.details and np.any((x[..., 5:] < 0) | (x[..., 5:] > 1)):
            raise ValueError("Invalid motor statistics")
        for j, key in enumerate(self.cases):
            if not (x[j, ..., 4] == self.calls(key)).all():
                raise ValueError("Changed forecast budget")
        return x

    def read(self):
        with np.load(self.output, allow_pickle=False) as f:
            return self.validate(dict(f))

    def main(self, description):
        p = argparse.ArgumentParser(description=description)
        p.add_argument("--collect", action="store_true")
        p.add_argument("--resume", action="store_true")
        p.add_argument("--jobs", type=int, default=8)
        args = p.parse_args()
        if args.collect:
            self.folder.mkdir(parents=True, exist_ok=True)
            tasks = {
                (k, i, j): (k, i, j, args.resume) for k, i in product(self.cases, spec.FITS) for j in self.seeds(i)
            }
            transfer_confirm.execute(self.run, tasks, args.jobs)
            data = self.assemble()
            self.validate(data)
            with self.output.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, **data)
            self.output.with_suffix(".part").replace(self.output)
        for k, values in zip(self.cases, self.read(), strict=True):
            print(k, values[:, :, :7, :, 0].mean(axis=(0, 1, 2)))
