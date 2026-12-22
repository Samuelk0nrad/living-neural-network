"""Factorial development experiment on task diversity and unreliable reports."""

import argparse
import json
from functools import partial
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from . import distribution, generate, scenes, scoring, spec

PILOTS = (984, 985)
TRAIN = ("original", "teacher", "noise", "both")
TEST = ("original", "independent", "uncertain")
METHODS = ("switch-value", "sequence-margin", "relative-regret")


class Mixed(scenes.Scene):
    """Reuse the same bodies and interventions, varying the reward and reporting channel."""

    def __init__(self, *args, recipe, stream, net):
        super().__init__(*args)
        if recipe not in (*TRAIN, *TEST):
            raise ValueError("Invalid generator")
        rng = np.random.default_rng(stream)
        n = len(self.kind) // 2

        def twin(x):
            return np.repeat(x, 2, axis=0)

        self.recipe = recipe
        self.mix = twin(rng.beta(0.35, 0.35, n))
        self.radius = twin(np.exp(rng.uniform(np.log(0.15), np.log(1.2), n)))
        sigma = rng.uniform(0.0, 0.45, n) * (rng.random(n) > 0.25)
        rho = rng.uniform(0, 0.97, n)
        innovation = rng.standard_normal((n, scenes.LENGTH + 2))
        for t in range(1, innovation.shape[1]):
            innovation[:, t] = rho * innovation[:, t - 1] + np.sqrt(1 - rho**2) * innovation[:, t]
        self.error = twin(innovation * sigma[:, None])
        self.teacher = tuple(net.readout) if recipe in ("teacher", "both") else None

    def step(self, action):
        x, report, truth = super().step(action)
        if self.recipe in ("teacher", "both", "independent", "uncertain"):
            clean = self.body.observation
            if self.teacher is not None:
                # The unit-gain response in a fixed summation order. Simulator only.
                slope, bias, readout, intercept = self.teacher
                h = np.tanh(clean[..., None] * slope + bias)
                pooled = h.sum(1) / np.sqrt(clean.shape[-1])
                y = np.tanh((pooled * readout).sum(1) + intercept)
            else:
                y = 2 * np.exp(-np.log(2) * (clean**2).mean(1) / self.radius**2) - 1
            truth = (1 - self.mix) * truth + self.mix * y
            report = (1 - self.mix) * report + self.mix * y
        if self.recipe in ("noise", "both", "uncertain"):
            report = np.clip(report + self.error[:, self.time - 1], -1, 1)
        return x, report, truth


def data(net, init, recipe, split, device):
    import torch

    if (split == "train" and recipe not in TRAIN) or (split == "dev" and recipe not in TEST):
        raise ValueError("Keep the independent target out of training")
    code = generate.SPLITS[split][1]
    chunks = []
    with torch.inference_mode():
        for layout, slot in product(range(len(SHAPES)), range(len(worlds.FAMILIES))):
            maker = partial(Mixed, recipe=recipe, net=net, stream=[init, code, layout, slot, 10035])
            chunks.extend(generate.menus(net, init, split, layout, slot, device, factory=maker))
    arrays = tuple(np.concatenate([c[key] for c in chunks]) for key in ("history", "menu", "rewards"))
    return arrays


def evaluate(rule, arrays, count):
    h, menu, y = arrays
    rows = np.arange(len(h))
    best = np.where(menu[:, :, 0], y, -np.inf).max(1)
    actual = rule.index(h, menu)
    cost = best - y[rows, actual]
    # One prespecified shuffle per block, shared across controllers.
    # Rotate whole twin pairs by half a block, keeping family, layout and checkpoint.
    wrong = np.roll(h.reshape(-1, count, *h.shape[1:]), count // 2, axis=1).reshape(h.shape)
    shuffled = best - y[rows, rule.index(wrong, menu)]
    return {"cost": float(cost.mean()), "shuffle": float(shuffled.mean())}


def pilot(init, device):
    if init not in PILOTS:
        raise ValueError("Reserved for development")
    import torch

    torch.set_num_threads(1)
    net, digest = spec.base(init)
    t = perf_counter()
    meta, scores = {}, {}
    held = {}
    for test in TEST:
        held[test] = inputs = data(net, init, test, "dev", device)
        meta["dev-" + test] = {
            "sha256": generate.digest(dict(zip(("h", "m", "y"), inputs, strict=True))),
            "impact": distribution.impact(*inputs),
        }
    for recipe in TRAIN:
        inputs = data(net, init, recipe, "train", device)
        meta["train-" + recipe] = {
            "sha256": generate.digest(dict(zip(("h", "m", "y"), inputs, strict=True))),
            "impact": distribution.impact(*inputs),
        }
        scores[recipe] = {}
        for case in METHODS:
            module, name = scoring.method(case)
            w = module.fit(name, *inputs, seed=init, device=device)
            rule = scoring.Rule(case, w)
            out = {k: evaluate(rule, v, generate.SPLITS["dev"][0]) for k, v in held.items()}
            scores[recipe][case] = {"weights": generate.digest(w), "scores": out}
            print(init, recipe, case, *(round(a["cost"], 7) for a in out.values()), flush=True)
    return {
        "init": init,
        "base": digest,
        "streams": meta,
        "methods": scores,
        "seconds": perf_counter() - t,
        "device": device,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    for i in PILOTS:
        document = pilot(i, args.device)
        (spec.CACHE / f"diversity-{i}.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
