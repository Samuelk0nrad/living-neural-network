"""Train the existing controller on generated worlds with a local hill or well."""

import json
from copy import deepcopy
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    control_choice,
    control_selection,
    demo,
    latency_selection,
    latency_training,
    proposal_sampling,
    rank_training,
    ring,
    screen,
    selection,
    timing_check,
    transfer_check,
)
from .data import LENGTH, SHAPES
from .run import arguments, run
from .worlds import FAMILIES, Batch

# Fraction receiving a field, multiplier of its initial acceleration gradient.
CASES = {
    "base": (0.0, 0.0),
    "hill-quarter": (0.25, 1.0),
    "hill-half": (0.5, 1.0),
    "well-half": (0.5, -1.0),
    "steep-hill": (0.5, 3.0),
    "steep-well": (0.5, -3.0),
}
WIDTH = 0.24
GRADIENT = (12.0, 36.0)
RECIPE = ("ends", 4, "p0.001", "radius-square")
BASELINE = "p0.001/radius-square"
EPISODES = 4096
ARCHIVES = screen.ROOT / "instability"
OUTPUT = proposal_sampling.DATA / "unstable-training.json"
EPS = 1e-4
PROBE_STEPS = 5
GROWTH = 1.25
FORK_GROWTH = 1.05


class FieldBatch(Batch):
    """Add a bounded, one-dimensional potential to the driven node of each selected world."""

    def __init__(self, rng, count, *, case, **kwargs):
        if case not in CASES or kwargs.get("family") not in FAMILIES:
            raise ValueError("Expected a training family and a known field mixture")
        super().__init__(rng, count, **kwargs)
        # No additional draws from the command stream. The direction, strength
        # and random ordering are identical under all changes of sign and dose.
        draws = rng.spawn(1)[0]
        angle = draws.uniform(-np.pi, np.pi, count)
        self.axis = np.column_stack((np.cos(angle), np.sin(angle)))
        self.origin = self._x[0].copy()
        self.slope = draws.uniform(*GRADIENT, (count, 1))
        fraction, multiplier = CASES[case]
        delays = self._delay[:, 0] if self._delay is not None else np.zeros(count)
        self.active = np.zeros(count, dtype=bool)
        for delay in np.unique(delays):
            order = draws.permutation(np.flatnonzero(delays == delay))
            n = len(order) * fraction
            if int(n) != n:
                raise ValueError("Use full blocks per family, layout and motor delay")
            self.active[order[: int(n)]] = True
        self.gradient = multiplier * self.slope * self.active[:, None]

    def acceleration(self):
        # Negative gradient of a Gaussian potential. The field vanishes at
        # the starting pose and decays far away from the ridge.
        along = ((self._x[0] - self.origin) * self.axis).sum(axis=1, keepdims=True)
        return self.axis * self.gradient * along * np.exp(-0.5 * (along / WIDTH) ** 2)

    def _tick(self, requested):
        # A velocity kick followed by the unmodified damped physics tick.
        # This leaves actuator state, delays, contacts and sensor maps intact.
        self._v[0, self.active] += DT * self.acceleration()[self.active]
        super()._tick(requested)


def fit(init, case, *, episodes=EPISODES, epochs=8):
    latency_selection.seeds(init)
    if case not in CASES:
        raise ValueError("Unknown field mixture")
    family, ticks, _, _ = RECIPE
    return latency_training.fit(
        init,
        family,
        ticks=ticks,
        episodes=episodes,
        epochs=epochs,
        batch_factory=partial(FieldBatch, case=case),
    )


def measure(init, case, archives=ARCHIVES):
    draws = latency_selection.seeds(init)
    _, ticks, penalty, rule = RECIPE
    net, steps = fit(init, case)
    if steps != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Unexpected update or parameter budget")
    checkpoint = proposal_sampling.ARCHIVES / f"ends-4-{init}.npz"
    if case == "base" and checkpoint.is_file():
        saved = demo.load(checkpoint, centered=True)
        if any(a.tobytes() != b.tobytes() for a, b in zip(net.weights, saved.weights, strict=True)):
            raise ValueError("Reference training weights changed")
    if archives:
        archives.mkdir(exist_ok=True, parents=True)
        demo.save(net, archives / f"{case}-{init}.npz")
    row = control_selection.assess(selection.configure(net, penalty), ticks, rule, draws)
    if case == "base":
        raw = json.loads(control_choice.SOURCE.read_text())
        reference = next(r for r in raw["runs"] if r["case"] == BASELINE and r["init"] == init)
        if any(reference[k] != v for k, v in row.items()):
            raise ValueError("Reference trajectory or goal check changed")
    means = [np.mean([t["mean"] for t in row[k]]) for k in ("trials", "delayed")]
    print(f"{init} {case} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return {"init": init, "case": case, "updates": steps, **row}


def displaced(body):
    """Keep anchors, spring rest vectors and pending commands fixed."""
    nearby = deepcopy(body)
    nearby._x[0] += EPS * body.axis
    nearby._observation = nearby._read()
    return nearby


def separation(body, nearby):
    return np.linalg.norm(nearby._x[0] - body._x[0], axis=1) / EPS


def mechanics(init, case, *, episodes=EPISODES):
    """Measure perturbation growth under the same open-loop commands, never as labels."""
    latency_selection.seeds(init)
    profile, ticks, _, _ = RECIPE
    n = episodes // len(SHAPES)
    count = n // len(FAMILIES)
    if episodes != count * len(FAMILIES) * len(SHAPES):
        raise ValueError("Expected complete layout and family blocks")
    ratios = []
    boundary = changed = 0
    inside = np.zeros(len(rank_training.PREFIXES), dtype=int)
    fork_growth = np.zeros_like(inside)
    fork_ids = {step: i for i, step in enumerate(rank_training.PREFIXES)}
    for layout, (sensors, motors) in enumerate(SHAPES):
        delays = latency_training.delays(init, layout, n, profile).reshape(len(FAMILIES), count)
        for slot, family in enumerate(FAMILIES):
            kwargs = {
                "family": family,
                "sensors": sensors,
                "motors": motors,
                "ticks": ticks,
                "delay_ticks": delays[slot],
            }
            rng = np.random.default_rng([init, 30, layout, slot])
            other_rng = deepcopy(rng)
            body = FieldBatch(rng, count, case=case, **kwargs)
            original = Batch(other_rng, count, **kwargs)
            for name in (
                "_x",
                "_v",
                "_goal",
                "_axes",
                "_gain",
                "_response",
                "_delay",
                "observation",
            ):
                if not np.array_equal(getattr(body, name), getattr(original, name)):
                    raise ValueError(f"Unmatched starting conditions for {name}")
            commands = rng.uniform(-1, 1, (LENGTH, count, motors))
            if not np.array_equal(commands, other_rng.uniform(-1, 1, commands.shape)):
                raise ValueError("The added field changed the command stream")

            changed += int(body.active.sum())
            nearby = displaced(body)
            for step, action in enumerate(commands, 1):
                fork = fork_ids.get(step - 1)
                if fork is not None:
                    offset = ((body._x[0] - body.origin) * body.axis).sum(axis=1)
                    inside[fork] += (body.active & (abs(offset) < WIDTH)).sum()
                    perturbed = displaced(body)
                body.step(action)
                original.step(action)
                if not np.array_equal(body.observation[~body.active], original.observation[~body.active]):
                    raise ValueError("An unaffected trajectory changed")
                if fork is not None:
                    # Check the two-command window that actually supplies labels.
                    # The true branch already took its first step on the main path.
                    held = deepcopy(body)
                    held.step(action)
                    perturbed.step(action)
                    perturbed.step(action)
                    fork_growth[fork] += (separation(held, perturbed) > FORK_GROWTH).sum()
                if step <= PROBE_STEPS:
                    nearby.step(action)
                    if step == PROBE_STEPS:
                        ratios.append(separation(body, nearby))
                boundary += int(np.any(abs(body._x[0]) >= 1.5, axis=1).sum())
    ratio = np.concatenate(ratios)
    if len(ratio) != episodes or not np.isfinite(ratio).all() or changed != episodes * CASES[case][0]:
        raise ValueError("Incomplete simulation diagnostic")
    return {
        "changed": changed,
        "median_ratio": float(np.median(ratio)),
        "growing": int((ratio > GROWTH).sum()),
        "inside": inside.tolist(),
        "fork_growth": fork_growth.tolist(),
        "at_wall": boundary,
    }


def evaluate(init, case, archives):
    return {**measure(init, case, archives), "mechanics": mechanics(init, case)}


def settings():
    return {
        "cases": CASES,
        "inits": selection.INITS,
        "bodies": screen.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "recipe": RECIPE,
        "episodes": EPISODES,
        "steps": LENGTH,
        "dt": DT,
        "delay": timing_check.DELAY,
        "duration": command_interval.DURATION,
        "width": WIDTH,
        "gradient": GRADIENT,
        "perturbation": EPS,
        "probe_steps": PROBE_STEPS,
        "growth_threshold": GROWTH,
        "fork_growth_threshold": FORK_GROWTH,
        "prefixes": rank_training.PREFIXES.tolist(),
    }


def summarize(raw):
    """Validate matched runs and keep one main score per independent training fit."""
    records = raw["runs"]
    expected = json.loads(json.dumps(settings()))
    if any(raw.get(k) != v for k, v in expected.items()) or control_selection.CASES[BASELINE] != RECIPE:
        raise ValueError("Unexpected instability study settings")
    if [(r["case"], r["init"]) for r in records] != list(product(CASES, selection.INITS)):
        raise ValueError("Expected each paired fit once, in case order")
    data = json.loads(control_choice.SOURCE.read_text())
    reference = {r["init"]: r for r in data["runs"] if r["case"] == BASELINE}
    forks = EPISODES * len(rank_training.PREFIXES)
    for row in records:
        probe = row["mechanics"]
        if row["updates"] != 8192 or probe["changed"] != EPISODES * CASES[row["case"]][0]:
            raise ValueError("Training budget changed")
        if not (0 <= probe["growing"] <= EPISODES and 0 <= probe["at_wall"] <= EPISODES * LENGTH):
            raise ValueError("Invalid mechanics diagnostic count")
        for field, limit in (("inside", probe["changed"]), ("fork_growth", EPISODES)):
            counts = probe[field]
            if len(counts) != len(rank_training.PREFIXES) or any(
                type(n) is not int or not 0 <= n <= limit for n in counts
            ):
                raise ValueError("Invalid fork count")
        if not (np.isfinite(probe["median_ratio"]) and probe["median_ratio"] >= 0):
            raise ValueError("Invalid perturbation growth")
        if row["case"] == "base":
            prior = reference[row["init"]]
            if any(row[k] != prior[k] for k in ("trials", "delayed", "goals", "moving")):
                raise ValueError("Reference trajectories no longer agree")
    scores = control_choice.summarize_runs(records, dict.fromkeys(CASES, RECIPE[1]), latency_selection.seeds)
    for case, values in scores.items():
        rows = [r for r in records if r["case"] == case]
        for name in screen.BODIES:
            values[f"delay_{name}"] = np.array(
                [np.mean([t["mean"] for t in r["delayed"] if t["body"] == name]) for r in rows]
            )
        values["combined"] = (values["main"] + values["delayed"]) / 2
        values["growth_fraction"] = np.array([r["mechanics"]["growing"] / EPISODES for r in rows])
        values["inside_fraction"] = np.array([sum(r["mechanics"]["inside"]) / forks for r in rows])
        values["fork_growth_fraction"] = np.array([sum(r["mechanics"]["fork_growth"]) / forks for r in rows])
        values["wall_fraction"] = np.array([r["mechanics"]["at_wall"] / (EPISODES * LENGTH) for r in rows])
    return scores


def display(scores):
    print("Failure order", *transfer_check.FAILURES)
    for case, result in scores.items():
        print(case)
        for k, values in result.items():
            diff = values - scores["base"][k]
            if k.endswith("_failures"):
                print(f"  {k} {values.tolist()} ({diff.tolist()})")
            elif k.endswith("_fraction"):
                print(f"  {k} {values.mean():.3%}")
            else:
                print(f"  {k} {values.mean():+.5f} ({diff.mean():+.5f}, {(diff > 0).sum()}/{len(diff)} fits ahead)")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Verify and report an existing output file",
    )
    args = parser.parse_args()
    if not args.summarize:
        jobs = [(i, k, args.archives) for k, i in product(CASES, selection.INITS)]
        run(args, jobs, evaluate, **settings())
    display(summarize(json.loads(args.output.read_text())))
