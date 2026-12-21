"""Renew a hidden local acceleration field throughout generated training episodes."""

import hashlib
import json
from argparse import Namespace
from copy import deepcopy
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    control_choice,
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    reached_branches,
    scale_current,
    screen,
    selection,
    unstable_training,
)
from .data import LENGTH, SHAPES
from .run import arguments, run
from .worlds import FAMILIES, Batch

CASES = {
    "base": "base",
    "repeat-hill": "hill-half",
    "repeat-steep": "steep-hill",
    "repeat-well": "steep-well",
}
GAPS = (11, 25)  # inclusive physics ticks
OFFSET = 0.06
ARCHIVES = screen.ROOT / "disturbance"
RECIPE = unstable_training.RECIPE
EPISODES = unstable_training.EPISODES


class RenewingBatch(unstable_training.FieldBatch):
    """Keep the original axis and slope. Move only the origin of the field."""

    def __init__(self, rng, count, *, case, **kwargs):
        if case not in CASES:
            raise ValueError("Unknown disturbance mixture")
        super().__init__(rng, count, case=CASES[case], **kwargs)
        # A separate stream leaves both the initial hill and the command
        # sequence untouched. Forks copy the clock and the generator state.
        self._events = rng.spawn(1)[0]
        self.clock = 0
        self.next_tick = self._intervals(count)
        self.renewals = np.zeros(count, dtype=int)

    def _intervals(self, n):
        return self._events.integers(GAPS[0], GAPS[1] + 1, n)

    def _tick(self, requested):
        super()._tick(requested)
        self.clock += 1
        due = self.active & (self.clock == self.next_tick)
        n = int(due.sum())
        if n:
            # At the boundary the field moves relative to this copy's current
            # position. It first affects velocity on the next physics tick.
            shift = self._events.choice((-OFFSET, OFFSET), size=(n, 1))
            self.origin[due] = self._x[0, due] + shift * self.axis[due]
            self.next_tick[due] += self._intervals(n)
            self.renewals[due] += 1


def fit(init, case, *, episodes=EPISODES, epochs=8):
    if case not in CASES:
        raise ValueError("Unknown disturbance mixture")
    profile, ticks, _, _ = RECIPE
    return latency_training.fit(
        init, profile, ticks=ticks, episodes=episodes, epochs=epochs, batch_factory=partial(RenewingBatch, case=case)
    )


def train_archive(init, case, archives):
    net, steps = fit(init, case)
    if steps != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    if case == "base":
        scale_current.verify_weights(net, init, scale_current.REFERENCE)
    path = archives / f"{case}-{init}.npz"
    demo.save(net, path)
    print(f"Trained {case} {init}", flush=True)
    return {
        "init": init,
        "case": case,
        "updates": steps,
        "parameters": 4058,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _paired_worlds(init, case, layout, slot, delays):
    sensors, motors = SHAPES[layout]
    kwargs = {"family": FAMILIES[slot], "sensors": sensors, "motors": motors, "ticks": RECIPE[1], "delay_ticks": delays}
    rng = np.random.default_rng([init, 30, layout, slot])
    control = deepcopy(rng)
    count = len(delays)
    body = RenewingBatch(rng, count, case=case, **kwargs)
    original = Batch(control, count, **kwargs)
    for key in ("_x", "_v", "_goal", "_axes", "_gain", "_response", "_delay", "_pending", "observation"):
        if not np.array_equal(getattr(body, key), getattr(original, key)):
            raise ValueError(f"Unmatched starting conditions for {key}")
    actions = rng.uniform(-1, 1, (LENGTH, count, motors))
    if not np.array_equal(actions, control.uniform(-1, 1, actions.shape)):
        raise ValueError("Disturbances changed the command stream")
    return body, original, actions


def _probe(body, action):
    """Local sensitivity on one held command. Probe copies never supply labels."""
    actual = deepcopy(body)
    nearby = unstable_training.displaced(body)
    for _ in range(2):
        actual.step(action)
        nearby.step(action)
    if not np.array_equal(actual.next_tick, nearby.next_tick):
        raise ValueError("Perturbation changed the disturbance schedule")
    ratio = unstable_training.separation(actual, nearby)
    if not np.isfinite(ratio).all():
        raise ValueError("Non-finite local sensitivity")
    return actual, ratio > unstable_training.FORK_GROWTH


def reward_gap(init, case, *, episodes=EPISODES):
    """Replay the actual reached-goal labels and compare mean rewards on the two paths."""
    profile, ticks, _, _ = RECIPE
    n = episodes // len(SHAPES)
    if episodes < 1 or episodes != n * len(SHAPES):
        raise ValueError("Use equally many episodes per layout")
    total = np.zeros(len(rank_training.PREFIXES))
    for layout in range(len(SHAPES)):
        labels = reached_branches.labelled(
            init,
            layout,
            n,
            8,
            variant="future",
            ticks=ticks,
            delay_ticks=latency_training.delays(init, layout, n, profile),
            batch_factory=partial(RenewingBatch, case=case),
        )
        target = rank_training.pack_branches(*labels, 8, zero=True)[-1]
        rewards = target[..., -1].reshape(n, len(total), 2, 2).mean(axis=-1)
        total += np.abs(rewards[:, :, 0] - rewards[:, :, 1]).sum(axis=0)
    return (total / episodes).tolist()


def mechanics(init, case, *, episodes=EPISODES):
    """Check all forks of the actual training distribution, including both held alternatives."""
    profile, ticks, _, _ = RECIPE
    n = episodes // len(SHAPES)
    count = n // len(FAMILIES)
    if episodes < 1 or episodes != count * len(FAMILIES) * len(SHAPES):
        raise ValueError("Use complete layout and family blocks")
    forks = {step: i for i, step in enumerate(rank_training.PREFIXES)}
    events = {
        key: np.zeros(len(forks), dtype=int)
        for key in ("inside", "fork_growth", "zero_growth", "renewed", "renewed_growth")
    }
    gap = np.zeros(len(forks))
    active = renewals = repeated = four = at_wall = 0
    for layout in range(len(SHAPES)):
        delays = latency_training.delays(init, layout, n, profile).reshape(len(FAMILIES), count)
        for slot, block in enumerate(delays):
            body, original, actions = _paired_worlds(init, case, layout, slot, block)
            active += int(body.active.sum())
            hits = np.zeros(count, dtype=int)
            for step, action in enumerate(actions):
                if step in forks:
                    j = forks[step]
                    offset = ((body._x[0] - body.origin) * body.axis).sum(axis=1)
                    events["inside"][j] += (body.active & (abs(offset) < unstable_training.WIDTH)).sum()
                    # A renewal on the final tick does not act within this window.
                    renewed = body.active & (body.next_tick < body.clock + 2 * ticks)
                    held, growth = _probe(body, action)
                    zero, zero_growth = _probe(body, np.zeros_like(action))
                    if not np.array_equal(held.next_tick, zero.next_tick):
                        raise ValueError("Branch commands changed the disturbance schedule")
                    gap[j] += np.linalg.norm(held._x[0] - zero._x[0], axis=1).sum()
                    events["fork_growth"][j] += growth.sum()
                    events["zero_growth"][j] += zero_growth.sum()
                    events["renewed"][j] += renewed.sum()
                    events["renewed_growth"][j] += (renewed & growth).sum()
                    hits += growth
                body.step(action)
                original.step(action)
                if not np.array_equal(body.observation[~body.active], original.observation[~body.active]):
                    raise ValueError("An unaffected trajectory changed")
                at_wall += int(np.any(abs(body._x[0]) >= 1.5, axis=1).sum())
            repeated += int((hits >= 2).sum())
            four += int((hits >= 4).sum())
            renewals += int(body.renewals.sum())
    fraction, _ = unstable_training.CASES[CASES[case]]
    if active != episodes * fraction or not np.isfinite(gap).all():
        raise ValueError("Invalid disturbance diagnostic")
    if not active * (LENGTH * ticks // GAPS[1]) <= renewals <= active * (LENGTH * ticks // GAPS[0]):
        raise ValueError("Renewal count outside the scheduled range")
    return {
        "changed": active,
        "renewals": renewals,
        "at_wall": at_wall,
        "two_or_more": repeated,
        "four_or_more": four,
        "position_gap": (gap / episodes).tolist(),
        "reward_gap": reward_gap(init, case, episodes=episodes),
        **{key: values.tolist() for key, values in events.items()},
    }


def score(record, archives):
    init, case = record["init"], record["case"]
    draws = latency_selection.seeds(init)
    path = archives / f"{case}-{init}.npz"
    if record["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint changed after training")
    if record["updates"] != 8192 or record["parameters"] != 4058:
        raise ValueError("Unexpected training budget")
    _, ticks, penalty, rule = RECIPE
    model = selection.configure(demo.load(path, centered=True), penalty)
    row = {**record, **control_selection.assess(model, ticks, rule, draws), "mechanics": mechanics(init, case)}
    if case == "base":
        scale_current.verify_default(row, json.loads(control_choice.SOURCE.read_text()))
    path.with_suffix(".json").write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    means = [np.mean([s["mean"] for s in row[key]]) for key in ("trials", "delayed")]
    print(f"Scored {case} {init} {means[0]:+.5f} {means[1]:+.5f}", flush=True)
    return row


def settings():
    meta = unstable_training.settings()
    for key in ("probe_steps", "growth_threshold"):
        del meta[key]
    return {
        **meta,
        "cases": CASES,
        "fields": {k: unstable_training.CASES[v] for k, v in CASES.items()},
        "gaps": GAPS,
        "offset": OFFSET,
        "epochs": 8,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--score-archives", action="store_true", help="Score this study's completed training manifest")
    args = parser.parse_args()
    pairs = list(product(CASES, selection.INITS))
    manifest = args.archives / "trained.json"
    if not args.score_archives:
        jobs = [(i, k, args.archives) for k, i in pairs]
        run(Namespace(output=manifest, jobs=args.jobs), jobs, train_archive, cases=CASES)
    data = json.loads(manifest.read_text())
    if data["cases"] != CASES or [(r["case"], r["init"]) for r in data["runs"]] != pairs:
        raise ValueError("Expected the complete ordered set of training runs")
    run(args, [(r, args.archives) for r in data["runs"]], score, **settings())
