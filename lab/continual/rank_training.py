"""Fit two-step forecasts at matched alternative commands on generated physics."""

from copy import copy, deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from ..transfer.model import SCALE
from . import balanced, candidates, center_path, context_learning, demo, screen
from .context import ContextAgent, examples
from .core import train
from .data import LENGTH, SHAPES
from .goals import shifted_examples
from .lifetime import STEPS, schedule
from .run import arguments, run
from .worlds import FAMILIES, TICKS, Batch

STRENGTH = {"fork": 0.0, "gap": 12.0, "strong": 60.0, "zero_fork": 0.0, "zero": 12.0, "zero_strong": 60.0}
MIXED = ("mix_strong", "mix_zero_strong")
VARIANTS = (*STRENGTH, *MIXED)
STRIDE = 4
PREFIXES = np.arange(STRIDE - 1, LENGTH, STRIDE)
BRANCH_SIGNS = np.array([1.0, 1.0, -1.0, -1.0])


def collect(
    seed,
    shape_id,
    slot,
    count,
    *,
    zero=False,
    shapes=SHAPES,
    horizon=2,
    continuation="zero",
    ticks=TICKS,
    delay_ticks=None,
    batch_factory=Batch,
    commands=None,
):
    """Keep the original trajectory intact while measuring two held commands at each fork."""
    if horizon < 2 or continuation not in ("zero", "random", "hold"):
        raise ValueError("Expected at least two held steps and a known continuation")
    sensors, motors = shapes[shape_id]
    rng = np.random.default_rng([seed, 30, shape_id, slot])
    body = batch_factory(
        rng, count, family=FAMILIES[slot], sensors=sensors, motors=motors, ticks=ticks, delay_ticks=delay_ticks
    )
    actions = rng.uniform(-1, 1, (LENGTH, count, motors))
    if commands is not None:
        actions = commands(actions, seed, shape_id, slot)
        if actions.shape != (LENGTH, count, motors) or not np.isfinite(actions).all() or np.max(np.abs(actions)) > 1:
            raise ValueError("Expected a complete sequence of bounded training commands")
    readings = [body.observation]
    outcomes = []
    for t, action in enumerate(actions):
        fork = t % STRIDE == STRIDE - 1
        if fork:
            other = deepcopy(body)
        body.step(action)
        readings.append(body.observation)
        if fork:
            held = deepcopy(body)
            held.step(action)
            alternative = np.zeros_like(action) if zero else -action
            other.step(alternative)
            first = other.observation
            other.step(alternative)
            ends = [body.observation, held.observation, first, other.observation]
            # Optional delayed labels. Both copies get the same independent
            # tail unless we explicitly test holding the original proposals.
            for _ in range(horizon - 2):
                tail = rng.uniform(-1, 1, action.shape) if continuation == "random" else np.zeros_like(action)
                held.step(action if continuation == "hold" else tail)
                other.step(alternative if continuation == "hold" else tail)
                ends.extend((held.observation, other.observation))
            outcomes.append(ends)
    # Branch order is observed command then alternative, each held twice.
    endpoints = np.asarray(outcomes).transpose(2, 0, 1, 3)
    return np.stack(readings, axis=1), actions.swapaxes(0, 1), endpoints


def dataset(seed, shape_id, episodes, history, *, zero=False, shapes=SHAPES, include_base=False):
    """Apply one shifted-goal draw per episode to both the prefix and all continuations."""
    if episodes < len(FAMILIES) or episodes % len(FAMILIES):
        raise ValueError("Use the same positive number of episodes per family")
    streams = [
        collect(seed, shape_id, i, episodes // len(FAMILIES), zero=zero, shapes=shapes) for i in range(len(FAMILIES))
    ]
    observations, actions, endpoints = (np.concatenate(col) for col in zip(*streams, strict=True))
    sensors = observations.shape[-1]
    all_readings = np.concatenate((observations, endpoints.reshape(episodes, -1, sensors)), axis=1)
    # Use the established relabelling rule on the appended endpoints. No fork
    # reading or reward may enter the caller's measured prefix.
    relabel = shifted_examples(lambda x, u, r, h: r, seed)
    rewards = relabel(all_readings, actions, np.empty((episodes, all_readings.shape[1] - 1)), history)
    return pack_branches(observations, actions, endpoints, rewards, history, zero=zero, include_base=include_base)


def pack_branches(observations, actions, endpoints, rewards, history, *, zero=False, include_base=False):
    """Pack measured prefixes and branch labels. Rewards cover the base trajectory then the flattened endpoints."""
    n, _, sensors = observations.shape
    expected = (n, len(PREFIXES), 4, sensors)
    if endpoints.shape != expected or rewards.shape != (n, LENGTH + 4 * len(PREFIXES)):
        raise ValueError("Expected one trajectory and four measured outcomes per branch point")
    base = examples(observations, actions, rewards[:, :LENGTH], history)
    packed, command, _ = base
    before = observations[:, PREFIXES].reshape(-1, 1, 1, sensors)
    after = endpoints.reshape(-1, 2, 2, sensors)
    delta = after - np.concatenate((np.repeat(before, 2, axis=1), after[:, :, :1]), axis=2)
    target = np.concatenate((delta, rewards[:, LENGTH:].reshape(-1, 2, 2, 1)), axis=-1)
    action = command[STRIDE - 1 :: STRIDE]
    alternative = np.zeros_like(action) if zero else -action
    fork = packed[STRIDE - 1 :: STRIDE], np.stack((action, alternative), axis=1), target
    if include_base:
        # Group four one-step examples per row to match four branch endpoints.
        return fork, tuple(x.reshape(-1, 4, *x.shape[1:]) for x in base)
    return fork


class RankLoss:
    """Train the original readout and dynamics with additional relative reward supervision."""

    def __init__(self, model, strength):
        if strength < 0 or not np.isfinite(strength):
            raise ValueError("Expected a finite nonnegative contrast weight")
        self.model, self.weights, self.dynamics = model, model.weights, model.dynamics
        self.strength = strength

    def loss_and_gradients(self, packed, actions, target):
        if actions.ndim != 3 or actions.shape[1] != 2 or target.ndim != 4 or target.shape[:3] != (len(actions), 2, 2):
            raise ValueError("Expected two outcomes per step on two matched branches")
        commands = actions.reshape(-1, 1, actions.shape[-1])
        history = packed.repeat(2, axis=0)[:, None]
        return center_path.PairLoss(self, "path").loss_and_gradients(
            np.broadcast_to(history, (len(commands), 2, *packed.shape[1:])),
            commands.repeat(2, axis=1),
            target.reshape(-1, 2, target.shape[-1]),
        )

    def _values(self, past, readings, memory):
        # All four queries use the same measured prefix. Solve just once for
        # each group and evaluate all four values with the same correction.
        model = self.model
        gain, _ = model._gain(past[::4], readings.shape[1])
        features, alpha, _ = model._fit(memory[::4], gain[:, None])
        x = readings.reshape(-1, 4, readings.shape[-1])
        values, _, scaled, _ = model._features(x, gain[:, None])
        flat = scaled.reshape(len(values), 4, -1)
        weights = (alpha[:, None] @ features)[:, 0]
        bias = (alpha * memory[::4, :, -1]).sum(axis=1)
        return values + np.matvec(flat, weights) / np.sqrt(flat.shape[-1]) + bias[:, None]

    def _endpoint_loss(self, past, now, memory, prediction, delta, reward):
        if not self.strength:
            return self.model._endpoint_loss(past, now, memory, prediction, delta, reward)

        # d is half the error on the difference of the two predicted mean rewards.
        # Adding strength * mean(d²) / 2 gives signed extra derivatives ±strength*d
        # in units of the original per-endpoint reward error. Feed exactly those
        # derivatives into the existing analytic gradient via shifted targets.
        values = self._values(past, now + SCALE * prediction, memory)
        d = (values - reward.reshape(-1, 4)) @ BRANCH_SIGNS / 4
        adjusted = reward - (self.strength * d[:, None] * BRANCH_SIGNS).ravel()
        loss, grad, readout = self.model._endpoint_loss(past, now, memory, prediction, delta, adjusted)
        # Undo the change in scalar loss from the gradient-only substitution.
        correction = 0.5 * self.strength * (1 + self.strength) * np.mean(d**2)
        return float(loss - correction), grad, readout


class MixedLoss(RankLoss):
    """Interleave real histories and held commands without changing labels per update."""

    def loss_and_gradients(self, packed, actions, target):
        if target.ndim == 3:
            return self.model.loss_and_gradients(*(x.reshape(-1, *x.shape[2:]) for x in (packed, actions, target)))
        return super().loss_and_gradients(packed, actions, target)


def fit(init, variant="gap", *, episodes=center_path.EPISODES, epochs=center_path.PASSES):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown branch objective {variant!r}")
    mixed = variant in MIXED
    variant = variant.removeprefix("mix_")
    if mixed and epochs % 2:
        raise ValueError("Mixed training requires an even number of passes")
    stride = len(FAMILIES) * len(SHAPES)
    if episodes < stride or episodes % stride:
        raise ValueError("Use a positive balanced mixture across training families and shapes")
    model = balanced.BalancedProbe(init, "motion", True)
    zero = variant.startswith("zero")
    data = [
        dataset(init, i, episodes // len(SHAPES), model.history, zero=zero, include_base=mixed)
        for i in range(len(SHAPES))
    ]
    if mixed:
        data = [batch for group in zip(*data, strict=True) for batch in group]
        epochs //= 2
    trainer = MixedLoss if mixed else RankLoss
    updates = train(trainer(model, STRENGTH[variant]), data, init, epochs=epochs, batch=32)
    return model, updates


def compare_choices(models, body, seed):
    """Audit the same 12 decisions on the default controller's trajectory for every fit.

    All observers share the exact same measured history. They can differ only in
    the learned weights or the readout penalty. The simulated alternatives are
    evaluated after all observers have submitted their choices.
    """
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    sampled = candidates.sample_steps(draws)
    models = {name: copy(m) for name, m in models.items()}
    for model in models.values():
        model.gains = None
    agent = ContextAgent(models["centered"], "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    samples, rewards = [], []
    for t, (explore, command, proposals) in enumerate(draws):
        if not explore:
            command = agent.choose(before, proposals, horizon=2)
        if t in sampled:
            choices = {}
            for name, model in models.items():
                observer = copy(agent)
                observer.model = model
                scores = observer.forecasts(before, proposals, horizon=2).mean(axis=1)
                choices[name] = int(scores.argmax())
            chosen = choices["centered"]
            if not np.array_equal(command, proposals[chosen]):
                raise RuntimeError("The audit changed the original choice")
            forks = candidates.evaluate_candidates(body, proposals)
            actual = forks.mean(axis=1)
            samples.append(
                {
                    "step": t + 1,
                    "choices": choices,
                    "reward": {key: float(actual[index]) for key, index in choices.items()},
                    "zero": float(actual[0]),
                    "best": float(actual.max()),
                }
            )
        reward = body.step(command)
        if t in sampled and reward != forks[chosen, 0]:
            raise RuntimeError("A simulated branch disagrees with the live command")
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        rewards.append(reward)
        before = after
    return {"seed": seed, "mean": float(np.mean(rewards)), "samples": samples}


def penalties(variant):
    """All exploratory readout settings actually tried on the development runs."""
    if variant in ("gap", "zero_strong"):
        return (0.01, 0.3, 1.0, 3.0, 10.0)
    if variant in MIXED or variant == "zero_fork":
        return (0.01, 1.0)
    return (0.01, 1.0, 3.0)


def measure(init, cache=None):
    """Rebuild the development sweep and its separate, same-state diagnostics."""
    seeds = screen.seeds(init)
    trials, changed, observers = {}, {}, {}
    for variant in ("centered", "path", *VARIANTS):
        baseline = variant in ("centered", "path")
        if cache is None:
            model, _ = screen.fit(init, variant) if baseline else fit(init, variant)
        else:
            source = "reference" if baseline else "rank"
            model = demo.load(cache / source / f"{variant}-{init}.npz", centered=True)
        for penalty in (0.01, 1.0) if baseline else penalties(variant):
            view = copy(model)
            view.penalty = penalty
            key = variant if penalty == 0.01 else f"{variant}_p{penalty:g}"
            trials[key] = screen.evaluate(view, init)
            if (baseline or variant in ("zero_fork", "zero_strong")) and penalty in (0.01, 1.0):
                observers[key] = view
        if variant in ("centered", "zero_strong"):
            cases = {"centered" if baseline else "unmodified": model}
            if not baseline:
                for case in ("slope", "full-slope", "tenth", "ridge"):
                    cases[case] = context_learning.calibrate(model, case)
                    if case != "ridge":  # Already evaluated as zero_strong_p1.
                        trials[f"{variant}_{case}"] = screen.evaluate(cases[case], init)
            for case, view in cases.items():
                changed[case] = [
                    context_learning.goals(view, family, seed) for family, seed in product(FAMILIES, seeds)
                ]
    audit = [
        {"body": name, **compare_choices(observers, screen.body(name, seed), seed)}
        for name, seed in product(screen.BODIES, seeds)
    ]
    for row, original in zip(audit, trials["centered"], strict=True):
        if any(row[key] != original[key] for key in ("seed", "body", "mean")):
            raise RuntimeError("The audit altered the default trajectory")
    return {"init": init, "trials": trials, "changed": changed, "audit": audit}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--from-cache", type=Path, help="Reuse fitted weights in this development directory")
    args = parser.parse_args()
    run(
        args,
        [(init, args.from_cache) for init in screen.INITS],
        measure,
        variants=VARIANTS,
        bodies=screen.BODIES,
        families=FAMILIES,
        episodes=center_path.EPISODES,
        epochs=center_path.PASSES,
        samples=candidates.SAMPLES,
    )
