"""Test motor command amplitudes and learn global score corrections on generated worlds."""

from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from . import demo, screen, selection
from .context import ContextAgent
from .core import advance
from .data import SHAPES
from .generalize import Baseline
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run
from .worlds import FAMILIES, TICKS, Batch

CACHE = screen.ROOT / "delayed"
SCALES = {"half": 0.5, "quarter": 0.25, "eighth": 0.125, "sixteenth": 0.0625, "tiny": 0.03125}
MIXES = {"mixed": (1.0, 0.25, 0.0625), "small-mix": (0.25, 0.0625, 0.015625)}
PENALTIES = {"l2-5": 1e-5, "l2-4": 1e-4, "l2-3": 1e-3, "l2-2": 1e-2, "l2-1": 0.1}
RULES = ("zero", "greedy", *SCALES, *MIXES, *PENALTIES)
PREFIXES = (0, 2, 8, 16)
COUNT = 16
STREAM = 1817
GENERATED = ("global", "relative", "ridge", "history", "paired")
LEARNED = tuple(f"{name}-{h}" for name, h in product(GENERATED, (2, 5)))
CONTEXT = ("motion2", "motion4", "innovation", "variation")
ADAPTIVE = tuple(f"{name}-{h}" for name, h in product(CONTEXT, (2, 5)))
RESIDUALS = ("sensor2", "sensor4", "reward2", "reward4", "joint")
SURPRISE = tuple(f"{name}-{h}" for name, h in product(RESIDUALS, (2, 5)))
MIDDLE = tuple(f"{name}-{h}" for name, h in product(("joint", "reward2", "reward4"), (3, 4)))
SCALED = ("relSensor", "relReward", "relJoint")
RELATIVE = tuple(f"{name}-{h}" for name, h in product(SCALED, (2, 5)))
REPLICATION = tuple(f"relJoint-{h}" for h in range(2, 6))
ERROR_RULES = SURPRISE + MIDDLE + RELATIVE + ("relJoint-3", "relJoint-4")
CALIBRATED = LEARNED + ADAPTIVE + ERROR_RULES


def width(rule):
    """Keep earlier calibration vectors loadable without later exploratory features."""
    if rule in LEARNED:
        return 9
    fields = CONTEXT
    if rule in ERROR_RULES:
        fields += RESIDUALS
    if rule in RELATIVE or rule in REPLICATION:
        fields += SCALED
    return 9 + len(fields)


def proposals(options, rule):
    """Preserve zero and the original antithetic pairs, rescaling both signs equally."""
    if rule in SCALES:
        return options * SCALES[rule]
    if rule in MIXES:
        scales = MIXES[rule]
        if len(options) != 25:
            raise ValueError("Mixed scales require twelve pairs plus zero")
        scaled = options.copy()
        scaled[1:] *= np.tile(scales, 8)[:, None]
        return scaled
    return options


def predict_pair(model, past, memory, readings, commands):
    """Same two forecasts as ContextAgent, also retain the already computed first prediction."""
    correction = model.adjust(memory, past)
    delta = model.dynamics.predict(past, commands)
    first = readings + delta
    r1 = model.score(first, correction)
    second = first + model.dynamics.predict(advance(past, commands, delta), commands)
    r2 = model.score(second, correction)
    return (r1 + r2) / 2, delta, r1


def residuals(delta, reward, predicted, forecast):
    return np.stack((np.mean((delta - predicted) ** 2, axis=-1), (reward - forecast) ** 2), axis=-1)


class ScaleAgent(ContextAgent):
    def __init__(self, model, seed, rule, correction=None, *, method="frozen"):
        if rule not in RULES + CALIBRATED or rule == "zero":
            raise ValueError(f"Unknown planning rule {rule!r}")
        if (rule in CALIBRATED) != (correction is not None):
            raise ValueError("Provide generated coefficients only for a learned rule")
        if correction is not None:
            correction = np.asarray(correction, dtype=float)
            if correction.shape != (width(rule),) or not np.isfinite(correction).all():
                raise ValueError("Incorrect calibration vector")
        super().__init__(copy(model), method, seed)
        self.model.gains = None
        self.rule, self.correction = rule, correction
        self.error = np.zeros(2)

    def choose(self, observation, candidates, *, horizon, reward=True):
        commands = proposals(candidates, self.rule)
        if horizon != 2 or not reward:
            raise ValueError("This audit uses two-step reward forecasts")
        if self.rule in ERROR_RULES:
            scores, changes, forecasts = predict_pair(self.model, self.past, self.memory, observation[:-1], commands)
        else:
            scores = self.forecasts(observation, commands, horizon=horizon).mean(axis=1)
        raw_scores = scores
        if self.rule in PENALTIES:
            scores -= PENALTIES[self.rule] * np.mean(commands**2, axis=1)
        if self.correction is not None:
            x = features(scores, commands, self.past, self.memory, self.error)
            scores = x[:, : len(self.correction)] @ self.correction
        choice = scores.argmax()
        if self.rule in ERROR_RULES:
            self.predicted = changes[choice], forecasts[choice]
            # Keep raw rewards and adjusted ranks separate for the optional viewer.
            self.decision = int(choice), raw_scores, scores
        return commands[choice].copy()

    def observe(self, action, change, *, before):
        if self.rule in ERROR_RULES:
            sample = residuals(change[:-1], before[-1] + change[-1], *self.predicted)
            self.error += (sample - self.error) / (self.learning.seen + 1)
        super().observe(action, change, before=before)


def visit(model, body, seed, rule="greedy", correction=None):
    """Plan immediately from identical seeded draws. No random actions override the model."""
    draws = [(False, u, menu) for _, u, menu in schedule(seed, 0, body.motors, STEPS, grid=False)]
    agent = Baseline() if rule == "zero" else ScaleAgent(model, seed, rule, correction)
    power = []

    def log(agent, before, action, random, reward, crashes):
        power.append(np.mean(action**2))

    scores, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0, observer=log)
    return {**scores, "power": float(np.mean(power)), "zero": int(np.count_nonzero(np.array(power) == 0))}


def load(init, cache=CACHE):
    screen.seeds(init)
    base = demo.load(Path(cache) / f"2-zero-1.0-{init}.npz", centered=True)
    return selection.configure(base, "p0.001")


def features(scores, actions, past, memory, error=None):
    """Map predictions and causal transitions into gain, effort and context interactions."""
    split = 1 + len(scores) // 2
    if (
        len(scores) < 3
        or actions.shape[0] != len(scores)
        or np.any(actions[0])
        or not np.array_equal(actions[1:split], -actions[split:])
    ):
        raise ValueError("Expected zero followed by paired proposals and their opposites")
    motors = actions.shape[1]
    gap = scores - scores[0]
    effort = np.mean(actions**2, axis=1)
    rewards = memory[memory[:, -1] > 0, -2]
    spread = gap.std()
    contexts = np.array(
        [
            1,
            spread,
            rewards.mean() if len(rewards) else 0,
            rewards.std() if len(rewards) else 0,
            np.sqrt(np.mean(past[:, motors:] ** 2)),
            np.mean(past[:, :motors] ** 2),
        ]
    )
    # The average of +u and -u removes linear effects. The dot product measures
    # continuation of the last action without requiring motor names or polarities.
    even = (gap[1:split] + gap[split:]) / 2
    alignment = actions @ past[-1, :motors] / motors
    motion = past[:, motors:]
    energy = np.mean(motion**2)
    adaptive = np.array([energy, energy**2, np.mean(np.diff(motion, axis=0) ** 2), contexts[3] ** 2])
    if error is not None:
        x, y = error
        adaptive = np.r_[adaptive, x, x**2, y, y**2, x * y, spread * x, spread * y, spread * x * y]
    return np.column_stack(
        (gap, effort[:, None] * contexts, np.r_[0, even, even], alignment, effort[:, None] * adaptive)
    )


def outcomes(body, menus):
    """Branch only a generated batch. Hold twice and then append three zeros."""
    scores = np.empty((*menus.shape[:2], 5))
    for j in range(menus.shape[1]):
        fork = deepcopy(body)
        action = menus[:, j]
        for t in range(5):
            scores[:, j, t] = fork.step(action if t < 2 else np.zeros_like(action))
    return scores


def collect(model, init, i, j, count=COUNT, stream=STREAM, *, ticks=TICKS, pairs=(12,)):
    """Generate prefixes from a mixture of deliberate and random actions."""
    if len(pairs) not in (1, 2) or any(type(n) is not int or n < 1 for n in pairs):
        raise ValueError("Use one fixed count of command pairs or two alternating counts")
    sensors, motors = SHAPES[i]
    rng = np.random.default_rng([init, stream, i, j])
    body = Batch(rng, count, family=FAMILIES[j], sensors=sensors, motors=motors, ticks=ticks)
    memory = np.zeros((count, model.history, sensors + 2))
    past = np.zeros((count, model.history, sensors + motors))
    error, predicted, forecast = np.zeros((count, 2)), np.empty((count, sensors)), np.empty(count)
    powers = 2 ** rng.uniform(-4, 0, (count, 1))
    rows, labels = [], []
    for t in range(max(PREFIXES) + 1):
        readings = body.observation
        draws = rng.uniform(-1, 1, (count, pairs[t % len(pairs)], motors))
        menu = np.concatenate((np.zeros((count, 1, motors)), draws, -draws), axis=1)
        commands = powers * draws[:, 0]
        for k in range(count):
            scores, changes, estimates = predict_pair(model, past[k], memory[k], readings[k], menu[k])
            if t in PREFIXES:
                rows.append(features(scores, menu[k], past[k], memory[k], error[k]))
            if k < count // 2:
                best = scores.argmax()
                commands[k] = menu[k, best]
                predicted[k], forecast[k] = changes[best], estimates[best]
            elif t < max(PREFIXES):
                # The scaled random prefix command need not be in the menu.
                predicted[k] = model.dynamics.predict(past[k], commands[k : k + 1])[0]
                forecast[k] = model.score((readings[k] + predicted[k])[None], model.adjust(memory[k], past[k]))[0]
        if t in PREFIXES:
            labels.append(outcomes(body, menu))
        if t < max(PREFIXES):
            rewards = body.step(commands)
            sample = residuals(body.observation - readings, rewards, predicted, forecast)
            error += (sample - error) / (t + 1)
            past = advance(past, commands, body.observation - readings)
            memory[:, :-1] = memory[:, 1:]
            memory[:, -1, :sensors] = body.observation
            memory[:, -1, -2] = rewards
            memory[:, -1, -1] = 1
    return np.asarray(rows), np.concatenate(labels)


def generated(init, cache=CACHE, count=COUNT, stream=STREAM):
    model = load(init, cache)
    batches = [collect(model, init, i, j, count, stream) for i, j in product(range(len(SHAPES)), range(len(FAMILIES)))]
    return tuple(np.concatenate(group) for group in zip(*batches, strict=True))


def calibrate(rows, labels, rule):
    """Fit a single global ranking rule. Labels are measured only on generated worlds."""
    if rule not in CALIBRATED:
        raise ValueError(f"Unknown generated rule {rule!r}")
    if rows.ndim != 3 or rows.shape[1] != 25 or rows.shape[2] < width(rule) or labels.shape != (len(rows), 25, 5):
        raise ValueError("Expected 25 aligned proposals and five outcomes at every generated prefix")
    name, h = rule.split("-")
    returns = labels[:, :, : int(h)].mean(axis=2)
    extra = CONTEXT + RESIDUALS + SCALED
    weights = np.zeros(width(rule))
    if name in ("global", "relative", *extra):
        column = 9 + extra.index(name) if name in extra else (1 if name == "global" else 2)
        if name in SCALED:
            grid = np.r_[0, np.geomspace(1e-3, 1e9, 49)]
        elif name in RESIDUALS:
            grid = np.r_[0, np.geomspace(1e-6, 1e6, 49)]
        elif name in CONTEXT:
            grid = np.r_[0, np.geomspace(1e-6, 100, 33)]
        else:
            grid = np.r_[0, np.geomspace(1e-6 if name == "global" else 0.001, 1 if name == "global" else 10, 25)]
        choice = (rows[:, :, :1] - rows[:, :, column, None] * grid).argmax(axis=1)
        quality = np.take_along_axis(returns, choice, axis=1).mean(axis=0)
        weights[0], weights[column] = 1, -grid[quality.argmax()]
    else:
        size = {"ridge": 2, "history": 7, "paired": 9}[name]
        x = rows[:, 1:, :size].reshape(-1, size)
        y = (returns[:, 1:] - returns[:, :1]).ravel()
        scale = np.maximum(1e-8, np.sqrt(np.mean(x**2, axis=0)))
        x = x / scale
        weights[:size] = np.linalg.solve(x.T @ x + 0.01 * len(x) * np.eye(size), x.T @ y) / scale
    return weights


def fit(cache=CACHE, jobs=1, rules=LEARNED, *, count=COUNT, stream=STREAM):
    if jobs < 1:
        raise ValueError("Use at least one worker")
    if jobs == 1:
        groups = [generated(i, cache, count, stream) for i in screen.INITS]
    else:
        with ProcessPoolExecutor(max_workers=min(len(screen.INITS), jobs)) as pool:
            tasks = [pool.submit(generated, i, cache, count, stream) for i in screen.INITS]
            groups = [t.result() for t in tasks]
    rows, labels = (np.concatenate(part) for part in zip(*groups, strict=True))
    return {rule: calibrate(rows, labels, rule).tolist() for rule in rules}


def measure(init, rule, cache=CACHE, correction=None, single_init=None):
    seeds = screen.seeds(init)
    model = None if rule == "zero" else load(init if single_init is None else single_init, cache)
    trials = [
        {"body": name, "seed": seed, **visit(model, screen.body(name, seed), seed, rule, correction)}
        for name, seed in product(screen.BODIES, seeds)
    ]
    row = {"init": init, "rule": rule, "trials": trials}
    if single_init is not None:
        row["single_init"] = single_init
    return row


def summarize(runs):
    """Report each fitted rule on full, per-body and per-block visits, including failures."""
    groups = {}
    for row in runs:
        groups.setdefault((row["rule"], row.get("single_init")), []).extend(row["trials"])

    def summary(trials):
        return {
            "n": len(trials),
            "mean": float(np.mean([t["mean"] for t in trials])),
            "crashes": sum(t["crashes"] for t in trials),
            "power": float(np.mean([t["power"] for t in trials])),
            "zero_rate": sum(t["zero"] for t in trials) / (STEPS * len(trials)),
            "all_zero": sum(t["zero"] == STEPS for t in trials),
        }

    for (name, fixed), trials in groups.items():
        if len({(t["body"], t["seed"]) for t in trials}) != len(trials):
            raise ValueError("A rule contains the same visit twice")
        yield {
            "rule": name,
            "single_init": fixed,
            **summary(trials),
            "bodies": {
                body: summary([t for t in trials if t["body"] == body])
                for body in dict.fromkeys(t["body"] for t in trials)
            },
            "blocks": {
                init: summary(group)
                for init in screen.INITS
                if (group := [t for t in trials if t["seed"] in screen.seeds(init)])
            },
        }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--from-cache", type=Path, default=CACHE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--learned", action="store_true", help="Fit on generated worlds before testing")
    group.add_argument("--adaptive", action="store_true", help="Scale command penalties by recent variation")
    group.add_argument("--surprise", action="store_true", help="Learn penalties from past prediction error")
    group.add_argument("--middle", action="store_true", help="Check intermediate and relative error penalties")
    group.add_argument("--cross", action="store_true", help="Cross the shortlisted rule and greedy over the three fits")
    group.add_argument(
        "--replicate",
        action="store_true",
        help="Repeat joint relative calibration on four times as many new generated worlds",
    )
    args = parser.parse_args()
    if args.replicate:
        rules = REPLICATION
    elif args.cross:
        rules = ("greedy", "relJoint-5")
    elif args.middle:
        rules = MIDDLE + RELATIVE
    elif args.surprise:
        rules = SURPRISE
    elif args.adaptive:
        rules = ADAPTIVE
    else:
        rules = LEARNED if args.learned else RULES
    train_rules = [rule for rule in rules if rule in CALIBRATED]
    count, stream = (4 * COUNT, STREAM + 1) if args.replicate else (COUNT, STREAM)
    weights = fit(args.from_cache, args.jobs, train_rules, count=count, stream=stream) if train_rules else {}
    models = screen.INITS if args.cross else (None,)
    jobs = [(i, rule, args.from_cache, weights.get(rule), m) for rule, i, m in product(rules, screen.INITS, models)]
    run(
        args,
        jobs,
        measure,
        bodies=screen.BODIES,
        inits=screen.INITS,
        rules=rules,
        steps=STEPS,
        weights=weights,
        generated_count=count if train_rules else 0,
        stream=stream if train_rules else None,
    )
