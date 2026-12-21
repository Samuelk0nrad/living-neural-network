"""Revisit generated worlds with a frozen controller and train on the resulting histories."""

from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    demo,
    planning_schedule,
    rank_training,
    reached_branches,
    screen,
    selection,
)
from .core import advance, train
from .data import LENGTH, SHAPES
from .goals import _score
from .run import arguments, run
from .worlds import FAMILIES, Batch

EPISODES = 1024
CALIBRATION = "p0.001"
BRANCHES = {"chosen": (0, 1), "probe": (2, 1), "contest": (0, 2)}
# Same rows per layout and same number of updates within each comparison.
CASES = {
    "random": (("random",), 2, 0.0005),
    "chosen": (("chosen",), 2, 0.0005),
    "probe": (("probe",), 2, 0.0005),
    "contest": (("contest",), 2, 0.0005),
    "mixed": (("probe", "random"), 2, 0.0005),
    "dual": (("probe", "chosen"), 2, 0.0005),
    "challenge": (("probe", "contest"), 2, 0.0005),
    "slow-random": (("random",), 2, 0.00015),
    "slow-probe": (("probe",), 2, 0.00015),
    "long-random": (("random",), 8, 0.0005),
    "long-probe": (("probe",), 8, 0.0005),
    "matched": (("matched",), 2, 0.0005),
    "hard": (("hard",), 2, 0.0005),
    "mix-hard": (("probe", "hard"), 2, 0.0005),
}
REPEATED = ("probe", "random", "matched")
ROUNDS = 4
POOLED = {
    "pool-probe": ("probe",),
    "pool-random": ("random",),
    "pool-matched": ("matched",),
    "pool-mixed": ("probe", "matched"),
}


def forecasts(net, past, memory, readings, candidates):
    """Batch independent histories, preserving the deployed two-step full-slope scores."""
    if net.variant != "full-slope":
        raise ValueError("The batched actor expects the full-slope correction")
    n, choices, motors = candidates.shape
    sensors = readings.shape[1]
    gain, _ = net._gain(past, sensors)
    prefix = memory[:, -net.history :, -1]
    memory = memory[:, -net.reward_window :]
    codes, alpha, saved = net._fit(memory, gain[:, None])
    valid, prior = saved[1], saved[-2]
    count = np.maximum(1, valid.sum(axis=1, keepdims=True))

    def center(values):
        return valid * (values - (values * valid).sum(axis=1, keepdims=True) / count)

    # Vectorized context_learning.fraction and its mean-preserving intercept.
    a, b = center(prior), center(memory[..., -2])
    scale = np.clip(1 - (a * b).sum(axis=1) / ((a * a).sum(axis=1) + 0.001), 0, 1)
    weights = (alpha[:, None] @ codes)[:, 0]
    offset = np.matvec(codes, weights).sum(axis=1) / count[:, 0]
    bias = (alpha * valid).sum(axis=1) + (1 - scale) * offset
    weights *= scale[:, None]

    held = candidates.reshape(-1, 1, motors).repeat(2, axis=1)
    delta = net.dynamics.rollout(past.repeat(choices, axis=0), held, valid=prefix.repeat(choices, axis=0)).reshape(
        n, choices, 2, sensors
    )
    delta[:, :, 0] += readings[:, None]
    delta[:, :, 1] += delta[:, :, 0]
    values, _, features, _ = net._features(delta.reshape(n, -1, sensors), gain[:, None])
    flat = features.reshape(n, choices * 2, -1)
    scores = values + np.matvec(flat, weights) / np.sqrt(flat.shape[-1]) + bias[:, None]
    return scores.reshape(n, choices, 2)


def goals(seed, paths, motors):
    """Assign the reference goals *before* letting the model revisit the same worlds.

    Use the original shifted_examples and reached-goal streams in the same order.
    Only the simulator applies the shifts. The actor sees readings and feedback.
    """
    count, frames, sensors = paths.shape
    k = min(2, sensors)
    rng = np.random.default_rng([seed, 611, sensors, motors])
    hidden = rng.uniform(-0.55, 0.55, (count, k))
    hidden[rng.permutation(count)[: round(count / 3)]] = 0
    rng = np.random.default_rng([seed, 940, sensors, motors])
    reached = rng.permutation(count)[: count // 2]
    anchor = rng.integers(1, frames, len(reached))
    shift = np.zeros((count, sensors))
    shift[reached, :k] = paths[reached, anchor, :k]
    hidden[reached] = 0
    return shift, hidden


def collect(net, seed, shape, slot, shift, hidden):
    """Act immediately from reset. Only selected proposals advance the measured history."""
    sensors, motors = SHAPES[shape]
    n = len(shift)
    rng = np.random.default_rng([seed, 30, shape, slot])
    world = Batch(rng, n, family=FAMILIES[slot], sensors=sensors, motors=motors)
    rng = np.random.default_rng([seed, 1731, shape, slot])
    past = np.zeros((n, net.history, sensors + motors))
    memory = np.zeros((n, net.history, sensors + 2))
    observations = [world.observation - shift]
    actions, probes, outcomes = [], [], []
    for step in range(LENGTH):
        samples = rng.uniform(-1, 1, (n, 12, motors))
        candidates = np.concatenate((np.zeros((n, 1, motors)), samples, -samples), axis=1)
        x = observations[-1]
        scores = forecasts(net, past, memory, x, candidates).sum(axis=2)
        action = candidates[np.arange(n), scores.argmax(axis=1)]
        if step % rank_training.STRIDE == rank_training.STRIDE - 1:
            probe = rng.uniform(-1, 1, action.shape)
            probes.append(probe)
            ends = []
            # A selected proposal, zero, and an independent uniform proposal,
            # each held for two real steps on a private simulator copy.
            for command in (action, np.zeros_like(action), probe):
                fork = deepcopy(world)
                for _ in range(2):
                    fork.step(command)
                    ends.append(fork.observation - shift)
            outcomes.append(ends)
        world.step(action)
        y = world.observation - shift
        reward = _score(y, hidden)
        past = advance(past, action, y - x)
        memory[:, :-1] = memory[:, 1:]
        memory[:, -1, :-2] = y
        memory[:, -1, -2] = reward
        memory[:, -1, -1] = 1
        observations.append(y)
        actions.append(action)
    return (
        np.stack(observations, axis=1),
        np.stack(actions, axis=1),
        np.stack(probes, axis=1),
        np.asarray(outcomes).transpose(2, 0, 1, 3),
    )


def pack(x, actions, endpoints, hidden, history):
    """Both labels use the same target as the exact observed prefix."""
    sensors = x.shape[2]
    all_readings = np.concatenate((x[:, 1:], endpoints.reshape(len(x), -1, sensors)), axis=1)
    rewards = _score(all_readings, hidden[:, None])
    return rank_training.pack_branches(x, actions, endpoints, rewards, history, zero=True)


def dataset(net, seed, shape, episodes):
    """Collect all matched interventions once for one layout."""
    if episodes <= 0 or episodes % len(FAMILIES):
        raise ValueError("Use the same positive number of episodes per generated family")
    n = episodes // len(FAMILIES)
    raw = [rank_training.collect(seed, shape, slot, n, zero=True) for slot in range(len(FAMILIES))]
    x, actions, ends = (np.concatenate(columns) for columns in zip(*raw, strict=True))
    shift, hidden = goals(seed, x, actions.shape[-1])
    reference = pack(x - shift[:, None], actions, ends - shift[:, None, None], hidden, net.history)

    revisits = []
    for slot in range(len(FAMILIES)):
        rows = slice(slot * n, (slot + 1) * n)
        revisits.append(collect(net, seed, shape, slot, shift[rows], hidden[rows]))
    x, actions, probes, ends = (np.concatenate(columns) for columns in zip(*revisits, strict=True))
    commands = np.stack((actions[:, rank_training.PREFIXES], np.zeros_like(probes), probes), axis=2)
    result = {"random": reference}
    for name, pair in BRANCHES.items():
        ids = [2 * branch + t for branch in pair for t in (0, 1)]
        past, _, labels = pack(x, actions, ends[:, :, ids], hidden, net.history)
        # The queried pair may differ from the executed action. Only the
        # executed action belongs in later prefixes.
        result[name] = past, commands[:, :, pair].reshape(len(past), 2, -1), labels
    return result


def matched_random(seed, shape, probe, history):
    """Replay the independent histories with the policy dataset's exact branch commands."""
    sensors, motors = SHAPES[shape]
    points = len(rank_training.PREFIXES)
    queries = probe[:, 0].reshape(len(FAMILIES), -1, points, motors)
    n = queries.shape[1]
    paths = []
    for slot, family in enumerate(FAMILIES):
        rng = np.random.default_rng([seed, 30, shape, slot])
        world = Batch(rng, n, family=family, sensors=sensors, motors=motors)
        actions = rng.uniform(-1, 1, (LENGTH, n, motors))
        observations = [world.observation]
        ends = []
        for t, action in enumerate(actions):
            if t % rank_training.STRIDE == rank_training.STRIDE - 1:
                tested = queries[slot, :, len(ends)]
                outcomes = []
                for command in (tested, np.zeros_like(tested)):
                    fork = deepcopy(world)
                    for _ in range(2):
                        fork.step(command)
                        outcomes.append(fork.observation)
                ends.append(outcomes)
            world.step(action)
            observations.append(world.observation)
        paths.append((np.stack(observations, axis=1), actions.swapaxes(0, 1), np.asarray(ends).transpose(2, 0, 1, 3)))
    x, actions, ends = (np.concatenate(columns) for columns in zip(*paths, strict=True))
    shift, hidden = goals(seed, x, motors)
    past, _, labels = pack(x - shift[:, None], actions, ends - shift[:, None, None], hidden, history)
    return past, probe, labels


def hard_pairs(net, layout):
    """Train on the pair with the largest error in predicted mean reward difference."""
    past, chosen, outcomes = layout["chosen"]
    _, probes, probe_targets = layout["probe"]
    options = np.concatenate((chosen, probes[:, :1]), axis=1)
    labels = np.concatenate((outcomes, probe_targets[:, :1]), axis=1)
    motors = chosen.shape[-1]
    split = motors + labels.shape[-1] - 1
    predicted = forecasts(net, past[:, :-1, :split], past[:, :-1, split:], past[:, -1, motors:split], options)
    error = (predicted - labels[..., -1]).mean(axis=2)
    pairs = np.asarray(list(BRANCHES.values()))
    gap = abs(error[:, pairs[:, 0]] - error[:, pairs[:, 1]])
    ids = pairs[gap.argmax(axis=1)]
    rows = np.arange(len(past))[:, None]
    return past, options[rows, ids], labels[rows, ids]


def training_seed(init, generation):
    return int(np.random.default_rng([init, 1729, generation]).integers(2**31))


def experience(model, init, *, episodes=EPISODES, generation=0):
    if episodes % len(SHAPES):
        raise ValueError("Use the same number of episodes per layout")
    seed = training_seed(init, generation)
    actor = selection.configure(model, CALIBRATION)
    return [dataset(actor, seed, i, episodes // len(SHAPES)) for i in range(len(SHAPES))]


def mix(data, init, names):
    """Choose one intact comparison per prefix, stratified across sources."""
    if len(names) == 1:
        return [layout[names[0]] for layout in data]
    mixed = []
    for i, layout in enumerate(data):
        rng = np.random.default_rng([init, 1732, i])
        indices = np.array_split(rng.permutation(len(layout[names[0]][0])), len(names))
        arrays = tuple(np.empty_like(x) for x in layout[names[0]])
        for rows, key in zip(indices, names, strict=True):
            for dest, source in zip(arrays, layout[key], strict=True):
                dest[rows] = source[rows]
        mixed.append(arrays)
    return mixed


def pooled(generations):
    """Interleave generations in the optimizer while preserving each complete prefix."""
    return [
        {
            key: tuple(np.concatenate(columns) for columns in zip(*(d[key] for d in layouts), strict=True))
            for key in REPEATED
        }
        for layouts in zip(*generations, strict=True)
    ]


def tune(model, init, data, *, epochs=2, rate=0.0005):
    result = deepcopy(model)
    loss = rank_training.RankLoss(result, 60.0)
    steps = train(loss, data, init, epochs=epochs, batch=32, rate=rate)
    return result, steps


def reference(init, archives=None):
    if archives is not None:
        return demo.load(Path(archives) / f"2-zero-1.0-{init}.npz", centered=True)
    return reached_branches.fit(init, "future", zero=True)[0]


def fit(init, *, rounds=3, archives=None, episodes=EPISODES):
    """Continue the reference with fresh closed-loop histories at each round."""
    if rounds < 1:
        raise ValueError("At least one collection round is required")
    model = reference(init, archives)
    extra = 0
    for generation in range(rounds):
        data = experience(model, init, episodes=episodes, generation=generation)
        model, steps = tune(model, init, mix(data, init, ("probe",)))
        extra += steps
    return model, extra


def evaluate(model, init, case, steps):
    net = selection.configure(model, CALIBRATION)
    trials = [
        {"body": name, "seed": seed, **planning_schedule.visit(net, screen.body(name, seed), seed, "immediate")}
        for name, seed in product(screen.BODIES, screen.seeds(init))
    ]
    return {
        "init": init,
        "case": case,
        "trials": trials,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
    }


def describe(data, key):
    """Measure histories one decision before a fork, using one row per visited state."""
    samples = []
    for layout in data:
        past, choices, _ = layout[key]
        previous = past[:, -3:-1, : choices.shape[-1]]
        samples.append(
            np.column_stack(
                (
                    np.abs(previous[:, 1]).mean(axis=1),
                    np.abs(previous[:, 1] - previous[:, 0]).mean(axis=1),
                    np.all(previous[:, 1] == 0, axis=1),
                    past[:, -2, -2],
                )
            )
        )
    fields = ("mean_absolute_command", "mean_absolute_change", "zero_fraction", "reward")
    return dict(zip(fields, np.concatenate(samples).mean(axis=0).tolist(), strict=True))


def measure(init, archives=None, weights=None):
    """One development fit, sharing model-generated data only within the same fit."""
    if init not in screen.INITS:
        raise ValueError("Development fits only")
    model = reference(init, archives)
    rows = []

    def record(net, case, steps):
        if weights is not None:
            demo.save(net, Path(weights) / f"{case}-{init}.npz")
        result = evaluate(net, init, case, steps)
        rows.append(result)
        print(f"{init} {case} {np.mean([t['mean'] for t in result['trials']]):+.5f}", flush=True)
        return result

    record(model, "reference", 0)
    states = {}
    history = []
    for g in range(ROUNDS):
        actor = states["probe"][0] if g else model
        data = experience(actor, init, generation=g)
        for j, layout in enumerate(data):
            layout["matched"] = matched_random(training_seed(init, g), j, layout["probe"][1], actor.history)
        history.append(data)
        if not g:
            net = selection.configure(model, CALIBRATION)
            for layout in data:
                layout["hard"] = hard_pairs(net, layout)
            for case, (sources, epochs, rate) in CASES.items():
                candidate, steps = tune(model, init, mix(data, init, sources), epochs=epochs, rate=rate)
                result = record(candidate, case, steps)
                if case in REPEATED:
                    states[case] = candidate, steps
                    result["history"] = describe(data, case)
            states["fixed"] = states["probe"]
            continue

        # A fixed collector distinguishes the effect of refreshing the actor
        # from simply adding more trajectories of the initial policy.
        fixed = experience(model, init, generation=g)
        for key in (*REPEATED, "fixed"):
            source, options = ("probe", fixed) if key == "fixed" else (key, data)
            previous, total = states[key]
            candidate, steps = tune(previous, init, mix(options, init, (source,)))
            states[key] = candidate, total + steps
            result = record(candidate, f"{key}-round{g + 1}", total + steps)
            result["history"] = describe(options, source)

    # Start again at the original model and shuffle all four generations at
    # once. The same 2,048 updates now use one optimizer rather than four.
    combined = pooled(history)
    for name, sources in POOLED.items():
        candidate, steps = tune(model, init, mix(combined, init, sources))
        record(candidate, name, steps)
    return rows


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, help="Reuse the 2-zero-1.0 development fits. Omit to retrain.")
    parser.add_argument("--weights", type=Path, help="Optional directory for numeric checkpoints")
    args = parser.parse_args()
    run(
        args,
        [(init, args.archives, args.weights) for init in screen.INITS],
        measure,
        flatten=True,
        bodies=screen.BODIES,
        lives=screen.LIVES,
        inits=screen.INITS,
        episodes_per_round=EPISODES,
        rounds=ROUNDS,
        calibration=CALIBRATION,
        schedule="immediate",
        cases=CASES,
        repeated=REPEATED,
        pooled=POOLED,
    )
