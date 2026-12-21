"""Broaden the pretraining worlds and observations, leaving the shared controller unchanged."""

import numpy as np

from ..worlds.base import DT
from . import balanced, center_path, screen
from .core import train
from .data import LENGTH, SHAPES, datasets
from .goals import _score, shifted_examples
from .run import arguments, run
from .worlds import FAMILIES, TICKS, Batch

# A single command can affect many readings. The original 1x1 cases have no
# other signal with which to compare a gain, and zero gain gradient.
WIDE = ((5, 1), (2, 2), (4, 3), (8, 2))
FIELDS = ("velocity", "inertia", "unstable", "mixed")
GOALS = (
    "future",
    "future-wide",
    "moving",
    "moving-wide",
    "future-strong",
    "future-medium",
    "future-all",
    "future-all-wide",
    "origin",
    "origin-wide",
    "future-view",
    "future-view-wide",
)
PREFIX = ("held", "bursts", "quiet", "extreme")
VARIANTS = ("wide", "units", "curved", "curved-wide", *FIELDS, *GOALS, *PREFIX)
# This is a retrospective list of which pilot variants were rerun, not a significance threshold.
EXPANDED = (
    "unstable",
    "future",
    "future-wide",
    "moving",
    "future-medium",
    "future-all",
    "bursts",
    "origin",
    "future-view",
    "future-view-wide",
)


def command_data(seed, variant, episodes, shapes=SHAPES):
    """Regenerate the original batches after changing the command stream."""
    stride = len(shapes) * len(FAMILIES)
    if episodes <= 0 or episodes % stride:
        raise ValueError(f"Expected a positive number of episodes divisible by {stride}")
    n = episodes // stride
    result = []
    for i, (sensors, motors) in enumerate(shapes):
        batches = []
        for j, family in enumerate(FAMILIES):
            rng = np.random.default_rng([seed, 30, i, j])
            world = Batch(rng, n, family=family, sensors=sensors, motors=motors)
            commands = rng.uniform(-1, 1, (LENGTH, n, motors))
            if variant == "held":
                commands[1::2] = commands[::2]
            elif variant == "bursts":
                repeat = rng.random((LENGTH, n)) < 0.5
                for t in range(1, LENGTH):
                    commands[t, repeat[t]] = commands[t - 1, repeat[t]]
            elif variant == "quiet":
                commands[rng.random((LENGTH, n)) < 0.33] = 0
            elif variant == "extreme":
                commands = np.tanh(2.5 * commands)
            else:
                raise ValueError(f"Unknown command distribution {variant!r}")
            readings = [world.observation]
            rewards = []
            for command in commands:
                rewards.append(world.step(command))
                readings.append(world.observation)
            batches.append((np.stack(readings, axis=1), commands.swapaxes(0, 1), np.stack(rewards, axis=1)))
        joined = [np.concatenate(parts) for parts in zip(*batches, strict=True)]
        result.append(augment(seed, "future")(*joined, 8))
    return result


def field(rng, actions, sensors, variant):
    """Controlled point masses with a varying force field and rotating drive."""
    if not 1 <= sensors <= 8 or variant not in FIELDS:
        raise ValueError("A field requires one through eight readings and a known force law")
    n, steps, motors = actions.shape
    axis = rng.uniform(-np.pi, np.pi, (n, motors))
    drive = rng.uniform(0.5, 1.5, (n, motors)) / np.sqrt(motors)
    if variant == "mixed":
        kind = rng.integers(3, size=(n, 1))
    else:
        kind = np.full((n, 1), FIELDS.index(variant))
    fast, unstable = kind == 0, kind == 2
    drag = np.where(fast, rng.uniform(7, 24, (n, 1)), rng.uniform(0.15, 2.5, (n, 1)))
    force = np.where(fast, drag * rng.uniform(0.5, 3.5, (n, 1)), rng.uniform(4, 25, (n, 1)))
    spring = rng.uniform(2, 22, (n, 2)) * np.where(unstable, -1, 1) * np.where(fast, 0, 1)
    drift = rng.uniform(-2, 2, (n, 2))
    twist = rng.uniform(-3, 3, (n, 2))
    x = rng.uniform(-0.2, 0.2, (n, 2))
    v = np.zeros_like(x)
    goal = np.where(unstable, 0, rng.uniform(-1, 1, (n, 2)))
    # Give every world a fixed mixture of auxiliary sensors of the same kinds.
    secondary = max(0, sensors - 2)
    order = rng.random((n, 6)).argsort(axis=1)[:, :secondary]
    sign = rng.choice((-1, 1), size=(n, sensors))
    outputs = np.empty((n, steps + 1, sensors))
    for t in range(steps + 1):
        readings = np.column_stack((v / 4, np.sin(x), np.cos(x)))
        extra = np.take_along_axis(readings, order, axis=1)
        outputs[:, t] = sign * np.column_stack(((goal - x)[:, :sensors], extra))
        if t < steps:
            command = drive * actions[:, t]
            for _ in range(TICKS):
                angle = axis + (twist * x).sum(axis=1, keepdims=True)
                direction = np.stack((np.cos(angle), np.sin(angle)), axis=1)
                push = force * np.matvec(direction, command)
                v += DT * (push + drift - drag * v - spring * np.sin(x))
                x += DT * v
                # Reflect at a partially elastic boundary. No reset or fall flag enters the model.
                hit = (np.abs(x) > 1.5) & (v * x > 0)
                v[hit] *= -0.5
                np.clip(x, -1.5, 1.5, out=x)
    return outputs


def _relabel(rng, variant, readings, rewards, *, trajectory_length=None, hidden_fraction=0.0):
    """Draw goals from the original trajectory and apply them to every frame, including branches."""
    n, frames, sensors = readings.shape
    if trajectory_length is None:
        trajectory_length = frames - 1
    if not isinstance(trajectory_length, (int, np.integer)) or not 1 <= trajectory_length < frames:
        raise ValueError("The goal needs at least one reached endpoint inside the recorded trajectory")
    observations = readings.copy()
    scores = rewards.copy()
    k = min(2, sensors)
    count = n if "-all" in variant else n // 2
    ids = rng.permutation(n)[:count]
    if variant.startswith("future"):
        # The goal can be any visited endpoint of this training episode. It is
        # fixed for the entire trajectory, including times after that endpoint.
        anchor = rng.integers(1, int(trajectory_length) + 1, count)
        if "-view" in variant:
            # Measure the same coordinates through a smooth, coupled projection.
            basis = rng.normal(0, 1 / np.sqrt(k), (count, k, 6))
            weights = rng.normal(0, 1 / np.sqrt(6), (count, 6, k))
            phase = rng.uniform(-np.pi, np.pi, (count, 1, 6))
            observations[ids, :, :k] = np.sin(readings[ids, :, :k] @ basis + phase) @ weights
        offset = observations[ids, anchor, :k][:, None]
    else:
        frequency = rng.uniform(0.3, 3.0, size=(count, 1, k))
        time = np.arange(frames)[None, :, None] * DT * TICKS
        phase = rng.uniform(-np.pi, np.pi, size=frequency.shape)
        offset = 0.3 * np.sin(frequency * time + phase)
    observations[ids, :, :k] -= offset
    scores[ids] = _score(observations[ids, 1:], 0)
    if not 0 <= hidden_fraction <= 1:
        raise ValueError("The fraction of hidden goals must be between zero and one")
    if hidden_fraction:
        # Translate the sensor origin *after* scoring. A fraction of the
        # reached targets can only be located by observing actual feedback.
        hidden = ids[: round(len(ids) * hidden_fraction)]
        observations[hidden, :, :k] += rng.uniform(-0.55, 0.55, (len(hidden), 1, k))
    return observations, scores


def augment(seed, variant):
    """Build paired examples from a trajectory with a consistent world, score and history."""
    if variant not in VARIANTS or variant in PREFIX:
        raise ValueError(f"Unknown observation or world intervention {variant!r}")
    if variant.startswith("origin"):
        return center_path.pairs

    def prepare(readings, actions, rewards, history):
        n, _, sensors = readings.shape
        rng = np.random.default_rng([seed, 940, sensors, actions.shape[-1]])
        if variant in GOALS:
            readings, rewards = _relabel(rng, variant, readings, rewards)
        elif sensors > 2 and variant != "wide":
            extra = readings[..., 2:]
            factors = np.exp(rng.uniform(-np.log(3), np.log(3), (n, 1, sensors - 2)))
            if variant == "units":
                extra = extra * factors
            else:
                extra = np.sin(extra * factors + rng.uniform(-np.pi, np.pi, factors.shape))
            readings = np.concatenate((readings[..., :2], extra), axis=-1)
        return center_path.pairs(readings, actions, rewards, history)

    def replace(readings, actions, rewards, history):
        n, _, sensors = readings.shape
        rng = np.random.default_rng([seed, 941, sensors, actions.shape[-1]])
        selected = rng.permutation(n)[: n // 2]
        observations = readings.copy()
        observations[selected] = field(rng, actions[selected], sensors, variant)
        # Recompute the shifted rewards after replacing the physical trajectories.
        return shifted_examples(center_path.pairs, seed)(observations, actions, rewards, history)

    return replace if variant in FIELDS else shifted_examples(prepare, seed)


def fit(init, variant="future", *, episodes=4096, epochs=8):
    """Train using two endpoints with the same optimizer and two-step rollout loss."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown pretraining variant {variant!r}")
    shapes = WIDE if variant.endswith("wide") or variant in FIELDS else SHAPES
    if variant in PREFIX:
        data = command_data(init, variant, episodes, shapes)
    else:
        data = datasets(init, episodes, shapes=shapes, prepare=augment(init, variant))
    penalty = {"future-strong": 1.0, "future-medium": 0.1}.get(variant, 0.01)
    model = balanced.BalancedProbe(init, "motion", True, penalty=penalty)
    steps = train(center_path.PairLoss(model, "path"), data, init, epochs=epochs, batch=64)
    model.penalty = 0.01  # Screening always keeps the original inference setting first.
    return model, steps


def measure(init, variant):
    """Repeat one development fit under two strengths of the temporary reward fit."""
    if init not in screen.INITS:
        raise ValueError("This screen only uses development seeds")
    model, steps = fit(init, variant)
    output = screen.ROOT / "diverse"
    regular = screen.save(model, init, variant, steps, output)
    model.penalty = 1.0
    strong = screen.save(model, init, f"{variant}_p1", steps, output, archive=False)
    return [regular, strong]


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--full", action="store_true", help="Rerun all pilots and their extensions")
    args = parser.parse_args()
    variants = VARIANTS if args.full else ("future", "future-wide", "future-view-wide")
    jobs = [(i, v) for v in variants for i in (screen.INITS if v in EXPANDED else screen.INITS[:1])]
    run(args, jobs, measure, flatten=True, bodies=screen.BODIES, lives=screen.LIVES, penalties=(0.01, 1.0))
