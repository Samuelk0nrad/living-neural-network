"""Test whether switching physical history improves anonymous reward control."""

from copy import deepcopy
from itertools import product

import numpy as np

from . import value
from .core import train
from .data import LENGTH, SHAPES, datasets
from .lifetime import GeneratedBody, lifetime
from .run import arguments, run
from .timescales import Timescales
from .wired import Wired

INITS = range(30, 36)
LIVES = 4
EPISODES = 4096
EPOCHS = 8
METHODS = ("frozen", "slow", "fast_only")
ROUTES = {
    "lab": ("arm", "raw_drone", "tracker"),
    "generated": ("slide", "contact", "rotors"),
}


def _derangement(rng, size):
    """Return a seeded permutation with no episode paired with itself."""
    if size < 2:
        raise ValueError("Mixed histories need at least two episodes")
    order = rng.permutation(size)
    donors = np.empty(size, dtype=int)
    donors[order] = np.roll(order, 1)
    return donors


def replace_history(packed, *, seed, history, length=LENGTH):
    """Mix pre-cut command frames into only the H post-cut examples."""
    source = np.asarray(packed)
    if source.ndim != 3 or source.shape[0] % length:
        raise ValueError("Expected packed examples grouped into complete episodes")
    episodes, frame_count, width = source.shape[0] // length, source.shape[1], source.shape[2]
    if frame_count != history + 1:
        raise ValueError("Packed input must contain history frames and one current reading")
    original = source.copy()
    mixed = original.copy().reshape(episodes, length, frame_count, width)
    original_rows = original.reshape(episodes, length, frame_count, width)
    rng = np.random.default_rng([seed, 705])
    donors = _derangement(rng, episodes)
    cuts = rng.integers(8, 25, size=episodes)
    for episode, (donor, cut) in enumerate(zip(donors, cuts, strict=True)):
        for t in range(int(cut), min(length, int(cut) + history)):
            first = max(0, t - history)
            for transition in range(first, int(cut)):
                slot = history - (t - transition)
                mixed[episode, t, slot] = original_rows[donor, t, slot]
    return mixed.reshape(source.shape)


def mixed_prepare(seed):
    """Wrap value.examples with a deterministic, history-only episode mix."""

    def prepare(observations, actions, rewards, history):
        packed, commands, targets = value.examples(observations, actions, rewards, history)
        return replace_history(packed, seed=seed, history=history), commands, targets

    return prepare


def fit(init, mixed):
    model = value.ValuePredictor(init, motion=True)
    prepare = mixed_prepare(init) if mixed else value.examples
    data = datasets(init, EPISODES, shapes=SHAPES, prepare=prepare)
    updates = train(model, data, init, epochs=EPOCHS)
    return model, updates


def _body(route, name, seed, index):
    body_seed = seed + 100_000 * index
    return Wired(name, body_seed) if route == "lab" else GeneratedBody(name, body_seed, sensors=5, motors=3)


def measure(init, mixed):
    model, updates = fit(init, mixed)
    records = []
    for route, names in ROUTES.items():
        offset = 10_000 if route == "lab" else 10_100
        first_seed = offset + (init - INITS.start) * LIVES
        for seed in range(first_seed, first_seed + LIVES):
            bodies = [_body(route, name, seed, i) for i, name in enumerate(names)]
            for method in METHODS:
                if method == "fast_only":
                    agent = value.ValueAgent(deepcopy(model), method, seed, update=Timescales)
                else:
                    agent = value.ValueAgent(deepcopy(model), method, seed)
                visits = lifetime(agent, seed, deepcopy(bodies), horizon=2, grid=False, reward=True)
                records.append({"seed": seed, "route": route, "method": method, "visits": visits})
    return {
        "init": init,
        "mixed": bool(mixed),
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "lives": records,
    }


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, list(product(INITS, (False, True))), measure, episodes=EPISODES, epochs=EPOCHS, shapes=SHAPES)
