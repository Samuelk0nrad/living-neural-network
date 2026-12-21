"""Test generic silent motor sign changes before a hidden wiring reversal."""

from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from . import balanced
from .context import ContextAgent, examples
from .core import train
from .data import SHAPES, datasets
from .generalize import make_body
from .goals import shifted_examples
from .lifetime import STEPS, schedule, visit_body
from .rover import Rover
from .run import arguments, run

INITS = range(300, 306)
LIVES = 4
BODIES = ("arm", "tracker", "rover")
CONDITIONS = ("baseline", "silent_reversal")
SCHEDULES = ("unchanged", "midpoint", "reversed_start")
START = {"unchanged": STEPS, "midpoint": 100, "reversed_start": 0}
ARCHIVES = {"baseline": "centered-motion-300.npz", "silent_reversal": "motor-switch-300.npz"}


def relabel_examples(prepare, init):
    """The same physical trajectory could have resulted from inverted wiring and commands."""

    def wrapped(observations, actions, rewards, history):
        acts = actions.copy()
        rng = np.random.default_rng([init, 912, observations.shape[-1], actions.shape[-1]])
        selected = rng.permutation(len(acts))[: len(acts) // 2]
        for episode in selected:
            cut = int(rng.integers(8, 25))
            acts[episode, cut:] *= -1
        return prepare(observations, acts, rewards, history)

    return wrapped


def fit(init, condition, *, episodes=4096, epochs=8):
    if condition == "baseline":
        return balanced.fit(init, "motion", True, episodes=episodes, epochs=epochs)
    if condition != "silent_reversal":
        raise ValueError(condition)
    model = balanced.BalancedProbe(init, "motion", True)
    prepare = relabel_examples(shifted_examples(examples, init), init)
    data = datasets(init, episodes, shapes=SHAPES, prepare=prepare)
    updates = train(model, data, init, epochs=epochs)
    return model, updates


class Cable:
    """An environmental intervention invisible to the learner."""

    def __init__(self, body, wiring):
        self.body = body
        self.start = START[wiring]
        self.scores = []
        self.losses = []

    @property
    def observation(self):
        return self.body.observation

    @property
    def crashes(self):
        return self.body.crashes

    def step(self, action):
        prior = self.crashes
        reward = self.body.step(-action if len(self.scores) >= self.start else action)
        self.scores.append(float(reward))
        self.losses.append(self.crashes - prior)
        return reward


def controlled_trial(model, body_name, seed, wiring):
    body = Rover(seed) if body_name == "rover" else make_body(body_name, seed)
    agent = ContextAgent(model, "frozen", seed)
    commands = schedule(seed, 0, body.motors, STEPS, grid=False)
    proxy = Cable(body, wiring)
    visit_body(agent, proxy, commands, horizon=2, reward=True, last_reward=0)
    return np.array(proxy.scores), np.array(proxy.losses)


def recovery(scores, reference):
    """One-based end of the first qualifying 10-command window, verified by the next ten."""
    for start in range(100, STEPS - 20 + 1):
        windows = (slice(start, start + 10), slice(start + 10, start + 20))
        if all(np.mean(scores[w]) >= np.mean(reference[w]) - 0.10 for w in windows):
            return start + 10
    return None


def measure(init, condition, *, archive=None):
    model, updates = fit(init, condition)
    if archive and init == INITS.start:
        from .demo import save

        save(model, archive / ARCHIVES[condition])
    rows = []
    first = 40000 + (init - INITS.start) * LIVES
    for body, seed in product(BODIES, range(first, first + LIVES)):
        outputs = {w: controlled_trial(model, body, seed, w) for w in SCHEDULES}
        ref = outputs["unchanged"][0]
        np.testing.assert_array_equal(outputs["midpoint"][0][:100], ref[:100])
        for wiring, (scores, losses) in outputs.items():
            rows.append(
                {
                    "body": body,
                    "seed": seed,
                    "wiring": wiring,
                    "post20": float(np.mean(scores[100:120])),
                    "post80": float(np.mean(scores[120:])),
                    "full": float(np.mean(scores)),
                    "crashes": {
                        "post20": int(losses[100:120].sum()),
                        "post80": int(losses[120:].sum()),
                        "full": int(losses.sum()),
                    },
                    "cost_vs_unchanged": float(np.mean(scores) - np.mean(ref)),
                    "recovery_command": recovery(scores, ref) if wiring == "midpoint" else None,
                }
            )
    return {
        "init": init,
        "condition": condition,
        "parameters": sum(w.size for w in model.weights),
        "updates": updates,
        "trials": rows,
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archive", type=Path, help="Directory for the first pair of checkpoints")
    args = parser.parse_args()
    run(
        args,
        list(product(INITS, CONDITIONS)),
        partial(measure, archive=args.archive),
        bodies=BODIES,
        conditions=CONDITIONS,
        schedules=SCHEDULES,
        episodes=4096,
        epochs=8,
        primary="Mean reward over commands 101–120, averaged over body and seed within initialization",
        recovery="End of first ten-command window within 0.10 of unchanged or higher, sustained for the next ten",
    )
