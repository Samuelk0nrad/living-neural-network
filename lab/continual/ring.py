"""Does changing only the reward cause useful action on an unseen ring objective?"""

from copy import deepcopy
from itertools import product

import numpy as np

from . import balanced, wire_path
from .context import ContextAgent
from .data import SHAPES
from .goals import _score
from .lifetime import STEPS, GeneratedBody, schedule, visit_body
from .run import arguments, run
from .wire_memory import WireAgent, WireMemory
from .worlds import FAMILIES

INITS = range(240, 246)
LIVES = 4
CASES = ("motion", "centered", "teacher", "mixed")
FEEDBACK = ("center", "ring")


def ring_reward(readings):
    distance = np.linalg.norm(readings[..., :2], axis=-1)
    return 2 / (1 + ((distance - 0.6) / 0.3) ** 2) - 1


def scores(readings):
    """Score realized post-command readings on both tasks after the visit."""

    def summary(values):
        return {"mean": float(values.mean()), "late": float(values[len(values) // 2 :].mean())}

    return {"center": summary(_score(readings, 0.0)), "ring": summary(ring_reward(readings))}


class RingTrial(GeneratedBody):
    def __init__(self, family, seed, feedback):
        if family not in FAMILIES or feedback not in FEEDBACK:
            raise ValueError("Expected a development family and center or ring feedback")
        super().__init__(family, seed, sensors=5, motors=3)
        self.feedback = feedback
        self.readings = []
        self.commands = []

    def step(self, action):
        center = super().step(action)
        self.commands.append(action.copy())
        self.readings.append(self.observation.copy())
        return center if self.feedback == "center" else float(ring_reward(self.observation))


def pair(model, method, name, seed):
    """Only the score returned to the learner varies between the two visits."""
    agent_type = WireAgent if isinstance(model, WireMemory) else ContextAgent
    draws = schedule(seed, 0, 3, STEPS, grid=False)
    explore = np.array([random for random, _, _ in draws])
    row = {"body": name, "seed": seed, "plans": int((~explore).sum())}
    commands = []
    for feedback in FEEDBACK:
        body = RingTrial(name, seed, feedback)
        agent = agent_type(deepcopy(model), method, seed)
        actual, _ = visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0)
        row[feedback] = scores(np.asarray(body.readings))
        # Scalar feedback and vectorized offline scoring can differ by one ulp.
        if any(
            not np.isclose(actual[key], value, atol=1e-14, rtol=0) for key, value in row[feedback][feedback].items()
        ):
            raise ValueError("Offline scoring disagrees with feedback")
        commands.append(np.asarray(body.commands))
    changed = np.any(commands[0] != commands[1], axis=1)
    if changed[explore].any():
        raise ValueError("Paired exploration commands differ")
    if not changed.any() and row["center"] != row["ring"]:
        raise ValueError("Identical commands produced different physical scores")
    if agent_type is WireAgent and method == "frozen" and changed.any():
        raise ValueError("Frozen wire control responded to a reward it cannot use")
    row["changed"] = int(changed.sum())
    row["first_change"] = int(changed.argmax()) + 1 if changed.any() else None
    return row


def controls(name, seed):
    """Both controls ignore feedback. Evaluate each trajectory once."""
    neutral = RingTrial(name, seed, "center")
    random = RingTrial(name, seed, "center")
    zero = np.zeros(3)
    for _, action, _ in schedule(seed, 0, 3, STEPS, grid=False):
        neutral.step(zero)
        random.step(action)
    return {
        "body": name,
        "seed": seed,
        "neutral": scores(np.asarray(neutral.readings)),
        "random": scores(np.asarray(random.readings)),
    }


def evaluate(model, init, case, updates, first):
    methods = ("frozen", "slow") if isinstance(model, WireMemory) else ("frozen",)
    instances = list(product(FAMILIES, range(first, first + LIVES)))
    rows = []
    for method in methods:
        rows.append(
            {
                "init": init,
                "case": case,
                "method": method,
                "parameters": sum(w.size for w in model.weights),
                "updates": updates,
                "trials": [pair(model, method, name, seed) for name, seed in instances],
            }
        )
    if case == "motion":
        rows[0]["controls"] = [controls(name, seed) for name, seed in instances]
    return rows


def measure(init, case):
    if case in ("motion", "centered"):
        model, updates = balanced.fit(init, "motion", case == "centered")
    elif case in ("teacher", "mixed"):
        model, updates = wire_path.fit(init, case)
    else:
        raise ValueError(f"Unknown training case {case}")
    first = 31000 + (init - INITS.start) * LIVES
    return evaluate(model, init, case, updates, first)


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        list(product(INITS, CASES)),
        measure,
        flatten=True,
        families=FAMILIES,
        cases=CASES,
        feedback=FEEDBACK,
        episodes=balanced.EPISODES,
        epochs=balanced.PASSES,
        shapes=SHAPES,
        lives=LIVES,
        steps=STEPS,
    )
