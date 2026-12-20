"""Change only the scalar reward on matched development trajectories."""

import numpy as np

from .generalize import make_body
from .lifetime import STEPS, schedule, visit_body


def _score(readings, target):
    """Same scale as the generated worlds, evaluated after the command."""
    distance2 = np.sum((readings[..., :2] - target) ** 2, axis=-1)
    return 2 / (1 + distance2 / 0.6**2) - 1


def shifted_examples(prepare, seed):
    """Wrap a training callback with a seeded, unobserved goal per episode."""

    def relabel(observations, actions, rewards, history):
        episodes, _, sensors = observations.shape
        motors = actions.shape[-1]
        rng = np.random.default_rng([seed, 611, sensors, motors])
        target = rng.uniform(-0.55, 0.55, (episodes, 1, min(2, sensors)))
        centered = rng.permutation(episodes)[: round(episodes / 3)]
        target[centered] = 0
        labels = _score(observations[:, 1:], target)
        if labels.shape != rewards.shape:
            raise ValueError("Expected one reward after each command")
        return prepare(observations, actions, labels, history)

    return relabel


class _ScoredBody:
    """Record each reward, optionally moving the optimum in reading space."""

    def __init__(self, body, task, seed):
        self.body = body
        self.scores = []
        self.task = task
        self.target = None
        if task in ("shifted", "reversal"):
            rng = np.random.default_rng([seed, 612, len(body.observation), body.motors])
            self.target = rng.choice([-0.45, 0.45], size=2)

    @property
    def observation(self):
        return self.body.observation

    @property
    def crashes(self):
        return self.body.crashes

    def step(self, action):
        reward = self.body.step(action)
        if self.target is not None:
            reverse = self.task == "reversal" and len(self.scores) >= STEPS // 2
            reward = float(_score(self.observation, -self.target if reverse else self.target))
        self.scores.append(reward)
        return reward


def trials(agent_factory, seed):
    """Evaluate eight independent visits with the original exploration draws."""
    rows = []
    for name in ("slide", "contact", "arm", "tracker"):
        tasks = ("centered", "shifted", "reversal") if name in ("slide", "contact") else ("native",)
        for task in tasks:
            body = make_body(name, seed)
            draws = schedule(seed, 0, body.motors, STEPS, grid=False)
            recording = _ScoredBody(body, task, seed)
            result, _ = visit_body(agent_factory(), recording, draws, horizon=2, reward=True, last_reward=0)
            q = STEPS // 4
            rows.append(
                {
                    "name": name,
                    "task": task,
                    "seed": seed,
                    **result,
                    "quarter3": float(np.mean(recording.scores[2 * q : 3 * q])),
                    "quarter4": float(np.mean(recording.scores[3 * q :])),
                }
            )
    return rows
