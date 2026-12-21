"""Average reward forecasts under equivalent conventions for anonymous wires."""

from itertools import product

import numpy as np

from . import context_learning, diverse_training, ring, screen, units
from .context import ContextAgent
from .core import advance
from .lifetime import STEPS, schedule, visit_body
from .run import arguments, run

# Only coordinate conventions change. The same candidate is physically issued in
# the original coordinates and scalar feedback is invariant under every view.
SIGNS = {
    "plain": ((1, 1),),
    "sensor": ((1, 1), (-1, 1)),
    "motor": ((1, 1), (1, -1)),
    "joint": ((1, 1), (-1, -1)),
    "four": ((1, 1), (-1, 1), (1, -1), (-1, -1)),
}


MODES = (*SIGNS, "shared-sensor", "shared-joint", "shared-four")


def transform(past, motors, sensor_sign, motor_sign):
    view = past.copy()
    view[..., :motors] *= motor_sign
    view[..., motors:] *= sensor_sign
    return view


class SignAgent(ContextAgent):
    """Preserve the measured history. Average estimates for each physical command."""

    def __init__(self, model, seed, mode):
        super().__init__(model, "frozen", seed)
        if mode not in MODES:
            raise ValueError(f"Unknown averaging rule {mode!r}")
        self.shared = mode.startswith("shared-")
        self.views = SIGNS[mode.removeprefix("shared-")]

    def _adjust(self, motors, sensor_sign, motor_sign):
        memory = self.memory.copy()
        memory[:, :-2] *= sensor_sign
        past = transform(self.past, motors, sensor_sign, motor_sign)
        return self.model.adjust(memory, past)

    def forecasts(self, observation, candidates, *, horizon):
        if horizon < 1:
            raise ValueError("A forecast needs at least one decision")
        plans = self.views
        motors = candidates.shape[-1]
        # With one shared trajectory the centered readout sees the same
        # readings and sensor history under both motor conventions. Score
        # each distinct sensor view once. Summing duplicates changes rounding
        # in close ties, which can change physical actions during a reset.
        score_views = SIGNS["sensor"] if self.shared and len(plans) == 4 else plans
        adjustments = [self._adjust(motors, s, m) for s, m in score_views]
        paths = [self.past] * len(plans)
        readings = [observation[:-1]] * len(plans)
        result = np.empty((len(candidates), horizon))
        for t in range(horizon):
            # Express every predicted displacement back in the observed frame.
            deltas = [
                s * self.model.dynamics.predict(transform(past, motors, s, m), m * candidates)
                for past, (s, m) in zip(paths, plans, strict=True)
            ]
            if self.shared:
                # Predict one common imagined future. The next step uses that
                # future under each convention, keeping all real inputs intact.
                deltas = [np.mean(deltas, axis=0)] * len(plans)
            readings = [x + dx for x, dx in zip(readings, deltas, strict=True)]
            points = [readings[0]] * len(score_views) if self.shared else readings
            scores = [self.model.score(s * x, a) for x, (s, _), a in zip(points, score_views, adjustments, strict=True)]
            result[:, t] = np.mean(scores, axis=0)
            if t + 1 < horizon:
                paths = [advance(past, candidates, dx) for past, dx in zip(paths, deltas, strict=True)]
        return result


def visit(model, body, seed, mode):
    agent = SignAgent(model, seed, mode)
    draws = schedule(seed, 0, body.motors, STEPS, grid=False)
    return visit_body(agent, body, draws, horizon=2, reward=True, last_reward=0)[0]


def changed(model, family, seed, mode):
    scores = {}
    for task in ring.FEEDBACK:
        body = ring.RingTrial(family, seed, task)
        scores[task] = visit(model, body, seed, mode)["late"]
        if task == "center":
            scores["cross"] = ring.scores(np.array(body.readings))["ring"]["late"]
    scores["reversal"] = visit(model, units.UnitBody(family, seed, "original"), seed, mode)["late"]
    return scores


def measure(init):
    seeds = screen.seeds(init)
    net, steps = diverse_training.fit(init, "future")
    model = context_learning.calibrate(net, "full-slope")
    results = []
    for mode in MODES:
        trials = [
            {"body": body, "seed": seed, **visit(model, screen.body(body, seed), seed, mode)}
            for body, seed in product(screen.BODIES, seeds)
        ]
        rows = []
        if mode in ("plain", "sensor", "joint", "shared-sensor", "shared-joint", "shared-four"):
            rows = [
                {"family": family, "seed": seed, **changed(model, family, seed, mode)}
                for family, seed in product(ring.FAMILIES, seeds)
            ]
        results.append({"init": init, "mode": mode, "updates": steps, "trials": trials, "goals": rows})
    return results


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(args, [(i,) for i in screen.INITS], measure, flatten=True, bodies=screen.BODIES, families=ring.FAMILIES)
