"""Watch a generated reward reversal without changing its observation interface."""

import numpy as np

from ..continual import timed_goals

BODIES = {
    "hidden-slide": "Hidden goal · slider",
    "hidden-lattice": "Hidden goal · springs",
    "hidden-rotors": "Hidden goal · coupled angles",
    "hidden-contact": "Hidden goal · contact",
}


class HiddenGoal(timed_goals._Held):
    """Same endpoint feedback as the study. Only the viewer sees all tick scores."""

    def __init__(self, name, seed, *, previous=False):
        trial = timed_goals._Reversal
        if previous:
            from ..continual.loop.preference import Previous

            trial = Previous
        super().__init__(trial(name.removeprefix("hidden-"), seed))
        self.body.world.ticks = 1
        self.scores = self.body.body.scores

    def step(self, action, *, ticks, on_tick=None):
        for _ in range(ticks):
            feedback = self.body.step(action)
            if on_tick:
                on_tick()
        return feedback

    def view(self, *, scene=False):
        world = self.body.world
        # The scored coordinates are signed, permuted (origin - position).
        # Invert that transform only for the viewer. The agent still receives
        # the five scrambled readings from _Reversal and one scalar reward.
        offset = np.empty(2)
        offset[world._channels[0]] = self.body.body.target * world._sign[0, :2]
        result = {
            "puck": world._x[0, 0].tolist(),
            "target": (world._goal[0] - offset).tolist(),
            "passive": world._x[1:, 0].tolist(),
        }
        if scene:
            result["springs"] = [[i, j] for i, j, _, stiffness in getattr(world, "_edges", ()) if stiffness[0, 0] > 0]
        return result
