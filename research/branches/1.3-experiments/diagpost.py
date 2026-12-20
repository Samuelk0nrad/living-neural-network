"""Diagnostic only (uses knowledge of the quad's slots): a Reflex whose posture drops chosen slots."""
import numpy as np
from lab.brains.reflex import Reflex

DROP = {"beacon": [9, 10, 11], "updown": [36, 37]}


class Drop(Reflex):
    def __init__(self, seed=0, inner="planner", drop="beacon", **kw):
        super().__init__(seed, inner, **kw)
        self.dropped = sum((DROP[k] for k in drop.split("/") if k), [])

    def _rescued(self, pose):
        super()._rescued(pose)
        if self.posture is not None:
            self.posture = np.array([i for i in self.posture if i not in self.dropped])
