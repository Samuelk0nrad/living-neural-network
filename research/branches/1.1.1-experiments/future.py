"""Planning controls. Do later predicted outcomes deserve more weight?"""

import numpy as np

from lab.brains.echo import WARM, Echo as Base


class Echo(Base):
    def __init__(self, seed=0, extra=0, late=False, **kw):
        kw.setdefault("margin", .2)
        kw.setdefault("quiet", .3)
        super().__init__(seed, extra=0, **kw)
        self.extra, self.late = extra, late

    def _imagine(self, z, d, plans, zmask, fcols, vcols):
        if (not self.extra and not self.late) or not self.engaged or self.motion.warm < WARM:
            return super()._imagine(z, d, plans, zmask, fcols, vcols)
        self.act += 1
        self.rapid += int(self.motion.prefer_short)
        wv = self.val_layout.spread(self.val.W[0], vcols)
        self.log["wv_norm"] = float(np.linalg.norm(wv))
        low, high = self.felt if self.clip else (-np.inf, np.inf)
        if self.extra:
            tail = np.repeat(plans[:, -1:], self.extra, axis=1)
            plans = np.concatenate((plans, tail), axis=1)
        score = np.zeros(len(plans))
        stride = self.motion.stride
        # Keep the sum of weights the same so the temperature still has the
        # same meaning for every variant. Only the time of the reward differs.
        w = self.gamma ** np.arange(0, plans.shape[1], stride)
        total = w[:self.H // stride].sum() * stride
        if self.late:
            w *= np.arange(1, len(w) + 1)
        w *= total / w.sum()
        for t, end in self.motion.imagine(plans):
            score += w[t // stride] * np.clip(self.basis(end) @ wv, low, high)
        return score
