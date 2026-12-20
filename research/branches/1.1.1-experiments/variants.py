"""Alternative features measured on the early draft of Echo."""

import numpy as np

import draft


class Motion(draft.Motion):
    def __init__(self, nz, nu, *args, pairs=False, cubic=False, split=False, direct=False, **kw):
        self.pairs, self.cubic, self.split, self.direct = pairs, cubic, split, direct
        self.index = np.triu_indices(nz)
        super().__init__(nz, nu, *args, **kw)

    def features(self, z, ez, eu, prev, u):
        parts = [super().features(z, ez, eu, prev, u)]
        shape = (*z.shape[:-1], -1)
        x, a = ez[..., 0, :], eu[..., 0, :]

        def product(b, c):
            return (b[..., :, None] * c[..., None, :]).reshape(shape)

        if self.pairs or self.cubic:
            xx = x[..., self.index[0]] * x[..., self.index[1]]
            if self.pairs:
                parts.append(xx)
            if self.cubic:
                parts.append(product(xx, a))
        if self.split:
            parts.extend([abs(a), abs(u), product(x, abs(a))])
        if self.direct:
            parts.append(product(x, u))
        return np.concatenate(parts, axis=-1)


class Echo(draft.Echo):
    model = Motion

    def __init__(self, seed=0, stride=5, skip=10, pairs=False, cubic=False, split=False, direct=False, **kw):
        super().__init__(seed, stride=stride, skip=skip, **kw)
        self.kw.update(pairs=pairs, cubic=cubic, split=split, direct=direct)
