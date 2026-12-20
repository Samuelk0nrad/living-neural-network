"""Lossless storage for the live viewer's long sequence of bodies.

Steady already sets the covariance between its current features and all
other features to zero on every change of the active set. Keep those zero
rectangles implicit. Unused features start with the original diagonal prior.
No weight, example, cable identity or model choice is changed here.
"""

import numpy as np

from ..brains.belief import Belief, Track
from ..brains.steady import RLS, Steady
from ..plugs import grown
from .session import Session


class Blocks:
    """Store disjoint full submatrices of a symmetric covariance.

    The learner only reads and writes square principal submatrices. Reading
    a different set (for example during planning) never discards links.
    Replacing a block implements both the learner's separation and its write.
    """

    def __init__(self, dense, size, prior):
        self.size = size
        self.prior = prior
        self.parts = [(np.arange(len(dense)), dense)] if len(dense) else []

    @property
    def nbytes(self):
        return sum(keys.nbytes + block.nbytes for keys, block in self.parts)

    def __len__(self):
        return self.size

    @staticmethod
    def _keys(index):
        rows, cols = index
        if not np.array_equal(rows.T, cols):
            raise IndexError("Expected the same rows and columns")
        return cols.ravel()

    def __getitem__(self, index):
        ids = self._keys(index)
        if self.parts and np.array_equal(ids, self.parts[0][0]):
            return self.parts[0][1].copy()
        positions = np.full(self.size, -1, dtype=int)
        positions[ids] = np.arange(len(ids))
        out = np.zeros((len(ids), len(ids)))
        np.fill_diagonal(out, self.prior)
        for keys, block in self.parts:
            target = positions[keys]
            keep = np.flatnonzero(target >= 0)
            if len(keep):
                out[np.ix_(target[keep], target[keep])] = block[np.ix_(keep, keep)]
        return out

    def __setitem__(self, index, value):
        ids = self._keys(index)
        if self.parts and np.array_equal(ids, self.parts[0][0]):
            self.parts[0] = (self.parts[0][0], value)
            return
        used = np.zeros(self.size, dtype=bool)
        used[ids] = True
        parts = [(ids.copy(), value)]
        for keys, block in self.parts:
            keep = np.flatnonzero(~used[keys])
            if len(keep) == len(keys):
                parts.append((keys, block))
            elif len(keep):
                parts.append((keys[keep], block[np.ix_(keep, keep)]))
        self.parts = parts

    def __array__(self, dtype=None, copy=None):
        # If every historical feature comes back at once the planner uses
        # the full matrix directly, just as in a fresh single-body session.
        if copy is False:
            raise ValueError("Materializing all blocks requires a copy")
        keys = np.arange(self.size)
        return self[np.ix_(keys, keys)].astype(dtype or float, copy=False)


class LiveRLS(RLS):
    """Reuse the original update, including its feature order and ridge schedule."""

    dense_limit = 512  # leave small matrices (up to 2 MiB) alone

    def grow(self, outputs, columns):
        if columns <= self.dense_limit:
            return super().grow(outputs, columns)
        if isinstance(self.P, Blocks):
            self.P.size = columns
        else:
            self.P = Blocks(self.P, columns, self.p0)
        self.W = grown(self.W, (outputs, columns))
        self.noise = grown(self.noise, (outputs,), 1.)

    def _separate(self, cols):
        if not isinstance(self.P, Blocks):
            super()._separate(cols)
        # Blocks drops exactly these entries when the updated submatrix is stored.

    def update(self, f, y, cols, outs):
        if isinstance(self.P, Blocks) and len(cols) == len(self.P):
            self.P = np.asarray(self.P)
        return super().update(f, y, cols, outs)


class SensorCovariance:
    """Belief keeps cross terms even through a removal. Omit only untouched columns."""

    def __init__(self, dense, prior, *, fresh):
        self.prior = prior
        self.location = np.arange(dense.shape[1])
        if fresh:
            self.location.fill(-1)
            self.data = np.zeros((len(dense), 0, 0))
        else:
            self.data = dense

    @property
    def nbytes(self):
        return self.data.nbytes + self.location.nbytes

    def _index(self, key):
        channels, rows, cols = key
        if channels != slice(None) or not np.array_equal(rows.T, cols):
            raise IndexError("Expected a square submatrix for every channel")
        ids = cols.ravel()
        new = ids[self.location[ids] < 0]
        if len(new):
            old = self.data.shape[1]
            where = np.arange(old, old + len(new))
            self.location[new] = where
            n = old + len(new)
            self.data = grown(self.data, (len(self.data), n, n))
            self.data[:, where, where] = self.prior
        indices = self.location[ids]
        return channels, indices[:, None], indices[None, :]

    def __getitem__(self, key):
        index = self._index(key)
        return self.data[index]

    def __setitem__(self, key, value):
        index = self._index(key)
        self.data[index] = value


def _with_storage(obj, cls):
    """Carry over the initialized state without drawing new random numbers."""
    replacement = cls.__new__(cls)
    vars(replacement).update(vars(obj))
    return replacement


class LiveTrack(Track):
    def grow(self, columns, p0):
        if p0 != self.P.prior:
            raise ValueError("A sensor's initial uncertainty must stay constant.")
        self.P.location = grown(self.P.location, (columns,), -1)
        self.W = grown(self.W, (2 * self.size, columns))
        self.acc = grown(self.acc, (columns,))


class LiveBelief(Belief):
    def _store(self, name, *, fresh):
        track = _with_storage(self.tracks[name], LiveTrack)
        track.P = SensorCovariance(track.P, self.p0, fresh=fresh)
        self.tracks[name] = track

    def attach(self, port):
        new = port.name not in self.tracks
        super().attach(port)
        if new and port.name in self.tracks:
            # The original attach initializes a new track with the diagonal
            # prior. It has not yet seen a sample or been shared by a link.
            self._store(port.name, fresh=True)


def prepare(brain):
    """Return a live model with equivalent storage. Never modify a bench class."""
    if type(brain) is Belief:
        brain = _with_storage(brain, LiveBelief)
        for name in brain.tracks:
            brain._store(name, fresh=False)
    if hasattr(brain, "inner"):
        brain.inner = prepare(brain.inner)
    if isinstance(brain, Steady):
        for attr in ("fwd", "val"):
            existing = getattr(brain, attr)
            if type(existing) is RLS and existing.tidy:
                setattr(brain, attr, _with_storage(existing, LiveRLS))
    return brain


class LiveSession(Session):
    """Keep long viewer sessions small. The plain Session remains a dense control.

    On restore, keep the exact saved representation. A fresh life from either
    page goes through start() and gets compact storage before its first tick.
    """

    def start(self, spec, seed, world):
        super().start(spec, seed, world)
        self.brain = prepare(self.brain)
