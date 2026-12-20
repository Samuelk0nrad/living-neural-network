"""Eyes: a frozen, pretrained picture network in front of a brain.

A layer, the child of `senses`: every port is handled as `senses` handles it, except a
colour picture large enough for a network (three channels, at least 32 pixels each way),
which gets an `Eye`:

- the picture goes through the early part of SqueezeNet 1.1 (trained on ImageNet
  photographs, weights read once from lab/brains/weights/, frozen), up to fire block 3:
  a 31 x 31 grid of 128 features;
- while the eye learns (from its first tick), it keeps, per cell of a 7 x 7 grid, what the
  features there were and how the moment felt, and asks which cell's features predict the
  valence on stretches it did not fit on. When one does well enough, the fit becomes a
  template over the 128 channels ("what was there when it felt good"), frozen for life;
- from then on the eye makes one map, how much each place looks like that, and hands the
  inner brain its "where" and "what" through the parent's picture recipe, as two ports;
- while it learns, smooth random thrust is added to every command (babbling): a brain that
  sees nothing sits in a corner, and from there nothing can be learned about what matters.

Nothing in it knows the world. Notes and measurements: research/branches/1.2.1-eyes.md.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

from ..api import Port
from .senses import Picture, Senses

WEIGHTS = Path(__file__).parent / "weights" / "squeezenet1_1.npz"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # the network's own input convention (ImageNet)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _patches(x: np.ndarray, k: int, stride: int) -> np.ndarray:
    """All k x k windows of x (h, w, c), as a view of shape (h', w', k, k, c)."""
    h, w, c = x.shape
    ho, wo = (h - k) // stride + 1, (w - k) // stride + 1
    s0, s1, s2 = x.strides
    return np.lib.stride_tricks.as_strided(x, (ho, wo, k, k, c), (s0 * stride, s1 * stride, s0, s1, s2))


def _conv(x, w, b, stride=1, pad=0):
    """Cross-correlation as in PyTorch: x (h, w, c), w as (k, k, c, out) flattened to (k*k*c, out)."""
    k = int(round(np.sqrt(w.shape[0] / x.shape[2])))
    if k == 1:
        return x @ w + b
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    p = _patches(x, k, stride)
    ho, wo = p.shape[:2]
    return (np.ascontiguousarray(p).reshape(ho * wo, -1) @ w + b).reshape(ho, wo, -1)


def _maxpool(x, k=3, stride=2):
    """Max pooling with PyTorch's ceil_mode=True (a last, partial window counts)."""
    h, w, c = x.shape
    ho, wo = -(-(h - k) // stride) + 1, -(-(w - k) // stride) + 1
    need_h, need_w = (ho - 1) * stride + k, (wo - 1) * stride + k
    if need_h > h or need_w > w:
        x = np.pad(x, ((0, need_h - h), (0, need_w - w), (0, 0)), constant_values=-np.inf)
    return _patches(x, k, stride).max(axis=(2, 3))


class SqueezeNet:
    """The early part of SqueezeNet 1.1, in NumPy, frozen.

    conv 3x3/2 (64) -> ReLU -> maxpool 3/2 -> fire2 -> fire3 -> maxpool 3/2 -> fire4 -> fire5
    A fire block: squeeze = ReLU(1x1 conv), out = [ReLU(1x1 conv(squeeze)), ReLU(3x3 conv(squeeze))].
    For a 128 x 128 picture: 63x63x64 after the first convolution, 31x31x128 after fire3,
    15x15x256 after fire5. `depth` is the deepest block computed.

    `weights='random'`: the same shapes, with weights drawn from `rng`, each layer scaled
    so that its output has the same root-mean-square as the pretrained layer's on a
    random noise picture (also drawn from `rng`).
    """

    FIRES = (("fire2", "features_3"), ("fire3", "features_4"), ("fire4", "features_6"), ("fire5", "features_7"))
    ORDER = ["conv1", "fire2", "fire3", "fire4", "fire5"]

    def __init__(self, weights="pretrained", rng=None, depth="fire5"):
        if weights not in ("pretrained", "random"):
            raise ValueError(f"unknown weights {weights!r}")
        with np.load(WEIGHTS, allow_pickle=False) as arrays:
            raw = dict(arrays)
        self.order = ["conv1"] + [n for n, _ in self.FIRES]
        self.depth = self.order.index(depth)
        self.layers = {}  # name -> list of (w, b) as (k*k*c, out), (out,)

        def mat(name):
            w = raw[name + "_weight"]  # (out, in, k, k)
            return (w.transpose(2, 3, 1, 0).reshape(-1, w.shape[0]).astype(np.float32), raw[name + "_bias"].astype(np.float32))

        self.layers["conv1"] = [mat("features_0")]
        for name, key in self.FIRES:
            self.layers[name] = [mat(f"{key}_squeeze"), mat(f"{key}_expand1x1"), mat(f"{key}_expand3x3")]
        if weights == "random":
            self._randomise(rng)

    def _randomise(self, rng):
        probe = rng.uniform(0, 1, (128, 128, 3)).astype(np.float32)
        target = self.forward(probe, every=True)  # pretrained activity on the probe, per layer output
        for name in self.order[: self.depth + 1]:
            new = []
            for w, b in self.layers[name]:
                new.append((rng.standard_normal(w.shape).astype(np.float32) * w.std(), rng.standard_normal(b.shape).astype(np.float32) * b.std() + b.mean()))
            self.layers[name] = new
            # scale this layer's convolutions so its output's rms matches the pretrained one
            for i in range(len(new)):
                out = self.forward(probe, every=True, upto=name, part=i)
                ratio = float(np.sqrt(np.mean(target[(name, i)] ** 2)) / max(np.sqrt(np.mean(out ** 2)), 1e-9))
                w, b = self.layers[name][i]
                self.layers[name][i] = (w * ratio, b * ratio)

    def forward(self, img: np.ndarray, every=False, upto=None, part=None):
        """img (h, w, 3) in [0, 1] -> dict of maps at every depth up to `self.depth`."""
        x = ((img - MEAN) / STD).astype(np.float32)
        out, parts = {}, {}
        for i, name in enumerate(self.order):
            if i > self.depth:
                break
            if name == "conv1":
                w, b = self.layers[name][0]
                x = np.maximum(_conv(x, w, b, stride=2), 0.0)
                parts[(name, 0)] = x
                if upto == name:
                    return x
                out[name] = x
                x = _maxpool(x)
                continue
            if name == "fire4":
                x = _maxpool(x)
            (ws, bs), (w1, b1), (w3, b3) = self.layers[name]
            s = np.maximum(_conv(x, ws, bs), 0.0)
            parts[(name, 0)] = s
            if upto == name and part == 0:
                return s
            e1 = np.maximum(_conv(s, w1, b1), 0.0)
            e3 = np.maximum(_conv(s, w3, b3, pad=1), 0.0)
            parts[(name, 1)], parts[(name, 2)] = e1, e3
            if upto == name:
                return e1 if part == 1 else e3
            x = np.concatenate([e1, e3], axis=2)
            out[name] = x
        return parts if every else out


def _shrink(m, grid):
    """Pool the full field of view, including the last row and column of odd-sized maps."""
    for axis, size in enumerate(grid):
        if m.shape[axis] != size:
            edges = np.linspace(0, m.shape[axis], size + 1, dtype=int)
            counts = np.diff(edges).astype(m.dtype)
            m = np.add.reduceat(m, edges[:-1], axis=axis)
            m /= counts[:, None, None] if axis == 0 else counts[None, :, None]
    return m


class Eye:
    """A colour picture -> the network's maps -> one map of "what matters" -> its moments.

    Learning (from the port's first tick): every `keep`-th tick the network's maps are
    averaged into `cells` x `cells` cells and each cell's features (one per channel) are
    kept with the valence, marked by which of two alternating blocks of `block` ticks they
    fall in. From tick `learn` on, every `block` ticks, each cell is fitted
    on one half and tested on the other (both ways): the share of the valence's variance
    it predicts there. Once the best cell predicts at least `sure` of it, that cell is
    chosen and its fit on all ticks becomes the template w: from then on the eye computes
    s = F . w at every place of the map (how much this place looks like what was in that
    cell when it felt good), standardised by the mean and spread of s over the places and
    ticks seen while learning, z = (s - m) / sd, and hands on the moments of
    max(z - kappa, 0) through the picture recipe. Nothing moves after that.
    """

    def __init__(self, shape, rng, weights="pretrained", depth="fire3", learn=3000, cells=7, ridge=0.05, kappa=2.0, sure=0.3, rank=False, block=250, keep=5, every=4):
        self.h, self.w, self.c = shape
        self.parts = depth.split("+")  # depths of the network, or "pixels": the picture itself
        tapped = [p for p in self.parts if p != "pixels"]
        self.net = SqueezeNet(weights, rng, max(tapped, key=SqueezeNet.ORDER.index)) if tapped else None
        if min(cells, block, keep, every, ridge) <= 0 or block < keep:
            raise ValueError("use positive cells, block, keep, every, ridge and block >= keep")
        self.depth, self.learn, self.ridge, self.kappa, self.every = depth, learn, ridge, kappa, every
        self.sure, self.block, self.rank, self.keep = sure, block, rank, keep
        self.grid = None
        blank = self._maps(np.zeros(shape, np.float32))
        self.mh, self.mw, self.mc = blank.shape
        self.cells = cells = min(cells, self.mh, self.mw)
        edges_h = np.linspace(0, self.mh, cells + 1).astype(int)
        edges_w = np.linspace(0, self.mw, cells + 1).astype(int)
        self.cell_of = [(slice(edges_h[i], edges_h[i + 1]), slice(edges_w[j], edges_w[j + 1])) for i in range(cells) for j in range(cells)]
        k, C = cells * cells, self.mc
        self.n = 0
        # A camera that never predicts valence may stay plugged in for years. Ordinary
        # regression needs only running sums. Optional ranks need samples, so use a
        # bounded window (60 blocks, five minutes with the default settings).
        self.samples = deque(maxlen=60 * block // keep) if rank else None
        self.cnt, self.sv, self.svv = np.zeros(2), np.zeros(2), np.zeros(2)
        self.sx, self.sxv = np.zeros((2, k, C)), np.zeros((2, k, C))
        self.sxx = np.zeros((2, k, C, C))  # per half: sum of x x^T per cell
        self.places, self.sf, self.sff = 0, np.zeros(C), np.zeros((C, C))
        self.template = None
        self.picture = Picture((self.mh, self.mw, 1))
        self.layout = self.picture.layout
        self.size = self.picture.size
        self.chosen, self.fits, self.last = -1, np.zeros(k), None

    @property
    def ready(self):
        return self.template is not None

    def _maps(self, raw):
        """The maps of every tapped depth, averaged down to the coarsest one's grid and stacked."""
        img = np.asarray(raw, np.float32).reshape(self.h, self.w, self.c)
        out = self.net.forward(img) if self.net is not None else {}
        out["pixels"] = img
        maps = [out[p] for p in self.parts]
        if self.grid is None:
            grid = [min(m.shape[axis] for m in maps) for axis in (0, 1)]
            for axis in (0, 1):
                while grid[axis] > 40:
                    grid[axis] //= 2
            self.grid = tuple(grid)
        if len(maps) == 1 and maps[0].shape[:2] == self.grid:
            return maps[0]
        return np.concatenate([_shrink(m, self.grid) for m in maps], axis=2)

    def see(self, raw, valence):
        """Learn from one picture (while learning) or describe it (after). None while learning."""
        if not np.any(raw):  # convolution biases and padding can otherwise turn darkness into an object
            self.last = np.zeros(self.size) if self.ready else None
            return self.last
        maps = self._maps(raw)
        if self.template is None:
            self._learn(maps, valence)
            return None
        z = (maps.reshape(-1, self.mc) @ self.template - self.m) / self.sd
        self.last = self.picture(np.maximum(z - self.kappa, 0.0))
        return self.last

    def _learn(self, maps, valence):
        self.n += 1
        if self.n % self.keep == 0:
            x = np.stack([maps[a, b].mean((0, 1)) for a, b in self.cell_of]).astype(float)  # (cells^2, C)
            h = (self.n // self.block) % 2
            if self.rank:
                if len(self.samples) == self.samples.maxlen:
                    old_x, _, old_h = self.samples[0]
                    self.sxx[old_h] -= np.einsum("kc,kd->kcd", old_x, old_x, dtype=float)
                self.samples.append((x.astype(np.float32), valence, h))
            else:
                self.cnt[h] += 1
                self.sx[h] += x
                self.sxv[h] += x * valence
                self.sv[h] += valence
                self.svv[h] += valence**2
            self.sxx[h] += np.einsum("kc,kd->kcd", x, x)
        if self.n % self.every == 0:
            f = maps.reshape(-1, self.mc).astype(float)
            self.places += len(f)
            self.sf += f.sum(0)
            self.sff += f.T @ f
        if self.n >= self.learn and self.n % self.block == 0:
            self._decide()

    def _rank_stats(self):
        """Only for the rank control. Equal valences share the middle rank of their group."""
        xs, vs, hs = zip(*self.samples)
        X, H = np.asarray(xs), np.asarray(hs)
        _, group, counts = np.unique(vs, return_inverse=True, return_counts=True)
        v = (np.cumsum(counts) - 0.5 * counts)[group] / len(vs) - 0.5
        self.cnt = np.array([np.sum(H == h) for h in (0, 1)], float)
        self.sx = np.stack([X[H == h].sum(0, dtype=float) for h in (0, 1)])
        self.sxv = np.stack([np.einsum("nkc,n->kc", X[H == h], v[H == h]) for h in (0, 1)]).astype(float)
        self.sv = np.array([v[H == h].sum() for h in (0, 1)])
        self.svv = np.array([(v[H == h] ** 2).sum() for h in (0, 1)])

    def _fit(self, h, k):
        """Ridge fit of valence on cell k's features from half h (h = 2: both halves): weights, offset."""
        idx = [0, 1] if h == 2 else [h]
        n = self.cnt[idx].sum()
        mx = self.sx[idx, k].sum(0) / n
        mv = self.sv[idx].sum() / n
        cov = self.sxx[idx, k].sum(0) / n - np.outer(mx, mx)
        sd = np.sqrt(np.maximum(np.diag(cov), 0)) + 1e-6
        cxv = (self.sxv[idx, k].sum(0) / n - mx * mv) / sd
        a = np.linalg.solve(cov / np.outer(sd, sd) + self.ridge * np.eye(len(sd)), cxv)
        w = a / sd
        return w, mv - w @ mx

    def _tested(self, h, k, w, c):
        """Share of half h's valence variance that the predictor w . x + c explains there."""
        n, sv, svv = self.cnt[h], self.sv[h], self.svv[h]
        sse = svv - 2 * w @ self.sxv[h, k] - 2 * c * sv + w @ self.sxx[h, k] @ w + 2 * c * (w @ self.sx[h, k]) + n * c * c
        return 1.0 - sse / max(svv - sv * sv / n, 1e-12)

    def _decide(self):
        if self.rank:
            self._rank_stats()
        if min(self.cnt) < self.block // self.keep or not self.places:
            return
        # There is no evidence for a template if valence barely changed. A perfect
        # fit to a constant by an intercept alone would otherwise open an empty eye.
        if np.any(self.svv / self.cnt - (self.sv / self.cnt) ** 2 <= 1e-12):
            return
        fits = np.zeros(len(self.cell_of))
        for k in range(len(self.cell_of)):
            fits[k] = 0.5 * sum(self._tested(1 - h, k, *self._fit(h, k)) for h in (0, 1))
        self.fits = fits
        best = int(np.argmax(fits))
        if not np.isfinite(fits[best]) or fits[best] < self.sure:
            return
        w, _ = self._fit(2, best)
        mf = self.sf / self.places
        cf = self.sff / self.places - np.outer(mf, mf)
        variance = w @ cf @ w
        if not np.isfinite(variance) or variance <= 1e-12:
            return
        self.chosen = best
        self.template = w.astype(np.float32)
        self.m = float(w @ mf)
        self.sd = float(np.sqrt(variance))
        self.samples = self.sxx = self.sx = self.sxv = self.sff = None


class Eyes(Senses):
    """Senses, with a pretrained picture network for colour pictures large enough for it."""

    def __init__(self, seed=0, inner="steady", weights="pretrained", depth="fire3", learn=3000, cells=7, ridge=0.05, kappa=2.0, sure=0.3, rank=False, least=32, babble=0.6, **kw):
        super().__init__(seed, inner, **kw)
        self.babble = babble  # size of the random thrust added to every command while an eye is still learning
        self.drift: dict[str, np.ndarray] = {}
        self.eye_options = dict(weights=weights, depth=depth, learn=learn, cells=cells, ridge=ridge, kappa=kappa, sure=sure, rank=rank)
        self.least = least
        self.eyes: dict[str, Eye] = {}
        self.opened: set[str] = set()

    def _wants_eye(self, port):
        return port.kind == "sensor" and port.modality == "image" and len(port.shape) == 3 and port.shape[2] == 3 and min(port.shape[:2]) >= self.least

    def attach(self, port: Port) -> None:
        if not self._wants_eye(port):
            return super().attach(port)
        if port.name not in self.eyes:
            # Drawing a random control network must not change the exploration path.
            self.eyes[port.name] = Eye(port.shape, self.rng.spawn(1)[0], **self.eye_options)
            eye = self.eyes[port.name]
            self.parts_of[port.name] = self._parts(port.name, eye.size, eye)
        if self.eyes[port.name].ready:
            self._open(port.name)

    def _open(self, name):
        for part, idx in self.parts_of[name]:
            self.inner.attach(Port(part, "sensor", len(idx)))
        self.opened.add(name)

    def detach(self, name: str) -> None:
        if name in self.eyes:
            if name in self.opened:
                for part, _ in self.parts_of[name]:
                    self.inner.detach(part)
                self.opened.discard(name)
            return
        super().detach(name)

    def step(self, senses, valence, dt):
        exploring = False
        if self.eyes:
            seen = {}
            for name, value in senses.items():
                eye = self.eyes.get(name)
                if eye is None:
                    seen[name] = value
                    continue
                previous = eye.n
                features = eye.see(value, valence)
                if features is None:
                    # Ignore unplugged or dark cameras. A useless camera must not
                    # perturb every motor forever, even though it keeps learning.
                    exploring |= previous < eye.n < 60 * eye.block and not eye.ready
                    continue
                if name not in self.opened:
                    self._open(name)
                for part, idx in self.parts_of[name]:
                    seen[part] = features[idx]
            senses = seen
        commands = super().step(senses, valence, dt)
        if self.babble and exploring:
            commands = self._babble(commands, dt)
        else:
            self.drift.clear()
        return commands

    def _babble(self, commands, dt):
        """While an eye learns, the body has to move, or its pictures say nothing about what
        matters: smooth random thrust (an Ornstein-Uhlenbeck process, time constant 0.3 s,
        spread `babble`) is added to every command. The inner brain's own commands still
        count, so what it learns about its motors stays true; it just sees more noise."""
        out = {}
        for name, command in commands.items():
            command = np.asarray(command, dtype=float)
            x = self.drift.get(name)
            if x is None or x.shape != command.shape:
                x = np.zeros(command.shape)
            x = x - x * dt / 0.3 + np.sqrt(2 * dt / 0.3) * self.babble * self.rng.standard_normal(command.shape)
            self.drift[name] = x
            out[name] = np.clip(command + x, -1.0, 1.0)
        return out

    @property
    def prediction(self):
        guess = super().prediction
        if not guess or not self.eyes:
            return guess
        replaced = {part for name in self.eyes for part, _ in self.parts_of[name]}
        return {k: v for k, v in guess.items() if k not in replaced}

    def stats(self):
        out = dict(super().stats())
        for eye in self.eyes.values():
            out["eye_cell"] = float(eye.chosen)
            out["eye_fit"] = float(eye.fits.max())
            out["eye_opened"] = float(eye.n) if eye.ready else 0.0
        return out


BRAIN = Eyes
