"""Senses: a fixed front end that turns pictures and sound into a few meaningful numbers.

A layer (see lab/layers.py) in front of any brain. For every sensor port it decides,
from the port's modality and shape alone, what the inner brain gets to see:

- a vector port passes through untouched (a body with only vector ports sees exactly
  what the inner brain alone would see);
- an image port (shape (h, w) or (h, w, c)) becomes, per colour channel, how much is
  there, how bright the brightest spot is, where the stuff is (centre of mass), how
  spread it is, and where the brightest spot is: 7 numbers per channel for a 2-D
  picture, 5 for a row of pixels; optionally plus a coarse copy pooled to a few cells.
  Each colour channel reaches the inner brain as two ports of its own: "where" (the
  positions; the length of that vector is how far off-centre the thing is) and "what"
  (mass, peak, spread);
- an audio port (shape (microphones, samples per tick)) becomes, per octave band, how
  loud it is over all microphones and how much louder or quieter each microphone hears
  it, on a log scale, from a window of the last few ticks (at least 32 samples).

Everything is a fixed transform: nothing adapts, so the meaning of a number the inner
brain has learned about never changes under it (a running normalisation once took the
planner from 0.34 to 0.03). A port that delivers zeros (a blind camera, a dead
microphone) gives all-zero features, and "where" fades smoothly to the middle as a
picture goes dark, so an empty picture is a stable reading that the brain can tell
from a full one by its mass and peak.

A slot for a ready-made encoder: `encoder` maps a modality to a factory that is given
the port and a random generator and returns `f(raw)` (for a robot this would wrap a
frozen pretrained picture network). If `f` returns a feature map (h', w', c'), the map
is treated as a picture and goes through the picture recipe above. If it returns a
long flat vector, `Squeeze` turns it into a few numbers with a projection that is
fitted once early in the port's life and then frozen for good. For tests without a
real network, `encoder='random'` (flat) and `encoder='conv'` (a map) put a fixed
random network in front of every image port.

Notes and measurements: research/branches/1.2-senses.md.
"""

from __future__ import annotations

import numpy as np

from ..api import Port
from ..layers import Layer

# Pixel mass (per pixel) that pulls "where" towards the middle. Small against any
# visible object, and it makes the centre of a dark picture 0 instead of 0 / 0.
EPS = 1e-3
# Sound is measured against full scale (samples of order 1), as audio conventionally
# is. A band's loudness is log10(1 + power / FLOOR) / log10(1 + 0.5 / FLOOR): silence
# reads 0, a full-scale sine (power 0.5) reads 1, and the floor is 27 dB below that.
FLOOR = 1e-3


# --------------------------------------------------------------------------- pictures


def _coordinates(n: int) -> np.ndarray:
    """Positions of n pixels along one axis, from -1 to +1."""
    return np.zeros(1) if n == 1 else np.linspace(-1.0, 1.0, n)


def _pool_matrix(n: int, cells: int) -> np.ndarray:
    """Averages n pixels into `cells` cells of (nearly) equal width: shape (cells, n)."""
    edges = np.linspace(0, n, cells + 1)
    m = np.zeros((cells, n))
    for k in range(cells):
        for i in range(n):
            m[k, i] = max(0.0, min(edges[k + 1], i + 1) - max(edges[k], i))  # overlap of pixel i with cell k
        m[k] /= m[k].sum()
    return m


class Picture:
    """Moments of each colour channel, and optionally a coarse pooled copy.

    Per channel, with w = max(pixel, 0), n pixels and coordinates in [-1, 1] along every
    axis longer than one pixel:
      mass   = sum(w) / n                                   how much is there
      peak   = max(w)                                       how bright the brightest spot
      centre = sum(coord * w) / (sum(w) + EPS * n)          where it is, per axis
      spread = sqrt(sum(|coord - centre|^2 * w) / (sum(w) + EPS * n))
      top    = sum(coord * s) / sum(s) * peak / (peak + EPS),
               s = exp((w - peak) / (0.1 * peak + EPS))    where the brightest spot is
    (`top` differs from `centre` when there are several things in the channel: the
    centre of two blobs lies between them, the top on the brighter one.) Then, if
    grid > 0, the picture averaged into at most grid x grid cells per channel.
    """

    def __init__(self, shape: tuple[int, ...], grid: int = 0, parts=("mass", "peak", "centre", "spread", "top")):
        if len(shape) == 2:
            shape = (*shape, 1)
        self.h, self.w, self.c = shape
        self.parts = set(parts)
        self.ys, self.xs = _coordinates(self.h), _coordinates(self.w)
        self.axes = [(coord, axis) for coord, axis, n in ((self.ys, 1, self.h), (self.xs, 0, self.w)) if n > 1]
        self.grid = grid
        if grid:
            self.pool_y = _pool_matrix(self.h, min(self.h, grid))
            self.pool_x = _pool_matrix(self.w, min(self.w, grid))
        where = len(self.axes) * (("centre" in self.parts) + ("top" in self.parts)) + bool(self.axes) * (
            "spread" in self.parts
        )
        per_channel = ("mass" in self.parts) + ("peak" in self.parts) + where
        cells = self.pool_y.shape[0] * self.pool_x.shape[0] if grid else 0
        self.size = self.c * (per_channel + cells)
        # Which channel and which kind ("what" or "where") each output belongs to, in order.
        layout = []
        for part in ("mass", "peak"):
            if part in self.parts:
                layout += [(c, "what") for c in range(self.c)]
        if self.axes and self.parts & {"centre", "spread"}:
            if "centre" in self.parts:
                layout += [(c, "where") for _ in self.axes for c in range(self.c)]
            if "spread" in self.parts:
                layout += [(c, "what") for c in range(self.c)]
        if self.axes and "top" in self.parts:
            layout += [(c, "where") for _ in self.axes for c in range(self.c)]
        layout += [(c, "what") for c in range(self.c) for _ in range(cells)]
        self.layout = layout

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        img = np.maximum(raw.reshape(self.h, self.w, self.c), 0.0)
        n = self.h * self.w
        total = img.sum(axis=(0, 1))  # (c,)
        weight = total + EPS * n
        peak = img.max(axis=(0, 1))
        out = []
        if "mass" in self.parts:
            out.append(total / n)
        if "peak" in self.parts:
            out.append(peak)
        if self.axes and self.parts & {"centre", "spread"}:
            centres, var = [], np.zeros(self.c)
            for coord, axis in self.axes:
                profile = img.sum(axis=axis)  # (length, c): mass per row or per column
                m = coord @ profile / weight
                centres.append(m)
                var += ((coord[:, None] - m) ** 2 * profile).sum(axis=0) / weight
            if "centre" in self.parts:
                out += centres
            if "spread" in self.parts:
                out.append(np.sqrt(var))
        if self.axes and "top" in self.parts:
            s = np.exp((img - peak) / (0.1 * peak + EPS))  # (h, w, c), 1 at the brightest pixel
            s_total = s.sum(axis=(0, 1))
            presence = peak / (peak + EPS)
            for coord, axis in self.axes:
                out.append(presence * (coord @ s.sum(axis=axis)) / s_total)
        if self.grid:
            out.append(np.einsum("ah,hwc,bw->cab", self.pool_y, img, self.pool_x).ravel())
        return np.concatenate(out)


# --------------------------------------------------------------------------- sound


class Hearing:
    """Loudness per pitch band per microphone, from a window of the last few ticks.

    Keeps the last `ticks` ticks of samples per microphone (n = ticks * samples per
    tick; `ticks` is the fewest whole ticks that hold at least `window` samples, so that
    a port with few samples per tick still gets a usable pitch resolution), multiplies
    them by a Hann window and takes the power spectrum. The frequency bins 1 .. n/2 are
    grouped into bands one octave wide (bins 1, 2-3, 4-7, 8-15, ...; a last band of a
    single bin joins the one below), as in a cochlea: narrow bands at low pitch, wide
    ones at high pitch. (`bands` > 0 instead asks for that many log-spaced bands.) A
    band's power is scaled so that a sine of amplitude A whose pitch lies in it gives
    about A^2 / 2, and reported as loudness
        log10(1 + power / FLOOR) / log10(1 + 0.5 / FLOOR)
    which is 0 for silence and 1 for a full-scale sine. The log turns what multiplies a
    sound's loudness (distance, which way a microphone faces) into sums.

    `relative`: report, per band, the mean loudness over the microphones and each
    microphone's loudness minus that mean (the last one left out: the deviations add up
    to zero), instead of the plain loudness per microphone. The same numbers rotated:
    how loud a pitch is, and which microphones hear it louder than the others.

    Pitch is counted in bins of the window, not in hertz: the port does not say its
    sample rate, so the bands are fixed fractions of the highest pitch it can carry.
    """

    def __init__(self, shape: tuple[int, ...], window: int = 32, bands: int = 0, relative: bool = True):
        self.mics, self.per_tick = shape[0], int(np.prod(shape[1:]))
        self.ticks = max(1, -(-window // self.per_tick))
        self.n = self.ticks * self.per_tick
        self.ring = np.zeros((self.mics, self.n))
        self.window = np.hanning(self.n + 2)[1:-1]  # no zeros at the ends: every sample counts
        top = self.n // 2  # highest bin
        if bands > 0:  # log-spaced, each at least one bin wide
            edges = [1]
            for e in np.geomspace(1, top + 1, min(bands, top) + 1)[1:]:
                edges.append(min(max(int(round(e)), edges[-1] + 1), top + 1))
            edges = sorted(set(edges))
        else:  # octaves
            edges = [1]
            while edges[-1] * 2 <= top:
                edges.append(edges[-1] * 2)
            if top + 1 - edges[-1] < 2 and len(edges) > 1:  # a last band of one bin joins the one below
                edges.pop()
            edges.append(top + 1)
        self.groups = np.zeros((top + 1, len(edges) - 1))
        for k in range(len(edges) - 1):
            self.groups[edges[k] : edges[k + 1], k] = 1.0
        # Parseval: the power of a group of bins as the mean square of that part of the signal.
        self.scale = 2.0 / (self.n * np.sum(self.window**2))
        self.unit = np.log10(1.0 + 0.5 / FLOOR)
        self.relative = relative and self.mics > 1
        self.size = self.mics * self.groups.shape[1]

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        chunk = raw.reshape(self.mics, self.per_tick)
        self.ring = np.concatenate([self.ring[:, self.per_tick :], chunk], axis=1)
        spectrum = np.abs(np.fft.rfft(self.ring * self.window, axis=1)) ** 2
        power = self.scale * spectrum @ self.groups  # (mics, bands)
        loud = np.log10(1.0 + power / FLOOR) / self.unit
        if self.relative:
            mean = loud.mean(axis=0)
            loud = np.vstack([mean, loud[:-1] - mean])  # the last deviation follows from the others
        return loud.ravel()


# --------------------------------------------------------------------------- ready-made encoders


def random_network(port: Port, rng, width: int = 256):
    """A stand-in for a frozen pretrained picture network: a fixed random one.

    Two layers of fixed random weights with a rectifier, raw values in, `width` numbers
    out. It knows nothing about pictures; it only shows that the slot and the squeezer
    work with a long vector whose meaning nobody told the brain.
    """
    n = port.size
    w1 = rng.standard_normal((width, n)) * np.sqrt(2.0 / n)
    b1 = 0.1 * rng.standard_normal(width)
    w2 = rng.standard_normal((width, width)) * np.sqrt(2.0 / width)

    def encode(raw):
        return np.maximum(w2 @ np.maximum(w1 @ raw + b1, 0.0), 0.0)

    return encode


def random_convolution(port: Port, rng, maps: int = 4):
    """A stand-in for a frozen pretrained network that keeps the layout of the picture.

    One layer of `maps` fixed random 3 x 3 filters over all colour channels, with a
    rectifier, zero padding at the edges: an (h, w, c) picture becomes an (h, w, maps)
    feature map (324 numbers for a 9 x 9 picture). Real picture networks deliver such
    maps too (a grid of patch features); the layer treats them as a picture.
    """
    h, w, c = (*port.shape, 1)[:3] if len(port.shape) == 2 else port.shape
    kernels = rng.standard_normal((3, 3, c, maps)) * np.sqrt(2.0 / (9 * c))
    bias = 0.05 * rng.standard_normal(maps)

    def encode(raw):
        img = np.pad(raw.reshape(h, w, c), ((1, 1), (1, 1), (0, 0)))
        out = np.zeros((h, w, maps))
        for dy in range(3):
            for dx in range(3):
                out += img[dy : dy + h, dx : dx + w] @ kernels[dy, dx]
        return np.maximum(out + bias, 0.0)

    return encode


ENCODERS = {"random": random_network, "conv": random_convolution}


class Squeeze:
    """Turns a long vector e into k numbers with a projection that is fitted once, then frozen.

    The encoder's answer to an all-zero input, e0, is subtracted first, so a port that
    goes blind reads exactly 0 here too. For the first `fit` ticks of the port's life the
    vectors are collected and the output is 0 (the port looks dark to the brain). Then
    the projection is chosen and frozen for life:
      - `how='pca'`: the k directions along which e - e0 varied most (principal
        components of the uncentred data), each scaled so that its output had a
        root-mean-square of 1/2;
      - `how='random'`: k fixed random directions, each scaled the same way;
      - `how='sketch'`: a count-sketch: every element of e is added, with a random
        sign, into 2 of the k outputs (cost linear in the length), scaled the same way.
    Nothing moves after that, so whatever the inner brain learns about these numbers
    stays true.
    """

    def __init__(self, encode, size: int, rng, k: int = 12, fit: int = 250, how: str = "pca"):
        self.encode, self.k, self.fit, self.how = encode, k, fit, how
        self.e0 = encode(np.zeros(size))
        n = len(self.e0)
        if how == "sketch":
            self.random = np.zeros((k, n))
            for i in range(n):
                self.random[rng.choice(k, 2, replace=False), i] = rng.choice([-1.0, 1.0], 2)
        else:
            self.random = rng.standard_normal((k, n))
        self.proj = None
        self.seen: list[np.ndarray] = []

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        e = self.encode(raw) - self.e0
        if self.proj is None:
            self.seen.append(e)
            if len(self.seen) < self.fit:
                return np.zeros(self.k)
            data = np.array(self.seen)
            if self.how == "pca":
                _, _, vt = np.linalg.svd(data, full_matrices=False)
                proj = vt[: self.k]
                proj = np.vstack([proj, np.zeros((self.k - len(proj), data.shape[1]))])
            else:
                proj = self.random
            rms = np.sqrt(np.mean((data @ proj.T) ** 2, axis=0))
            self.proj = proj * (0.5 / np.maximum(rms, 1e-9))[:, None]
            self.seen = []
        return self.proj @ e


# --------------------------------------------------------------------------- the layer


class Senses(Layer):
    def __init__(
        self,
        seed=0,
        inner="planner",
        grid=0,  # cells per axis of the coarse pooled copy of each picture; 0 = none
        parts="mass+peak+centre+spread+top",  # which picture moments to report, joined by "+"
        window=32,  # sound window: at least this many samples, in whole ticks
        bands=0,  # pitch bands per microphone; 0 = one per octave
        relative=True,  # sound as mean over microphones and differences from it, instead of per microphone
        encoder=None,  # None, a name in ENCODERS (for image ports), or {modality: name or factory}
        squeeze=12,  # numbers a ready-made encoder's output is squeezed into
        fit=250,  # ticks of data before the squeezer is fitted and frozen
        how="pca",  # how the squeezer is chosen: "pca", "random" or "sketch"
        split=True,  # give the inner brain each colour channel's "where" and "what" as ports of their own
    ):
        super().__init__(seed, inner)
        self.grid, self.parts = grid, tuple(p for p in parts.split("+") if p) if isinstance(parts, str) else tuple(parts)
        self.window, self.bands, self.relative = window, bands, relative
        if isinstance(encoder, str):
            encoder = {"image": encoder}
        self.encoder = {m: ENCODERS[f] if isinstance(f, str) else f for m, f in (encoder or {}).items()}
        self.squeeze, self.fit, self.how, self.split = squeeze, fit, how, split
        self.fronts: dict[str, object] = {}  # port name -> function raw -> features, kept for life
        self.parts_of: dict[str, list[tuple[str, np.ndarray]]] = {}  # port name -> inner ports and their elements

    def _front(self, port: Port):
        """The front end for a port (a function raw -> features, and the picture it uses, if
        any), or (None, None) if the port passes through unchanged."""
        if port.kind != "sensor" or port.modality == "vector":
            return None, None
        if port.modality in self.encoder:
            encode = self.encoder[port.modality](port, self.rng)
            blank = np.asarray(encode(np.zeros(port.size)))
            if blank.ndim in (2, 3):  # the encoder keeps the layout: treat its map as a picture
                picture = Picture(blank.shape, self.grid, self.parts)
                return (lambda raw: picture(encode(raw) - blank)), picture
            return Squeeze(encode, port.size, self.rng, self.squeeze, self.fit, self.how), None
        if port.modality == "image" and len(port.shape) in (2, 3):
            front = Picture(port.shape, self.grid, self.parts)
            return front, front
        if port.modality == "audio" and len(port.shape) >= 1:
            shape = port.shape if len(port.shape) >= 2 else (1, port.shape[0])  # one microphone
            return Hearing(shape, self.window, self.bands, self.relative), None
        return None, None  # a modality or shape without a recipe: passed on as it is

    def _parts(self, name: str, size: int, picture) -> list[tuple[str, np.ndarray]]:
        """The inner ports a replaced port becomes: one, or with `split` one per colour
        channel and kind ("where": centre and brightest spot; "what": the rest)."""
        if not (self.split and picture is not None):
            return [(name, np.arange(size))]
        groups: dict[tuple, list[int]] = {}
        for i, key in enumerate(picture.layout):
            groups.setdefault(key, []).append(i)
        return [(f"{name}/{c}/{kind}", np.array(idx)) for (c, kind), idx in sorted(groups.items())]

    def attach(self, port: Port) -> None:
        if port.name not in self.fronts:
            front, picture = self._front(port)
            if front is None:
                self.inner.attach(port)
                return
            size = picture.size if picture is not None else front.k if isinstance(front, Squeeze) else front.size
            self.fronts[port.name] = front
            self.parts_of[port.name] = self._parts(port.name, size, picture)
        for name, idx in self.parts_of[port.name]:
            self.inner.attach(Port(name, "sensor", len(idx)))

    def detach(self, name: str) -> None:
        for part, _ in self.parts_of.get(name, [(name, None)]):
            self.inner.detach(part)

    def step(self, senses, valence, dt):
        if self.fronts:
            seen = {}
            for name, value in senses.items():
                if name not in self.fronts:
                    seen[name] = value
                    continue
                features = self.fronts[name](np.asarray(value, dtype=float))
                for part, idx in self.parts_of[name]:
                    seen[part] = features[idx]
            senses = seen
        return self.inner.step(senses, valence, dt)

    @property
    def prediction(self):
        """The inner brain's forecast, for the ports that reach it unchanged."""
        guess = self.inner.prediction
        if not guess or not self.fronts:
            return guess
        replaced = {part for parts in self.parts_of.values() for part, _ in parts}
        return {name: value for name, value in guess.items() if name not in replaced}


BRAIN = Senses
