"""The tracker's table as a camera sees it: a colour picture instead of exact numbers.

`Scene` is the tracker (the same puck, the same thrusters, the same wandering target
and the same valence) with one difference: the brain is not told where the target is.
It gets a colour picture taken from above, centred on the puck, and has to find out
for itself which of the things in it is the one that matters.

What is in the picture:

- a floor with a pattern (soft colour clouds, tile joints, stains, grain) that stays
  where it is while the puck moves, so the whole floor slides through the picture.
  Beyond the table's walls the floor is darker;
- the target and a few other things that wander about by themselves. Every thing has
  a shape (disc or square), two colours and a pattern (rings, stripes, checks, a
  cross, two halves, a dot). Which look the target has is drawn anew for every life,
  so no brain can be built for "the red one";
- with `twin`, one of the other things has the target's shape and colours and differs
  from it only by its pattern;
- camera noise on every pixel.

The picture: shape (pixels, pixels, 3), red, green and blue between 0 and 1. It
arrives flat in C order: element `(row * pixels + column) * 3 + colour`. The row runs
along y and the column along x, both from -SPAN to +SPAN around the puck, as in the
tracker's retina. The window is wide enough that the target is in the picture wherever
the puck is. Where things overlap the target lies on top.

    Phase("scene", 20)                      # the life `look`
    Phase("scene", 20, {"twin": True})      # the life `look_twin`

Other options, for experiments: `things` (how many other things, 0 to 4), `floor`
(False: a plain dark floor), `noise` (camera noise), `light` (the lamp gets brighter
and darker by this share, slowly), `pixels`.
"""

from __future__ import annotations

import numpy as np

from ..api import Port
from .base import DT, World
from .tracker import Tracker

TABLE = 1.5  # the puck stays within +-TABLE (as in the tracker)
SPAN = 2.6  # the picture covers +-SPAN around the puck: wide enough to hold the target from anywhere on the table
SIZE = 0.36  # half the width of a thing
EDGE = TABLE + SPAN + 0.1  # the floor pattern covers +-EDGE
TEXELS = 192  # the floor pattern is TEXELS x TEXELS

# Colour pairs, chosen to be told apart easily; every thing gets one.
COLOURS = (
    ((0.85, 0.12, 0.10), (0.95, 0.93, 0.88)),  # red and white
    ((0.10, 0.25, 0.80), (0.95, 0.85, 0.15)),  # blue and yellow
    ((0.10, 0.62, 0.22), (0.06, 0.06, 0.06)),  # green and black
    ((0.55, 0.15, 0.70), (0.95, 0.55, 0.10)),  # purple and orange
    ((0.05, 0.70, 0.75), (0.45, 0.10, 0.10)),  # turquoise and dark red
)
PATTERNS = ("rings", "stripes", "checks", "cross", "halves", "dot")
SHAPES = ("disc", "square")


def pattern(name: str, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Where a pattern shows its first colour; u and v run from -1 to 1 across the thing."""
    if name == "rings":
        return np.floor(np.hypot(u, v) * 2.5) % 2 == 0
    if name == "stripes":
        return np.floor(u * 2.5 + 0.5) % 2 == 0
    if name == "checks":
        return (np.floor(u * 2.0) + np.floor(v * 2.0)) % 2 == 0
    if name == "cross":
        return (np.abs(u) < 0.3) | (np.abs(v) < 0.3)
    if name == "halves":
        return u > 0
    if name == "dot":
        return np.hypot(u, v) > 0.45
    raise ValueError(name)


class Path:
    """How a thing wanders: two slow swings in each direction around a centre that sometimes jumps."""

    def __init__(self, rng):
        self.rng = rng
        self.centre = rng.uniform(-0.7, 0.7, 2)
        self.phases = rng.uniform(0, 2 * np.pi, 4)
        self.rates = rng.uniform(0.2, 0.4, 2), rng.uniform(0.5, 0.8, 2)
        self.jump_at = rng.uniform(5, 12)

    def at(self, time: float) -> np.ndarray:
        if time >= self.jump_at:
            self.centre = self.rng.uniform(-0.7, 0.7, 2)
            self.jump_at = time + self.rng.uniform(5, 12)
        slow, quick = self.rates
        wobble = np.sin(slow * time + self.phases[:2]) + 0.5 * np.sin(quick * time + self.phases[2:])
        return self.centre + 0.45 * wobble


class Scene(World):
    name = "scene"

    def __init__(self, seed=0, twin=False, things=3, floor=True, noise=0.02, light=0.0, pixels=128):
        super().__init__(seed)
        if not 0 <= things <= len(COLOURS) - 1:
            raise ValueError(f"things must be 0 to {len(COLOURS) - 1}")
        if twin and things < 1:
            raise ValueError("a twin is one of the other things: things must be at least 1")
        self.body = Tracker(seed=seed, camera=False)  # the puck, the thrusters, the target and its path
        self.pixels, self.noise, self.light = int(pixels), float(noise), float(light)
        # Streams of their own, so that the body's randomness is what it is in the tracker.
        look_rng = np.random.default_rng([seed, 31])
        path_rng = np.random.default_rng([seed, 32])
        floor_rng = np.random.default_rng([seed, 33])
        self.pixel_rng = np.random.default_rng([seed, 34])
        self.lamp = look_rng.uniform(0, 2 * np.pi)

        # The looks: thing 0 is the target. Every thing has its own colours and its own
        # pattern, except a twin, which shares the target's colours and shape.
        colours = look_rng.permutation(len(COLOURS))[: things + 1]
        patterns = look_rng.permutation(len(PATTERNS))[: things + 1]
        shapes = look_rng.integers(len(SHAPES), size=things + 1)
        turns = look_rng.uniform(0, np.pi, things + 1)
        swaps = look_rng.integers(2, size=things + 1)
        if twin:
            colours[1], shapes[1], swaps[1] = colours[0], shapes[0], swaps[0]
        self.looks = []
        for c, p, s, turn, swap in zip(colours, patterns, shapes, turns, swaps):
            first, second = COLOURS[c][::-1] if swap else COLOURS[c]
            self.looks.append(
                {
                    "shape": SHAPES[s],
                    "pattern": PATTERNS[p],
                    "colours": (np.array(first, dtype=np.float32), np.array(second, dtype=np.float32)),
                    "turn": (float(np.cos(turn)), float(np.sin(turn))),
                }
            )
        # The first other thing moves as the tracker's decoy does; the rest have paths of their own.
        self.paths = [Path(path_rng) for _ in range(max(things - 1, 0))]
        self.others = np.zeros((things, 2))
        self._move_things()

        self.offsets = -SPAN + (np.arange(self.pixels) + 0.5) * (2 * SPAN / self.pixels)  # pixel centres
        self.texture = self._lay_floor(floor_rng) if floor else np.full((TEXELS, TEXELS, 3), 0.08, dtype=np.float32)

    # ----------------------------------------------------------------- the floor

    @staticmethod
    def _lay_floor(rng) -> np.ndarray:
        """A floor nobody would call empty: soft colour clouds, tile joints, stains and grain."""
        coarse = rng.uniform(-1, 1, (16, 16, 3))
        at = np.linspace(0, 15, TEXELS)
        i = np.minimum(at.astype(int), 14)
        t = (at - i)[:, None]
        rows = coarse[i] * (1 - t[:, :, None]) + coarse[i + 1] * t[:, :, None]  # (TEXELS, 12, 3)
        clouds = rows[:, i] * (1 - t[None, :, :]) + rows[:, i + 1] * t[None, :, :]  # (TEXELS, TEXELS, 3)
        floor = np.array([0.42, 0.40, 0.36]) + 0.10 * clouds

        where = -EDGE + (np.arange(TEXELS) + 0.5) * (2 * EDGE / TEXELS)
        x, y = np.meshgrid(where, where)  # rows are y, columns are x
        for _ in range(12):  # stains: soft patches of another, dull colour
            centre, width = rng.uniform(-EDGE + 0.5, EDGE - 0.5, 2), rng.uniform(0.12, 0.35)
            colour = rng.uniform(0.2, 0.6, 3)
            patch = np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / (2 * width**2))
            floor += 0.7 * patch[:, :, None] * (colour - floor)
        joint = (np.mod(x, 0.6) < 0.045) | (np.mod(y, 0.6) < 0.045)  # tiles of 0.6 with dark joints
        floor[joint] *= 0.72
        floor += rng.uniform(-0.04, 0.04, floor.shape)  # grain
        floor[np.maximum(np.abs(x), np.abs(y)) > TABLE + 0.1] *= 0.55  # beyond the walls it is darker
        return np.clip(floor, 0, 1).astype(np.float32)

    def _floor(self, xs, ys) -> np.ndarray:
        """The floor under the pixels at world positions xs (columns) and ys (rows), blended between texels."""
        scale = (TEXELS - 1) / (2 * EDGE)
        fx = np.clip((xs + EDGE) * scale - 0.5, 0, TEXELS - 1.001)
        fy = np.clip((ys + EDGE) * scale - 0.5, 0, TEXELS - 1.001)
        i, j = fx.astype(int), fy.astype(int)
        tx = (fx - i).astype(np.float32)[None, :, None]
        ty = (fy - j).astype(np.float32)[:, None, None]
        strip = self.texture[:, i[0] : i[-1] + 2]  # the columns in view; blend the rows first, then the columns
        rows = strip[j] + ty * (strip[j + 1] - strip[j])
        i = i - i[0]
        return rows[:, i] + tx * (rows[:, i + 1] - rows[:, i])

    # ----------------------------------------------------------------- the picture

    def _draw(self, image, look, centre, xs, ys):
        """Paint one thing into the picture (where it is in view)."""
        reach = SIZE * 1.05
        cols = np.flatnonzero(np.abs(xs - centre[0]) <= reach)
        rows = np.flatnonzero(np.abs(ys - centre[1]) <= reach)
        if not len(cols) or not len(rows):
            return
        x = ((xs[cols] - centre[0]) / SIZE)[None, :]
        y = ((ys[rows] - centre[1]) / SIZE)[:, None]
        pixel = (xs[1] - xs[0]) / SIZE  # the width of a pixel in the thing's own units
        if look["shape"] == "disc":
            inside = 1.0 - np.hypot(x, y)
        else:
            inside = 0.85 - np.maximum(np.abs(x), np.abs(y))
        cover = np.clip(inside / pixel + 0.5, 0.0, 1.0).astype(np.float32)[:, :, None]  # soft over one pixel
        c, s = look["turn"]
        u, v = c * x + s * y, -s * x + c * y  # the pattern is turned by the thing's own angle
        first, second = look["colours"]
        paint = np.where(pattern(look["pattern"], u, v)[:, :, None], first, second)
        block = image[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        block += cover * (paint - block)

    def _picture(self) -> np.ndarray:
        xs, ys = self.body.pos[0] + self.offsets, self.body.pos[1] + self.offsets
        image = self._floor(xs, ys)
        for look, centre in zip(self.looks[:0:-1], self.others[::-1]):  # the other things, last one first
            self._draw(image, look, centre, xs, ys)
        self._draw(image, self.looks[0], self.body.target, xs, ys)  # the target lies on top
        if self.light:
            image *= 1.0 + self.light * np.sin(0.21 * self.body.time + self.lamp)
        if self.noise:
            image += self.noise * self.pixel_rng.standard_normal(image.shape, dtype=np.float32)
        return np.clip(image, 0.0, 1.0).astype(float).ravel()

    # ----------------------------------------------------------------- the world

    def _move_things(self):
        if len(self.others):
            self.others[0] = self.body.decoy
        for k, path in enumerate(self.paths):
            self.others[k + 1] = path.at(self.body.time)

    def ports(self):
        n = self.pixels
        return [*self.body.ports(), Port("picture", "sensor", n * n * 3, "image", (n, n, 3))]

    def sense(self):
        return {**self.body.sense(), "picture": self._picture()}

    def step(self, actions):
        valence = self.body.step(actions)
        self._move_things()
        return valence

    def expert(self):
        return self.body.expert()

    def view(self):
        things = [
            {"at": centre.tolist(), "shape": look["shape"], "colours": [c.tolist() for c in look["colours"]]}
            for look, centre in zip(self.looks[1:], self.others)
        ]
        target = {"shape": self.looks[0]["shape"], "colours": [c.tolist() for c in self.looks[0]["colours"]]}
        return {**self.body.view(), "things": things, "look": target, "span": SPAN, "size": SIZE}
