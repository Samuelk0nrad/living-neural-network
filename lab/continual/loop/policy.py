"""NumPy execution of a single jointly trained recurrent checkpoint. No simulator imports."""

import json
from dataclasses import dataclass

import numpy as np

from .config import BETWEEN, COUPLING, TIME_FEATURE


def softmax(x, axis):
    p = np.exp(x - np.max(x, axis, keepdims=True))
    return p / p.sum(axis, keepdims=True)


@dataclass(frozen=True)
class Weights:
    mix: np.ndarray
    mix_bias: np.ndarray
    read: np.ndarray
    read_bias: np.ndarray
    attention: int = 0
    change: float = 0.0
    time_feature: bool = False
    query: str = "single"

    @property
    def width(self):
        return self.read.shape[1]

    @property
    def count(self):
        return sum(a.size for a in self.arrays)

    @property
    def arrays(self):
        return self.mix, self.mix_bias, self.read, self.read_bias

    def __post_init__(self):
        if self.query not in ("single", "prepare", "joint", "local"):
            raise ValueError("Invalid forecast schedule")
        if type(self.attention) not in (int, bool) or self.attention not in (0, 1, 2):
            raise ValueError("Unknown attention mode")
        d = self.width
        rows = 9 if self.attention == 2 else 8
        for array, expected in zip(
            self.arrays, ((2 * d, 3 * d + 8 + int(self.time_feature)), (2 * d,), (rows, d), (8,)), strict=True
        ):
            if d < 1 or array.shape != expected or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Invalid recurrent checkpoint")
            array.setflags(write=False)

    def project_inputs(self, p):
        """Preserve the exact per-life multiplication used for the archived controller."""
        raw = p.reshape(len(p), -1, p.shape[-1]) @ self.mix.T + self.mix_bias
        return raw.reshape(*p.shape[:-1], 2 * self.width)

    def advance(self, h, x, dx, reward, dr, u, noise, elapsed, price, *, pooled=None, motor_pool=None):
        d = self.width
        p = np.empty((*h.shape[:-1], self.mix.shape[1]), dtype=np.float32)
        p[..., :d] = h
        if pooled is not None:
            p[..., d : 2 * d] = pooled
        elif self.attention:
            p[..., d : 2 * d] = (softmax(h @ self.read[-1:].T, 1) * h).sum(1, keepdims=True)
        else:
            p[..., d : 2 * d] = h.mean(1, keepdims=True)
        if self.change:
            dx, dr = 0.1 * np.arcsinh(dx * self.change), 0.1 * np.arcsinh(dr * self.change)
        p[..., 2 * d : 3 * d] = h.mean(2, keepdims=True) if motor_pool is None else motor_pool
        inputs = p[..., 3 * d :]
        inputs[..., 0] = x[:, :, None]
        inputs[..., 1] = dx[:, :, None] * 5
        inputs[..., 2] = u[:, None] if u.ndim == 2 else u
        inputs[..., 3] = noise[:, None] if noise.ndim == 2 else noise
        inputs[..., 4] = reward[:, None, None] if reward.ndim == 1 else reward[..., None]
        inputs[..., 5] = (dr[:, None, None] if dr.ndim == 1 else dr[..., None]) * 5
        inputs[..., 6] = elapsed
        inputs[..., 7] = price
        if self.time_feature:
            inputs[..., 8] = elapsed == 0
        # Preserve the life dimension. A single bigger GEMM can change
        # accumulation order and eventually differentially tip a balance task.
        raw = self.project_inputs(p)
        state = h + (np.tanh(raw[..., :d]) - h) / (1 + np.exp(np.clip(-raw[..., d:], -80, 80)))
        out = state @ self.read[:8].T + self.read_bias
        return state, out

    def motor(self, out):
        if self.attention:
            return np.tanh((out[..., 0] * softmax(out[..., 7], 1)).sum(1))
        return np.tanh(out[..., 0].mean(1))


def load(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        cfg = meta["recipe"]
        net = Weights(
            *(data[k] for k in ("mix.weight", "mix.bias", "read.weight", "read.bias")),
            attention=cfg.get("attention", 0),
            change=cfg.get("change", 0.0),
            time_feature=cfg.get("clock") in TIME_FEATURE,
            query=COUPLING.get(BETWEEN.get(cfg.get("clock"), cfg.get("clock")), ("single", None))[0],
        )
        if meta["recipe"]["width"] != net.width:
            raise ValueError("Recorded width differs from model")
        return net, meta


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -80, 80)))


class Stream:
    """One history per life. Reading, requesting another pass and sending are independent.

    Call receive whenever a reading arrives, including between revisions. Only
    issue changes the record of which command was sent to the physical motors.
    """

    def __init__(self, weights, sensors, motors, seeds):
        if not len(seeds) or min(sensors, motors) < 1:
            raise ValueError("A stream needs at least one body, sensor and motor")
        self.net = weights
        self.rng = [np.random.default_rng([s, 121311]) for s in seeds]
        self.clock = [np.random.default_rng([s, 121312]) for s in seeds]
        self.h = np.zeros((len(seeds), sensors, motors, weights.width), np.float32)
        self.x = None
        self.u = np.zeros((len(seeds), motors), np.float32)
        self.r = np.zeros(len(seeds), np.float32)

    def receive(self, observation, reward, *, elapsed=1.0, price=0.0, noise=None):
        x = np.asarray(observation, dtype=np.float32)
        r = np.asarray(reward, dtype=np.float32)
        if (
            x.shape != self.h.shape[:2]
            or r.shape != self.r.shape
            or not np.isfinite(x).all()
            or not np.isfinite(r).all()
        ):
            raise ValueError("Expected finite readings and feedback from each body")
        elapsed = np.asarray(elapsed, dtype=np.float32)
        if elapsed.ndim:
            if elapsed.shape != r.shape:
                raise ValueError("Expected one time interval per body")
            elapsed = elapsed[:, None, None]
        if not np.isfinite(elapsed).all() or np.any(elapsed <= 0) or not np.isfinite(price) or price < 0:
            raise ValueError("Expected a positive interval and nonnegative compute price")
        noise = self._draw(noise)
        dx = np.zeros_like(x) if self.x is None else x - self.x
        self.h, self.out = self.net.advance(self.h, x, dx, r, r - self.r, self.u, noise, elapsed, price)
        self.x, self.r, self.noise = x.copy(), r.copy(), noise
        self.price = price
        self.calls = np.ones(len(x), dtype=np.int64)
        self.proposal = self.net.motor(self.out)
        return self.proposal.copy()

    def _draw(self, noise):
        if noise is None:
            return np.stack([rng.uniform(-1, 1, self.u.shape[1]) for rng in self.rng]).astype(np.float32)
        noise = np.array(noise, dtype=np.float32, copy=True)
        if noise.shape != self.u.shape or not np.isfinite(noise).all():
            raise ValueError("Expected one finite draw per motor")
        return noise

    def _trial(self, command, rows, *, state=None, motor_pool=None):
        if self.x is None:
            raise RuntimeError("Read sensors before testing a command")
        x, r = self.x[rows], self.r[rows]
        return self.net.advance(
            self.h[rows] if state is None else state,
            x,
            np.zeros_like(x),
            r,
            np.zeros_like(r),
            command,
            self.noise[rows],
            0.0,
            self.price,
            motor_pool=motor_pool,
        )

    def forecast(self, command):
        """Read a consequence on a private state without affecting the next real command."""
        command = np.asarray(command, dtype=np.float32)
        if command.shape != self.u.shape or not np.isfinite(command).all() or (np.abs(command) > 1).any():
            raise ValueError("Expected bounded commands")
        state = motor_pool = None
        if self.net.query != "single":
            first = np.zeros_like(command) if self.net.query == "prepare" else command
            state, _ = self._trial(first, slice(None))
            if self.net.query == "local":
                motor_pool = self.h.mean(2, keepdims=True) + (state - self.h) / self.h.shape[2]
        _, out = self._trial(command, slice(None), state=state, motor_pool=motor_pool)
        summary = out[..., 2:4].mean((1, 2))
        return out[..., 1].mean(2) / 5, self.r + summary[:, 0] / 5, np.logaddexp(0, summary[:, 1]) / 5

    def revise(self, rows=slice(None)):
        """An optional update in the absence of fresh information."""
        if self.x is None:
            raise RuntimeError("Read sensors before making a revision")
        state, out = self._trial(self.proposal[rows], rows)
        self.h[rows], self.out[rows] = state, out
        self.proposal[rows] = self.net.motor(out)
        self.calls[rows] += 1
        return self.proposal.copy()

    def remember(self, rows=slice(None)):
        """One private memory write. Keep the actual command, packet and motor outputs intact."""
        state, _ = self._trial(self.u[rows], rows)
        self.h[rows] = state
        self.calls[rows] += 1

    def update(self, observation, reward, rows, *, elapsed):
        """Assimilate real evidence during an opportunity to revise a sent command."""
        if self.x is None:
            raise RuntimeError("Start a reading before supplying an intermediate packet")
        x = np.asarray(observation, dtype=np.float32)
        r = np.asarray(reward, dtype=np.float32)
        if (
            x.shape != self.x[rows].shape
            or r.shape != self.r[rows].shape
            or not np.isfinite(x).all()
            or not np.isfinite(r).all()
            or not np.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise ValueError("Expected one finite intermediate reading for each active life")
        state, out = self.net.advance(
            self.h[rows], x, x - self.x[rows], r, r - self.r[rows], self.u[rows], self.noise[rows], elapsed, self.price
        )
        self.h[rows], self.out[rows] = state, out
        self.x[rows], self.r[rows] = x, r
        self.proposal[rows] = self.net.motor(out)
        self.calls[rows] += 1
        return self.proposal.copy()

    def issue(self, command=None):
        if self.x is None:
            raise RuntimeError("Read sensors before sending a command")
        sent = self.proposal if command is None else np.asarray(command, dtype=np.float32)
        if sent.shape != self.u.shape or not np.isfinite(sent).all() or (np.abs(sent) > 1).any():
            raise ValueError("Expected bounded commands")
        self.u = sent.copy()
        return sent.copy()

    def request(self):
        return sigmoid(self.out[..., 4].mean((1, 2)))

    def allocate(self, depth):
        """Stop drawing for a life once it stops requesting further computation."""
        active = np.arange(len(self.h))
        for _ in range(1, depth):
            p = self.request()
            active = np.array([i for i in active if self.clock[i].random() < p[i]], dtype=np.intp)
            if not len(active):
                break
            self.revise(active)

    def step(self, observation, reward, *, depth=1, adaptive=False, **kwargs):
        if type(depth) is not int or depth < 1:
            raise ValueError("Depth must be a positive integer")
        self.receive(observation, reward, **kwargs)
        if adaptive:
            self.allocate(depth)
        else:
            for _ in range(1, depth):
                self.revise()
        return self.issue()
