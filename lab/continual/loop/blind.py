"""Score the frozen panel using only a supplied public body interface."""

import numpy as np

from .. import proposal_sampling
from . import external, policy
from .rhythm import Rhythm

FIELDS = ("reward", "late", "events", "power")
ACTIVE = ("active_ticks", "active_reward")
PACKETS = 500
RANDOM_TAPE = 1367
CONTROLS = ("idle", "random", "expert", "safe")
MENUS = ("rank", "fit460")


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


class _Visit:
    """Keep the motor queue outside both the policy and the supplied simulator."""

    def __init__(self, body, seed, delay):
        if not _integer(body.motors) or body.motors < 1 or body.crashes != 0:
            raise ValueError("Expected a fresh body with at least one motor")
        self.body, self.seed, self.delay = body, seed, delay
        self.motors = int(body.motors)
        self.x = self._read()
        self.initial = external.fingerprint(self.x)
        self.pending = np.zeros(self.motors)
        self.sent, self.rewards = [], []
        self.events = 0

    def _read(self):
        x = np.asarray(self.body.observation)
        if x.ndim != 1 or not x.size or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Expected a finite, nonempty sensor vector")
        return x.copy()

    def send(self, command):
        u = np.asarray(command)
        if (
            u.shape != (self.motors,)
            or u.dtype.kind not in "iuf"
            or not np.isfinite(u).all()
            or (u < -1).any()
            or (u > 1).any()
        ):
            raise ValueError("Expected one bounded command per motor")
        self.sent.append(u.copy())
        applied = self.pending if self.delay else u
        self.pending = self.sent[-1]
        reward = self.body.step(applied.copy(), ticks=2)
        if np.ndim(reward) or not -1 <= reward <= 1:
            raise ValueError("Expected a scalar reward in [-1, 1]")
        events = self.body.crashes
        if not _integer(events) or events < self.events:
            raise ValueError("Expected a cumulative event count")
        self.events = int(events)
        x = self._read()
        if x.shape != self.x.shape or self.body.motors != self.motors:
            raise ValueError("The body interface changed within a visit")
        self.x = x
        self.rewards.append(float(reward))
        return float(reward)


def _reference(v, case):
    if case in ("expert", "safe"):
        for _ in range(PACKETS):
            v.send(v.body.expert() if case == "expert" else v.body.expert(goal=False))
        return
    shape = (PACKETS, v.motors)
    if case == "random":
        tape = np.random.default_rng([v.seed, RANDOM_TAPE]).uniform(-1, 1, shape)
    else:
        tape = np.zeros(shape)
    for u in tape:
        v.send(u)


def _menu(v, case, net):
    agent = net.make_agent(v.seed) if case == "rank" else net.load("frozen", v.seed)
    before = np.append(v.x, 0.0)
    agent.connect(len(before), v.motors)
    count = 0
    for menu in proposal_sampling.menus(v.seed, v.motors, "radius-square"):
        count += len(menu)
        u = agent.choose(before, menu, horizon=2)
        # A delayed 80 ms decision applies the previous command for 40 ms
        # and the new command for 40 ms. Only the full 80 ms result is read.
        first = v.send(u)
        second = v.send(u)
        after = np.append(v.x, 0.5 * (first + second))
        agent.observe(u, after - before, before=before)
        before = after
    if count != 5000:
        raise ValueError("Unexpected menu budget")


def _loop(visits, net):
    driver = Rhythm(net, len(visits[0].x), visits[0].motors, [v.seed for v in visits])
    feedback = np.zeros(len(visits))
    full = np.ones(len(visits), bool)

    def send(commands):
        return np.array([v.send(u) for v, u in zip(visits, commands, strict=True)])

    for _ in range(PACKETS // 2):
        early = send(driver.start(np.stack([v.x for v in visits]), feedback, requests=full))
        late = send(driver.middle(np.stack([v.x for v in visits]), early))
        _, feedback = driver.complete(late)


def score(make, index, case, net, seeds, delay, *, include_active=False):
    """Return scores in input order and separate initial-reading and issued-action digests.

    Supply None for physical controls, a Rank controller with make_agent
    for rank, the candidate Checkpoint for fit460, and policy.Weights otherwise.
    Each physical interval lasts 40 ms including the final pending interval.
    Action digests cover all 500 issued vectors, repeating each 80 ms choice.
    """
    if not _integer(index) or index not in (0, 1) or not _integer(delay) or delay not in (0, 40):
        raise ValueError("Expected a registered body index and motor delay")
    if not isinstance(case, str) or not case:
        raise ValueError("Expected a policy name")
    if case in CONTROLS:
        if net is not None:
            raise ValueError("Physical references take no model")
    elif case in MENUS:
        if not callable(getattr(net, "make_agent" if case == "rank" else "load", None)):
            raise ValueError("Expected the matching menu controller factory")
    elif not isinstance(net, policy.Weights):
        raise ValueError("Expected a shared recurrent checkpoint")
    try:
        seeds = tuple(seeds)
    except TypeError as exc:
        raise ValueError("Expected a sequence of starts") from exc
    if not seeds or any(not _integer(s) or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct nonnegative integer starts")
    visits = [_Visit(make(int(index), int(s)), int(s), delay) for s in seeds]
    if len({id(v.body) for v in visits}) != len(visits):
        raise ValueError("A fresh body is required for each start")
    groups = {}
    for v in visits:
        if case in CONTROLS:
            _reference(v, case)
        elif case in MENUS:
            _menu(v, case, net)
        else:
            groups.setdefault((len(v.x), v.motors), []).append(v)
    for group in groups.values():
        _loop(group, net)
    if any(len(v.sent) != PACKETS for v in visits):
        raise ValueError("Incomplete visit")
    # Match the existing stream's 80 ms grouping, summation order and effort.
    receipts = np.array([v.rewards for v in visits]).T
    rewards = np.repeat(0.5 * (receipts[::2] + receipts[1::2]), 4, axis=0)
    commands = [np.stack(v.sent) for v in visits]
    power = np.stack([0.5 * (a[::2] ** 2 + a[1::2] ** 2).mean(1) for a in commands], axis=1)
    values = np.column_stack(
        (rewards.mean(0), rewards[len(rewards) // 2 :].mean(0), [v.events for v in visits], power.mean(0, dtype=float))
    )
    if include_active:
        # Privileged counters are read only after the final command.
        values = np.column_stack(
            (values, [v.body.active_ticks for v in visits], [v.body.active_reward for v in visits])
        )
    initial = np.asarray([v.initial for v in visits])
    actions = np.asarray([external.fingerprint(a) for a in commands])
    return values, initial, actions
