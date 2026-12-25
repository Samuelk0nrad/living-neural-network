"""Measure autonomous control of independent slider axes on unfamiliar anonymous wiring."""

import argparse
from itertools import islice, product

import numpy as np

from .. import proposal_sampling
from ..attention import transfer_confirm
from ..trust import generate
from . import controller, spec

PORTS = (2, 4, 8, 16)
DELAYS = (0, 2)
GOALS = (False, True)
CASES = ("baseline", "direct-select", "refine-slope", "hybrid-utility", "uniform", "corners", "solo", "passive")
START = 230000
PER_FIT = 2
STEPS = 100
HALF = STEPS // 2
DT = 0.02
TICKS = 4
STREAM = 11181
BOOTSTRAP = 11182
CACHE = spec.CACHE / "axes"
ARCHIVE = spec.DATA / "axes.npz"
COAST = spec.DATA / "axes-coast.npz"
PAGE = spec.ROOT / "axes.md"
MARKER = "## Results of independent control"


class Sliders:
    """Independent damped double integrators with one unknown actuator per sensor."""

    def __init__(self, seed, width, delay, reverse):
        if width not in PORTS or delay not in DELAYS or type(reverse) is not bool:
            raise ValueError("Unexpected width, delay or target condition")
        self.width = width
        self.delay = delay
        self.reverse = reverse
        rng = np.random.default_rng([seed, STREAM])
        size = max(PORTS)
        self.gain = rng.uniform(7, 13, size)[:width]
        self.drag = rng.uniform(2, 5, size)[:width]
        self.target = (rng.uniform(0.4, 0.8, size) * rng.choice([-1.0, 1.0], size))[:width]
        self.signs = rng.choice([-1.0, 1.0], size)[:width]
        self.wiring = rng.random(size)[:width].argsort()
        self.position = np.zeros(width)
        self.velocity = np.zeros(width)
        self.pending = np.zeros(width)
        self.step_number = 0
        self.contacts = 0

    @property
    def observation(self):
        return self.target - self.position

    def step(self, action):
        command = np.asarray(action, dtype=np.float64)
        if command.shape != (self.width,) or not np.isfinite(command).all() or np.any(abs(command) > 1):
            raise ValueError("Expected a bounded command per independent actuator")
        if self.reverse and self.step_number == HALF:
            self.target = -self.target
        requested = self.gain * self.signs * command[self.wiring]
        total = 0.0
        for t in range(TICKS):
            effective = self.pending if t < self.delay else requested
            self.velocity += DT * (effective - self.drag * self.velocity)
            self.position += DT * self.velocity
            hit = np.abs(self.position) > 1.5
            if np.any(hit):
                self.contacts += int(np.count_nonzero(hit))
                self.velocity[hit] = 0
                np.clip(self.position, -1.5, 1.5, out=self.position)
            error = self.observation
            total += 2 / (1 + (error @ error) / (self.width * 0.6**2)) - 1
        self.pending = requested
        self.step_number += 1
        return total / TICKS


def starts(init):
    first = START + spec.FITS.index(init) * PER_FIT
    return range(first, first + PER_FIT)


def draws(seed, width):
    return list(islice(proposal_sampling.menus(seed, width, "radius-square"), STEPS))


def fingerprint(init, case):
    return "passive" if case == "passive" else controller.load(init, case)[1]


def settings(init, seed, width):
    if seed not in starts(init) or width not in PORTS:
        raise ValueError("Unexpected slider fit or start")
    return generate.digest(
        {
            "protocol": np.array([1, STREAM, init, seed, width, STEPS, TICKS]),
            "weights": np.array([fingerprint(init, c) for c in CASES]),
            "cases": np.array(CASES),
        }
    )


def visit(init, case, seed, width, delay, reverse, menus, *, coast=False):
    body = Sliders(seed, width, delay, reverse)
    agent = None if case == "passive" else controller.load(init, case)[0].make_agent(seed)
    before = np.append(body.observation, 0.0)
    if agent is not None:
        agent.connect(len(before), width)
    actions = np.empty((STEPS, width))
    reward = np.empty(STEPS)
    proposals = 0
    if len(menus) != STEPS:
        raise ValueError("Expected one hundred decisions")
    for step, menu in enumerate(menus):
        if coast and step == HALF + 1:
            agent = None
        if agent is None:
            action = np.zeros(width)
        else:
            action = agent.choose(before, menu, horizon=2)
            if agent.last_options.shape != (19 + 2 * (step % 2), width):
                raise ValueError("Changed proposal budget")
            proposals += len(agent.last_options)
        actions[step] = action
        reward[step] = body.step(action)
        after = np.append(body.observation, reward[step])
        if agent is not None:
            agent.observe(action, after - before, before=before)
        before = after
    return {
        "reward": reward,
        "contacts": body.contacts,
        "power": np.mean(actions**2),
        "proposals": proposals,
        "prefix": generate.digest({"actions": actions[: HALF + 1]}),
        "commands": generate.digest({"actions": actions}),
    }


def _part(init, seed, width, resume):
    path = CACHE / f"{init}-{seed}-{width}.npz"
    key = settings(init, seed, width)
    if resume and path.exists():
        _load(path, key)
        return
    menus = draws(seed, width)
    for menu in menus:
        menu.setflags(write=False)
    rows = [
        visit(init, case, seed, width, delay, reverse, menus) for delay, reverse, case in product(DELAYS, GOALS, CASES)
    ]
    data = {}
    for field in rows[0]:
        a = np.stack([r[field] for r in rows])
        data[field] = a.reshape(len(DELAYS), len(GOALS), len(CASES), *a.shape[1:])
    if not np.array_equal(data["prefix"][:, 0], data["prefix"][:, 1]) or not np.array_equal(
        data["reward"][:, 0, :, :HALF], data["reward"][:, 1, :, :HALF]
    ):
        raise ValueError("The controller reacted before the target changed")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data, settings=np.array(key), digest=np.array(generate.digest(data)))
    tmp.replace(path)


def _load(path, key):
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    if str(data.pop("settings")) != key or str(data.pop("digest")) != generate.digest(data):
        raise ValueError("Mismatched or modified slider visit")
    return data


def keys():
    return [(init, seed, width) for init in spec.FITS for seed in starts(init) for width in PORTS]


def run(jobs, resume=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    transfer_confirm.execute(_part, {k: (*k, resume) for k in keys()}, jobs)


def _coast_part(init, seed, width):
    """Repeat the real pre-change history, then stop issuing motor impulses after observing the reversal."""
    menus = draws(seed, width)
    rows = [visit(init, c, seed, width, d, True, menus, coast=True) for d, c in product(DELAYS, CASES)]
    data = {}
    for k in ("reward", "prefix", "proposals"):
        a = np.stack([r[k] for r in rows])
        data[k] = a.reshape(len(DELAYS), len(CASES), *a.shape[1:])
    return data


def coast_run(data, jobs):
    parts = transfer_confirm.execute(_coast_part, {k: k for k in keys()}, jobs)
    result = _stack([parts[k] for k in keys()])
    result["source"] = np.array(generate.digest(data))
    check_coast(data, result)
    tmp = COAST.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **result, digest=np.array(generate.digest(result)))
    tmp.replace(COAST)


def check_coast(data, result):
    r = result["reward"]
    original = data["reward"][:, :, :, :, 1]
    if str(result["source"]) != generate.digest(data) or r.shape != original.shape:
        raise ValueError("Coasting data from a different experiment")
    if not np.array_equal(result["prefix"], data["prefix"][:, :, :, :, 1]) or not np.array_equal(
        r[..., : HALF + 1], original[..., : HALF + 1]
    ):
        raise ValueError("The controller did not start coasting from the same history")
    q = result["proposals"]
    count = sum(19 + 2 * (step % 2) for step in range(HALF + 1))
    if q.shape != r.shape[:-1] or (q[..., :-1] != count).any() or q[..., -1].any():
        raise ValueError("The controller did not stop after the 51st action")
    if not np.isfinite(r).all() or np.any(abs(r) > 1) or not np.array_equal(r[..., -1, :], original[..., -1, :]):
        raise ValueError("Invalid coasting reward")


def read_coast(data):
    with np.load(COAST, allow_pickle=False) as raw:
        result = dict(raw)
    if str(result.pop("digest")) != generate.digest(result):
        raise ValueError("Changed coasting measurements")
    check_coast(data, result)
    return result


def _stack(parts):
    return {
        k: np.stack([r[k] for r in parts]).reshape(len(spec.FITS), PER_FIT, len(PORTS), *v.shape)
        for k, v in parts[0].items()
    }


def build():
    parts = [_load(CACHE / f"{i}-{s}-{m}.npz", settings(i, s, m)) for i, s, m in keys()]
    data = _stack(parts)
    data.update(
        models=np.array([[fingerprint(i, c) for c in CASES] for i in spec.FITS]),
        seeds=np.array([list(starts(i)) for i in spec.FITS]),
        cases=np.array(CASES),
        ports=np.array(PORTS),
        delays=np.array(DELAYS),
        goals=np.array(GOALS),
        settings=np.array([settings(*k) for k in keys()]),
    )
    validate(data)
    return data


def validate(data):
    dims = (len(spec.FITS), PER_FIT, len(PORTS), len(DELAYS), len(GOALS), len(CASES))
    expected = {k: dims for k in ("contacts", "power", "proposals", "prefix", "commands")}
    expected.update(
        reward=(*dims, STEPS),
        models=(len(spec.FITS), len(CASES)),
        seeds=(len(spec.FITS), PER_FIT),
        cases=(len(CASES),),
        ports=(len(PORTS),),
        delays=(len(DELAYS),),
        goals=(len(GOALS),),
        settings=(len(keys()),),
    )
    if set(expected) != set(data) or any(data[k].shape != shape for k, shape in expected.items()):
        raise ValueError("Incomplete independent-axis results")
    if any(
        not np.array_equal(data[k], tag)
        for k, tag in (("cases", CASES), ("ports", PORTS), ("delays", DELAYS), ("goals", GOALS))
    ):
        raise ValueError("Mismatched axis conditions")
    for j, init in enumerate(spec.FITS):
        if not np.array_equal(data["seeds"][j], list(starts(init))) or not np.array_equal(
            data["models"][j], [fingerprint(init, c) for c in CASES]
        ):
            raise ValueError("Different checkpoint or paired start")
    if not np.array_equal(data["settings"], [settings(*k) for k in keys()]):
        raise ValueError("Different simulation or controller setup")
    q = data["proposals"]
    if q.dtype.kind not in "iu" or (q[..., :-1] != STEPS * 20).any() or q[..., -1].any():
        raise ValueError("Changed prediction count")
    r, p, h = data["reward"], data["power"], data["contacts"]
    if not np.isfinite(r).all() or np.any(abs(r) > 1) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid measured reward or effort")
    if h.dtype.kind not in "iu" or np.any((h < 0) | (h > np.array(PORTS)[:, None, None, None] * TICKS * STEPS)):
        raise ValueError("Invalid contact counts")
    if not np.array_equal(r[:, :, :, :, 0, :, :HALF], r[:, :, :, :, 1, :, :HALF]) or not np.array_equal(
        data["prefix"][:, :, :, :, 0], data["prefix"][:, :, :, :, 1]
    ):
        raise ValueError("Goal change altered the common prefix")
    if p[..., -1].any() or h[..., -1].any():
        raise ValueError("Passive reference moved")
    for j, init in enumerate(spec.FITS):
        for s, seed in enumerate(starts(init)):
            for w, m in enumerate(PORTS):
                target = Sliders(seed, m, 0, False).target
                expected = 2 / (1 + (target @ target) / (m * 0.6**2)) - 1
                if not np.allclose(r[j, s, w, :, :, -1], expected, atol=1e-14, rtol=0):
                    raise ValueError("Passive reward disagrees with unmoving sliders")
    for key, steps in (("commands", STEPS), ("prefix", HALF + 1)):
        if any(len(s) != 64 or set(s) - set("0123456789abcdef") for s in data[key].flat):
            raise ValueError("Missing action fingerprints")
        for w, width in enumerate(PORTS):
            passive = generate.digest({"actions": np.zeros((steps, width))})
            if not np.all(data[key][:, :, w, :, :, -1] == passive):
                raise ValueError("Unexpected passive action sequence")


def read(path=ARCHIVE):
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    if str(data.pop("digest")) != generate.digest(data):
        raise ValueError("Changed slider measurements")
    validate(data)
    return data


def replay(data, init, seed, width):
    """Repeat one full matched start using only the archived networks and deterministic generator."""
    settings(init, seed, width)
    menus = draws(seed, width)
    for d, g, c in product(range(len(DELAYS)), range(len(GOALS)), range(len(CASES))):
        key = (spec.FITS.index(init), starts(init).index(seed), PORTS.index(width), d, g, c)
        row = visit(init, CASES[c], seed, width, DELAYS[d], GOALS[g], menus)
        for k, v in row.items():
            if not np.array_equal(data[k][key], v):
                raise ValueError(f"Different {k} at {key}")


def estimates(values):
    """Pair every condition inside the fit before resampling the twelve training blocks."""
    if values.shape != (len(spec.FITS), len(CASES)):
        raise ValueError("Expected one score per fit and controller")
    draws = np.random.default_rng(BOOTSTRAP).integers(len(spec.FITS), size=(20000, len(spec.FITS)))
    stats = {}
    for i, case in enumerate(CASES):
        row = {"mean": float(values[:, i].mean())}
        for ref in (0, -1):
            delta = values[:, i] - values[:, ref]
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            row[CASES[ref]] = {
                "delta": float(delta.mean()),
                "low": float(low),
                "high": float(high),
                "wins": int((delta > 0).sum()),
            }
        stats[case] = row
    return stats


def summary(data):
    """End-of-visit means. Retain all seeds and weight every delay and goal equally."""
    validate(data)
    final = data["reward"][..., HALF:].mean(-1)
    return {
        "all": estimates(final.mean((1, 2, 3, 4))),
        **{str(m): estimates(final[:, :, j].mean((1, 2, 3))) for j, m in enumerate(PORTS)},
    }


def _table(header, rows):
    return "\n".join(
        "| " + " | ".join(str(x) for x in line) + " |"
        for line in (header, ("---", *(["---:"] * (len(header) - 1))), *rows)
    )


def _effect(d):
    return f"{d['delta']:+.5f} [{d['low']:+.5f}, {d['high']:+.5f}]"


def tables(data):
    labels = ("Rank", "Direct", "Slope", "Hybrid", "Uniform", "Corners", "Solo", "Passive")
    r = data["reward"]
    estimates_by_width = summary(data)
    overall = []
    for i, c in enumerate(CASES):
        row = estimates_by_width["all"][c]
        overall.append(
            (
                labels[i],
                f"{row['mean']:+.5f}",
                _effect(row["baseline"]) if i else "—",
                row["baseline"]["wins"] if i else "—",
                _effect(row["passive"]) if i < len(CASES) - 1 else "—",
                row["passive"]["wins"] if i < len(CASES) - 1 else "—",
            )
        )
    by_width = []
    versus_passive = []
    breakdown = []
    for j, m in enumerate(PORTS):
        values = estimates_by_width[str(m)]
        by_width.append((m, *(f"{values[c]['mean']:+.5f}" for c in CASES)))
        for i, c in enumerate(CASES[:-1]):
            delta = values[c]["passive"]
            versus_passive.append((m, labels[i], _effect(delta), delta["wins"]))
        for d, delay in enumerate(DELAYS):
            for g, rev in enumerate(GOALS):
                x = r[:, :, j, d, g, :, HALF:].mean(axis=(0, 1, 3))
                breakdown.append((m, delay * 20, "Reverse" if rev else "Fixed", *(f"{v:+.5f}" for v in x)))
    recovery = []
    for i, label in enumerate(labels):
        x = r[:, :, :, :, 1, i]
        contacts = data["contacts"][..., i] / (np.array(PORTS)[:, None, None] * STEPS * TICKS)
        recovery.append(
            (
                label,
                f"{x[..., :HALF].mean():+.5f}",
                f"{x[..., HALF : HALF + 10].mean():+.5f}",
                f"{x[..., -10:].mean():+.5f}",
                f"{data['power'][..., i].mean():.5f}",
                f"{contacts.mean():.3%}",
            )
        )
    coast = read_coast(data)["reward"]
    active = r[:, :, :, :, 1]
    late = []
    matched = []
    for j, width in enumerate(PORTS):
        x = active[:, :, j]
        late.append((width, *(f"{v:+.5f}" for v in x[..., -10:].mean((0, 1, 2, 4)))))
        gain = (x - coast[:, :, j])[..., HALF + 1 :].mean((1, 2, 4))
        # The already passive reference has exactly zero change.
        compare = estimates(gain)
        for i, case in enumerate(CASES[:-1]):
            row = compare[case]["passive"]
            matched.append((width, labels[i], _effect(row), row["wins"]))
    return "\n\n".join(
        (
            MARKER,
            "### Final four seconds over all conditions",
            "Positive differences favor the named method. Brackets give paired 95% intervals. Wins count complete training fits out of twelve. Higher reward is better. Zero reward corresponds to a root mean squared error of 0.6 on a single tick.",
            _table(("Controller", "Mean", "vs Rank", "Wins", "vs passive", "Wins"), overall),
            "### Does the result hold with more independent axes?",
            "Each row averages both delays and both target conditions. Only the two-axis case falls within the motor counts seen during generation training. All four use a new mechanical implementation.",
            _table(("Axes", *labels), by_width),
            "### Is acting better than remaining still?",
            "Each difference compares an active method with the same unmoving starts. A win means a positive difference for the whole fit block at this width, averaged over both starts, delays and goals.",
            _table(("Axes", "Controller", "vs passive", "Wins"), versus_passive),
            "### Motor delay and changed goals",
            "Mean over the final 50 commands for each combination of 24 starts. Delay is measured in milliseconds. Paired starts share their nominal goal and all 50 pre-intervention commands within each method.",
            _table(("Axes", "Delay", "Goal", *labels), breakdown),
            "### Recovery and actuator use",
            "The first three measurements use only reversed visits. Before covers the first 50 decisions, early covers 51–60 and late covers 91–100. The last two measurements use all visits over all decisions. Effort is the mean squared motor command. Contact is the fraction of all axis-ticks clipped at a rail. Continued pushing at a rail counts repeatedly.",
            _table(("Controller", "Before", "Early", "Late", "Effort", "Contact"), recovery),
            "The same late window, commands 91–100 after a target reversal, split by width. Each entry averages both delays.",
            _table(("Axes", *labels), late),
            "### Post hoc control for the starting position at reversal",
            "Each controller sees the reversed target after its 51st action. Compare its subsequent rewards over decisions 52–100 with a replay that switches its motors to zero for those decisions. The replay still carries momentum and any delayed force. Positive values mean that continued action helped from the actual position reached. Wins count complete fit blocks out of twelve.",
            _table(("Axes", "Controller", "Gain over coasting", "Wins"), matched),
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--coast", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--replay", nargs=3, type=int, metavar=("FIT", "SEED", "WIDTH"))
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.run:
        run(args.jobs, args.resume)
        return
    if args.coast:
        data = build()
        coast_run(data, args.jobs)
        read_coast(data)
        return
    if args.publish:
        data = build()
        read_coast(data)
        tmp = ARCHIVE.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data, digest=np.array(generate.digest(data)))
        read(tmp)
        tmp.replace(ARCHIVE)
    data = read()
    if args.replay:
        replay(data, *args.replay)
        init, seed, width = args.replay
        idx = spec.FITS.index(init), starts(init).index(seed), PORTS.index(width)
        recorded = read_coast(data)
        for k, v in _coast_part(*args.replay).items():
            if not np.array_equal(recorded[k][idx], v):
                raise ValueError(f"Different coasting {k} at {idx}")
    text = PAGE.read_text().split(MARKER)[0].rstrip() + "\n\n" + tables(data) + "\n"
    if args.publish:
        PAGE.write_text(text)
    elif PAGE.read_text() != text:
        raise ValueError("Stale independent slider report")
    print("Verified", data["power"].size, "independent slider visits", generate.digest(data))


if __name__ == "__main__":
    main()
