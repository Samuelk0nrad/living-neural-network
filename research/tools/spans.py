"""Can a body be learned from noisy readings, and over which span of time?

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/spans.py drone 3
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/spans.py arm 3 "noise only,all three"
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/spans.py drone 3 "noise only" reader

A test of an idea, with no brain in it. A body behind the `rough` wrapper is driven
for ten minutes by its expert with random offsets on the commands (and now and then
by a random command alone), so that the motors are tried out while the body stays
where it usually is. From the first eight minutes five models are fitted by least
squares, all from the readings as a brain gets them (noisy, late). In the last two
minutes they are asked two questions for spans of 1 to 50 ticks:

A. *What will the reading be?* The error against the reading without its noise.
B. *What difference does my command make?* At a moment of the test stretch the world
   is copied twice and driven with two different constant commands. The difference
   between the two futures is what a planner has to know in order to choose; the
   models' answer is compared with it (relative error: 0 is exact, 1 is as wrong as
   "no difference").

The models:

    now          no model: the reading stays what it is now
    tick         one tick ahead from the present reading, chained (as `planner`, `steady`)
    tick+echo    one tick ahead, chained, also reading fading echoes of the readings and
                 of the commands (leaf L40 alone)
    span         the whole span in one step from the present reading
    span+echo    the whole span in one step, also reading the echoes
    clean        span+echo fitted and asked with readings without noise: what these
                 features can do at best

Every model is linear in its features: the readings, the commands, and the products
of a reading with a command.

C. Question B again for the two chained models, when only the last 20, 60, 200 or 480
   seconds before the test stretch were lessons. A brain that forgets its body within
   20 seconds has 1000 lessons, however long it has lived.

The driver. The expert sees the true state, so its commands know nothing of the noise
in the readings. A brain's commands follow its readings, noise included, and a model
fitted on such a life can mistake its own reaction to the noise for an effect of the
command. With `reader` as the fourth argument the body is driven, after the first
minute, by a straight-line copy of the expert that reads what a brain reads (the
noisy, late readings), with the same random offsets.
"""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lab.worlds import DT, WORLDS

SPANS = (1, 2, 5, 12, 25, 50)
ECHOES = (0.1, 0.4, 1.6)  # seconds
MINUTES = 10
TRAIN = 0.8
EVERY = 23  # ticks between two moments at which the world is copied
RIDGE = 1e-4
MEMORIES = (20, 60, 200, 480)  # seconds of lessons, question C
WARM_UP = 60  # seconds before the reader takes over from the expert
VARIANTS = {
    "exact": {"noise": 0.0, "delay": 0, "lag": 0.0},
    "noise only": {"noise": 0.05, "delay": 0, "lag": 0.0},
    "late only": {"noise": 0.0, "delay": 2, "lag": 0.0},
    "slow motors only": {"noise": 0.0, "delay": 0, "lag": 0.1},
    "all three": {"noise": 0.05, "delay": 2, "lag": 0.1},
}
MODELS = ("now", "tick", "tick+echo", "span", "span+echo", "clean")
SEEDS = (0, 1, 2)


def flat(values, names):
    return np.concatenate([np.ravel(values[name]) for name in names])


def record(body, variant, seed, driver):
    """Drive the body and log readings, readings without noise and commands; copy the world for question B."""
    world = WORLDS["rough"](seed=seed, body=body, **VARIANTS[variant])
    sensors = [p.name for p in world.ports() if p.kind == "sensor"]
    motors = [(p.name, p.size) for p in world.ports() if p.kind == "actuator"]
    names, m = [name for name, _ in motors], sum(size for _, size in motors)
    rng = np.random.default_rng([seed, 77])
    ticks = round(MINUTES * 60 / DT)

    def commands(vector):
        out, at = {}, 0
        for name, size in motors:
            out[name] = vector[at : at + size]
            at += size
        return out

    y, c, u, down = [], [], np.zeros((ticks, m)), np.zeros(ticks, bool)
    probes = []  # (tick, a, b, {span: difference of the two futures})
    offset, until, wild = np.zeros(m), 0, False
    target = None
    reader, shown = None, []  # the expert's commands beside the readings without noise, for the reader's fit
    for t in range(ticks):
        y.append(flat(world.sense(), sensors))
        c.append(flat(world.nerves[0], sensors))
        # Lying on the floor, or a target that has just jumped: nothing a motor did.
        now = np.array(getattr(world.body, "target", 0.0), dtype=float)
        down[t] = bool(world.tag()) or (target is not None and not np.array_equal(now, target))
        target = now
        if t >= until:
            until = t + rng.integers(5, 41)
            wild = rng.random() < 0.2
            offset = rng.uniform(-1, 1, m) if wild else 0.5 * rng.standard_normal(m)
        wanted = flat(world.expert(), names)
        if driver == "reader":
            if t < WARM_UP / DT:
                shown.append((np.append(c[-1], 1.0), wanted))
            else:
                if reader is None:
                    reader = np.linalg.lstsq(np.array([s[0] for s in shown]), np.array([s[1] for s in shown]), rcond=None)[0]
                wanted = np.append(y[-1], 1.0) @ reader
        u[t] = np.clip(offset if wild else wanted + offset, -1, 1)
        if t >= TRAIN * ticks and t % EVERY == 0 and t + max(SPANS) < ticks:
            a, b = rng.uniform(-1, 1, m), rng.uniform(-1, 1, m)
            futures = {}
            for command in (a, b):
                twin, fell = copy.deepcopy(world), False
                for k in range(1, max(SPANS) + 1):
                    twin.step(commands(command))
                    fell = fell or bool(twin.tag())
                    if k in SPANS:
                        futures.setdefault(k, []).append(None if fell else flat(twin.nerves[0], sensors))
            probes.append((t, a, b, {k: None if f[0] is None or f[1] is None else f[0] - f[1] for k, f in futures.items()}))
        world.step(commands(u[t]))
    return np.array(y), np.array(c), u, down, probes, world.delay


def echoes(signal):
    """Fading averages of a signal, one per time constant: (ticks, len(ECHOES), wires)."""
    out = np.zeros((len(signal), len(ECHOES), signal.shape[1]))
    state = np.tile(signal[0], (len(ECHOES), 1))
    rates = np.array([min(1.0, DT / tau) for tau in ECHOES])[:, None]
    for t, value in enumerate(signal):
        state = state + rates * (value - state)
        out[t] = state
    return out


def products(a, b):
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def plain(y, first, second):
    return np.hstack([np.ones((len(y), 1)), y, first, second, products(y, first), products(y, second)])


def echoed(y, ey, before, eu, first, second):
    """`ey`: (n, echoes, wires) echoes of the readings; `before`: the last command; `eu`: echoes of the commands."""
    return np.hstack(
        [
            np.ones((len(y), 1)),
            y,
            ey.reshape(len(y), -1),
            before,
            eu.reshape(len(y), -1),
            first,
            second,
            products(y, first),
            products(y, second),
            products(ey[:, 0], first),
            products(ey[:, 0], second),
        ]
    )


def fit(x, target):
    gram = x.T @ x / len(x) + RIDGE * np.eye(x.shape[1])
    return np.linalg.solve(gram, x.T @ target / len(x))


def chain_plain(w, y, plan):
    """`plan`: (span, n, motors). One tick at a time from the present reading."""
    for command in plan:
        y = np.clip(y + plain(y, command, command) @ w, -5, 5)
    return y


def chain_echoed(w, y, ey, before, eu, plan):
    rates = np.array([min(1.0, DT / tau) for tau in ECHOES])[None, :, None]
    y, ey, eu = y.copy(), ey.copy(), eu.copy()
    for command in plan:
        y = np.clip(y + echoed(y, ey, before, eu, command, command) @ w, -5, 5)
        eu = eu + rates * (command[:, None, :] - eu)  # the command just given joins the past
        before = command
        ey = ey + rates * (y[:, None, :] - ey)
    return y


def study(job):
    body, variant, seed, driver = job
    y, c, u, down, probes, delay = record(body, variant, seed, driver)
    ticks = len(y)
    split = round(TRAIN * ticks)
    late_down = np.concatenate([np.zeros(delay, bool), down])[:ticks]  # the reading shown at t was taken at t - delay
    bad = np.cumsum(late_down)
    before = np.vstack([np.zeros((1, u.shape[1])), u[:-1]])
    ey, ec = echoes(y), echoes(c)
    eu = echoes(before)

    def clear(t, span):
        """No fall and no jump between five ticks before t and the end of the span."""
        lo = np.maximum(t - 5, 0)
        return bad[t + span] == bad[lo]

    def halves(t, span):
        sums = np.vstack([np.zeros((1, u.shape[1])), np.cumsum(u, axis=0)])
        half = max(span // 2, 1)
        first = (sums[t + half] - sums[t]) / half
        second = (sums[t + span] - sums[t + span - half]) / half if span > 1 else first
        return first, second

    # The two one-tick models.
    t = np.arange(split - 1)
    t = t[clear(t, 1)]
    tick = fit(plain(y[t], u[t], u[t]), y[t + 1] - y[t])
    tick_echo = fit(echoed(y[t], ey[t], before[t], eu[t], u[t], u[t]), y[t + 1] - y[t])

    def probed(span):
        usable = [(t, a, b, d[span]) for t, a, b, d in probes if d[span] is not None and clear(np.array(t), span)]
        # A long open-loop command can knock down every cartpole. In that case
        # there is no pair of falling-free futures to compare at this horizon.
        return tuple(np.asarray(column) for column in zip(*usable)) if usable else None

    out = {"change": {}, "error": {name: {} for name in MODELS}, "steer": {name: {} for name in MODELS}, "size": {}}
    out["counts"] = {}
    out["memory"] = {name: {} for name in ("tick", "tick+echo")}
    for seconds in MEMORIES:
        t = np.arange(max(split - round(seconds / DT), 0), split - 1)
        t = t[clear(t, 1)]
        short = fit(plain(y[t], u[t], u[t]), y[t + 1] - y[t])
        short_echo = fit(echoed(y[t], ey[t], before[t], eu[t], u[t], u[t]), y[t + 1] - y[t])
        for span in (12, 25):
            pair = probed(span)
            if pair is None or not np.any(pair[3]):
                for values in out["memory"].values():
                    values[seconds, span] = np.nan
                continue
            t, a, b, truth = pair
            plan_a, plan_b = np.repeat(a[None], span, axis=0), np.repeat(b[None], span, axis=0)
            said = chain_plain(short, y[t], plan_a) - chain_plain(short, y[t], plan_b)
            out["memory"]["tick"][seconds, span] = float(np.sqrt(np.mean((said - truth) ** 2) / np.mean(truth**2)))
            said = chain_echoed(short_echo, y[t], ey[t], before[t], eu[t], plan_a) - chain_echoed(
                short_echo, y[t], ey[t], before[t], eu[t], plan_b
            )
            out["memory"]["tick+echo"][seconds, span] = float(np.sqrt(np.mean((said - truth) ** 2) / np.mean(truth**2)))
    for span in SPANS:
        t = np.arange(split - span)
        t = t[clear(t, span)]
        first, second = halves(t, span)
        w_span = fit(plain(y[t], first, second), y[t + span] - y[t])
        w_echo = fit(echoed(y[t], ey[t], before[t], eu[t], first, second), y[t + span] - y[t])
        w_clean = fit(echoed(c[t], ec[t], before[t], eu[t], first, second), c[t + span] - c[t])

        def answers(t, first, second, plan):
            return {
                "now": y[t],
                "tick": chain_plain(tick, y[t], plan),
                "tick+echo": chain_echoed(tick_echo, y[t], ey[t], before[t], eu[t], plan),
                "span": y[t] + plain(y[t], first, second) @ w_span,
                "span+echo": y[t] + echoed(y[t], ey[t], before[t], eu[t], first, second) @ w_echo,
                "clean": c[t] + echoed(c[t], ec[t], before[t], eu[t], first, second) @ w_clean,
            }

        # Question A: what will the reading be, with the commands that were really given?
        t = np.arange(split, ticks - span)
        t = t[clear(t, span)]
        first, second = halves(t, span)
        plan = np.stack([u[t + j] for j in range(span)])
        truth = c[t + span]
        out["change"][span] = float(np.sqrt(np.mean((truth - c[t]) ** 2)))
        for name, guess in answers(t, first, second, plan).items():
            out["error"][name][span] = float(np.sqrt(np.mean((guess - truth) ** 2)))

        # Question B: what difference does the command make?
        pair = probed(span)
        if pair is None:
            out["counts"][span] = 0
            out["size"][span] = np.nan
            for name in MODELS:
                out["steer"][name][span] = (np.nan, np.nan)
            continue
        t, a, b, truth = pair
        out["counts"][span] = len(t)
        with_a = answers(t, a, a, np.repeat(a[None], span, axis=0))
        with_b = answers(t, b, b, np.repeat(b[None], span, axis=0))
        out["size"][span] = float(np.sqrt(np.mean(truth**2)))
        for name in MODELS:
            said = with_a[name] - with_b[name]
            out["steer"][name][span] = (float(np.sqrt(np.mean((said - truth) ** 2))), float(np.sqrt(np.mean(said**2))))
    return variant, seed, out


if __name__ == "__main__":
    body, jobs = sys.argv[1], int(sys.argv[2])
    chosen = sys.argv[3].split(",") if len(sys.argv) > 3 else ["exact", "noise only", "all three"]
    driver = sys.argv[4] if len(sys.argv) > 4 else "expert"
    assert driver in ("expert", "reader"), driver
    work = [(body, variant, seed, driver) for variant in chosen for seed in SEEDS]
    results = {variant: [] for variant in chosen}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for variant, seed, out in pool.map(study, work, chunksize=1):
            results[variant].append(out)
    spans = "".join(f"{span:>9d}" for span in SPANS)
    for variant in chosen:
        runs = results[variant]

        def mean(pick):
            return [float(np.mean([pick(run, span) for run in runs])) for span in SPANS]

        print(f"\n{body}, {variant}, driven by the {driver} (seeds {list(SEEDS)}; spans in ticks of {DT} s)")
        print(f"A. error of the forecast against the reading without noise (root mean square)\n  {'span':18s}{spans}")
        print(f"  {'the true change':18s}" + "".join(f"{x:9.4f}" for x in mean(lambda r, s: r["change"][s])))
        for name in MODELS:
            print(f"  {name:18s}" + "".join(f"{x:9.4f}" for x in mean(lambda r, s: r["error"][name][s])))
        print(f"B. the difference two commands make: relative error (0 exact, 1 as wrong as 'none')\n  {'span':18s}{spans}")
        for seed, run in zip(SEEDS, runs):
            print(f"  {'pairs, seed ' + str(seed):18s}" + "".join(f"{run['counts'][s]:9d}" for s in SPANS))
        # Keep the three-seed comparison. Never silently drop a seed with no survivors.
        print(f"  {'the true difference':18s}" + "".join(f"{x:9.4f}" for x in mean(lambda r, s: r["size"][s])))
        for name in MODELS[1:]:
            relative = mean(lambda r, s: r["steer"][name][s][0] / r["size"][s] if r["size"][s] > 1e-9 else np.nan)
            said = mean(lambda r, s: r["steer"][name][s][1])
            print(
                f"  {name:18s}"
                + "".join("        -" if np.isnan(x) else f"{x:9.2f}" for x in relative)
                + "   (size it says: "
                + " ".join("-" if np.isnan(x) else f"{x:.4f}" for x in said)
                + ")",
                flush=True,
            )
        print("C. the same with lessons from the last seconds only: relative error at spans of 12 / 25 ticks")
        print(f"  {'seconds of lessons':18s}" + "".join(f"{seconds:>14d}" for seconds in MEMORIES))
        for name in ("tick", "tick+echo"):
            cells = []
            for seconds in MEMORIES:
                at_12, at_25 = (float(np.mean([run["memory"][name][seconds, span] for run in runs])) for span in (12, 25))
                cells.append(f"{at_12:7.2f} /{at_25:5.2f}")
            print(f"  {name:18s}" + "".join(cells), flush=True)
