"""Vary one private depth after a command. All later decisions belong to the same frozen network."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np

from .. import motion_check
from . import archive, between, cohort, compute, policy, spare, statistics, streaming
from . import private_timing as timing
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "silent-value"
CHECKS = tuple(32 * j + j % 2 for j in range(16))
HORIZONS = (4, 8)
WINDOW = max(HORIZONS)
FIELDS = ("command", "score", "calls")
FEE = timing.PRICE * timing.RATE


def starts(i):
    base = 895000 + cohort.FITS.index(i) * cohort.LIVES
    return tuple(range(base, base + cohort.LIVES))


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unknown training block")
    return ROOT / f"{i}.npz"


def _send(driver, worlds, lag, t, feedback):
    previous = driver.agent.u
    x = np.stack([w.observation for w in worlds])
    if t % 2:
        sent = driver.middle(x, feedback)
    else:
        sent = driver.start(x, feedback, requests=np.ones(len(worlds), bool))
    score = compute.move(worlds, previous if lag else sent, 2)
    # All real packets arrive, so the latest score is always the next feedback.
    if t % 2 and not np.array_equal(driver.complete(score)[1], score):
        raise ValueError("Expected a complete 40 ms packet")
    return sent, score


def _branch(driver, worlds, lag, t, score, uniforms, depth):
    actor, copies = deepcopy((driver, worlds), {id(driver.agent.net): driver.agent.net})
    counts = np.full(len(copies), depth, np.uint8)
    between.write(actor.agent, counts)
    rows = [(actor.agent.u.copy(), score, counts)]
    for j in range(t + 1, t + WINDOW):
        action, score = _send(actor, copies, lag, j, score)
        rows.append((action, score, spare.write(actor.agent, uniforms[j])))
    return tuple(np.stack(v, 1) for v in zip(*rows, strict=True))


def _reference(net, body, seeds, lag, cycles, checks):
    """Instrument only the direct motor readout on a separate run of the deployed policy."""
    actions = []

    def record(out):
        command = net.motor(out)
        actions.append(command.copy())
        return command

    observer = SimpleNamespace(advance=net.advance, motor=record, width=net.width)
    _, calls, scores = spare.visit(observer, body, seeds, lag, cycles=cycles, price=timing.PRICE, cap=2, trace=True)
    windows = np.asarray(checks)[:, None] + np.arange(WINDOW)
    return tuple(a[windows].swapaxes(1, 2) for a in (np.stack(actions), scores.T, calls))


def _fingerprint(rows):
    digest = hashlib.sha256()
    for data in rows:
        digest.update(data.astype(data.dtype.newbyteorder("<"), copy=False).tobytes())
    return digest.hexdigest()


def _realized(probabilities, uniforms, checks):
    p, q = np.moveaxis(probabilities, -1, 0)
    u, v = np.moveaxis(uniforms[list(checks)], 1, 0)
    return (u < p).astype(np.uint8) * (1 + (v < q).astype(np.uint8))


def _select(traces, depth):
    i, j = np.indices(depth.shape)
    return tuple(x[i, j, depth] for x in traces)


def probe(net, body, seeds, lag, *, cycles=between.CYCLES, checks=CHECKS):
    if (
        lag not in archive.DELAYS
        or not checks
        or checks[0] < 0
        or checks[-1] + WINDOW > 2 * cycles
        or tuple(sorted(set(checks))) != checks
        or not seeds
    ):
        raise ValueError("Invalid probe window or motor delay")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds, price=timing.PRICE)
    uniforms = spare.draws(seeds, cycles)[:, :2]
    score = np.zeros(len(seeds))
    samples, probs = [], []
    for t in range(checks[-1] + 1):
        _, score = _send(driver, worlds, lag, t, score)
        if t in checks:
            a = driver.agent
            _, after_one = a._trial(a.u, slice(None))
            probs.append(np.stack((a.request(), policy.sigmoid(after_one[..., 4].mean((1, 2)))), -1))
            branches = [_branch(driver, worlds, lag, t, score, uniforms, k) for k in range(3)]
            samples.append(tuple(np.stack(v, 1) for v in zip(*branches, strict=True)))
        spare.write(driver.agent, uniforms[t])
    pq = np.stack(probs)
    data = tuple(np.stack(v) for v in zip(*samples, strict=True))
    selected = _select(data, _realized(pq, uniforms, checks))
    control = _reference(net, body, seeds, lag, cycles, checks)
    for actual, expected in zip(selected, control, strict=True):
        np.testing.assert_array_equal(actual, expected)
    return dict(zip(FIELDS, data, strict=True), pq=pq, witness=_fingerprint(control))


def identity(i):
    return {
        "fit": i,
        "source": archive.digest(timing.path(i)),
        "starts": starts(i),
        "bodies": archive.BODIES,
        "delays": archive.DELAYS,
        "checks": CHECKS,
        "horizons": HORIZONS,
        "motors": [motion_check.body(b, 0).motors for b in archive.BODIES],
        "price": timing.PRICE,
        "rate": timing.RATE,
        "clock": spare.CLOCK,
        "cycles": between.CYCLES,
    }


def check(i, rows):
    meta = identity(i)
    if set(rows) != {*meta, *FIELDS, "pq", "witness"} or any(not np.array_equal(rows[k], v) for k, v in meta.items()):
        raise ValueError("Unexpected checkpoint, starts or intervention settings")
    action, reward, calls, pq = (rows[k] for k in (*FIELDS, "pq"))
    shape = len(archive.BODIES), len(archive.DELAYS), len(CHECKS), cohort.LIVES
    trace = (*shape, 3, WINDOW)
    if (
        action.shape != (*trace, max(meta["motors"]))
        or action.dtype != np.float32
        or reward.shape != trace
        or reward.dtype != np.float64
        or calls.shape != trace
        or calls.dtype != np.uint8
        or pq.shape != (*shape, 2)
        or pq.dtype != np.float32
        or rows["witness"].shape != shape[:2]
        or not all(np.isfinite(v).all() for v in (action, reward, pq))
        or np.max(abs(action)) > 1
        or np.max(abs(reward)) > 1.00001
        or np.any((pq < 0) | (pq > 1))
        or np.any(calls > 2)
        or np.any(calls[..., 0] != np.arange(3))
    ):
        raise ValueError("Invalid private depths or trace arrays")
    if np.any(action[..., 0, :] != action[..., :1, 0, :]):
        raise ValueError("A private update changed the issued command")
    uniforms = spare.draws(starts(i), between.CYCLES)[:, :2]
    for b, motors in enumerate(meta["motors"]):
        if np.any(action[b, ..., motors:]):
            raise ValueError("Unexpected padded motors")
        for d, lag in enumerate(archive.DELAYS):
            early = reward[b, d, ..., : 1 + int(bool(lag))]
            if np.any(early != early[..., :1, :]):
                raise ValueError("A silent update affected reward before the next command could arrive")
            depth = _realized(pq[b, d], uniforms, CHECKS)
            traces = action[b, d, ..., :motors], reward[b, d], calls[b, d]
            if _fingerprint(_select(traces, depth)) != rows["witness"][b, d]:
                raise ValueError("Selected continuation disagrees with the direct visit")


def read(i):
    timing.model(i)
    with np.load(trial(i), allow_pickle=False) as data:
        rows = dict(data)
    check(i, rows)
    return rows


def _run(args):
    i, body, delay = args
    return probe(timing.model(i), body, starts(i), delay)


def collect(pool, i, *, resume, replay):
    if trial(i).exists() and not replay:
        if not resume:
            raise FileExistsError(trial(i))
        read(i)
        return
    saved = read(i) if replay else None
    rows = identity(i)
    outputs = list(pool.map(_run, product([i], archive.BODIES, archive.DELAYS)))
    for item in outputs:
        x = item["command"]
        width = max(rows["motors"]) - x.shape[-1]
        item["command"] = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, width)])
    for key in outputs[0]:
        data = np.stack([v[key] for v in outputs])
        rows[key] = data.reshape(len(archive.BODIES), len(archive.DELAYS), *data.shape[1:])
    check(i, rows)
    if replay:
        for key in rows:
            np.testing.assert_array_equal(rows[key], saved[key])
    else:
        archive.output(trial(i), **rows)
    print("Replayed" if replay else "Measured", "silent updates", i, flush=True)


def validate():
    files = {trial(i) for i in cohort.FITS}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected silent update files")
    for i in cohort.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def probabilities(pq):
    p, q = np.moveaxis(np.asarray(pq, float), -1, 0)
    return np.stack((1 - p, p * (1 - q), p * q), -1)


def compare(weights, outcome):
    """The last two axes are lives and forced depths. Preserve every other stratum."""
    if weights.shape != outcome.shape or outcome.shape[-1] != 3 or outcome.shape[-2] < 2:
        raise ValueError("Expected matched outcomes for three depths")
    return {
        "learned": (weights * outcome).sum(-1),
        "reassigned": (weights.mean(-2, keepdims=True) * outcome).sum(-1),
        **dict(zip(timing.FIXED, np.moveaxis(outcome, -1, 0), strict=True)),
        "hindsight": outcome.max(-1),
    }


def _contrast(values):
    learned = values["learned"]
    return {
        "means": {k: float(a.mean()) for k, a in values.items()},
        "tests": {k: statistics.effect(learned, a) for k, a in values.items() if k != "learned"},
        "delays": {
            str(lag): statistics.effect(learned[:, :, d], values["reassigned"][:, :, d])
            for d, lag in enumerate(archive.DELAYS)
        },
    }


def summarize(rows):
    if len(rows) != len(cohort.FITS) or tuple(archive.BODIES[: len(streaming.MAIN)]) != tuple(streaming.MAIN):
        raise ValueError("Expected paired training blocks and separate body groups")
    reward, calls, pq = (np.stack([row[k] for row in rows]) for k in ("score", "calls", "pq"))
    weights = probabilities(pq)
    study = {}
    for key, group in (("main", statistics.MAIN), ("transfer", statistics.EXTRA)):
        w = weights[:, group]
        result = {"probabilities": w.reshape(-1, 3).mean(0).tolist(), "horizons": {}}
        for n in HORIZONS:
            raw = reward[:, group, ..., :n].mean(-1)
            work = calls[:, group, ..., :n].mean(-1)
            result["horizons"][str(40 * n)] = {
                "raw": _contrast(compare(w, raw)),
                "net": _contrast(compare(w, raw - FEE * work)),
                "calls": {k: float(a.mean()) for k, a in compare(w, work).items() if k != "hindsight"},
            }
        study[key] = result
    return study


def summary():
    return summarize([read(i) for i in cohort.FITS])


def results(study):
    from .tables import estimate, number, table

    parts = [
        "# Does this decision benefit from another private update?",
        "[Protocol and limits](silent-value-design.md) · [Whole visits](private-timing.md) · [Overview](README.md)",
        "At each test instant the network already sent a command. We changed how many times it updated its memory before the next packet. Each copy then controlled the body with the same weights and its own subsequent feedback. The command and the rewards before another command could arrive matched exactly. The realized branches also reproduced the direct controller's commands, rewards and call counts throughout every window.",
        "Each score is a mean per 40 ms packet. Net subtracts 0.0025 per private update including later calls. The table averages over the first decision's probabilities. Reassigned gives those probabilities to a randomly chosen life of the same age, body, training block and motor delay. Its expected initial cost matches Learned. Hindsight uses the best observed depth separately for raw and net reward. Only the evaluator can see those outcomes.",
    ]
    for key, title in (("main", "Seven main bodies"), ("transfer", "Four additional bodies")):
        group = study[key]
        windows = group["horizons"]
        parts.extend(
            [
                "## " + title,
                "Mean probabilities for zero, one and two updates were "
                + ", ".join(number(p) for p in group["probabilities"])
                + " respectively.",
                table(
                    "Window|First decision|Raw|Calls per packet|Net",
                    (
                        (
                            ms + " ms",
                            k.capitalize(),
                            number(raw, 7),
                            number(v["calls"].get(k)),
                            number(v["net"]["means"][k], 7),
                        )
                        for ms, v in windows.items()
                        for k, raw in v["raw"]["means"].items()
                    ),
                ),
                "### Learned minus each comparison",
                table(
                    "Window|Comparison|Raw difference|Net difference|Positive net blocks",
                    (
                        (ms + " ms", k.capitalize(), estimate(v["raw"]["tests"][k], 7), estimate(d, 7), d["positive"])
                        for ms, v in windows.items()
                        for k, d in v["net"]["tests"].items()
                    ),
                ),
                table(
                    "Window|Motor delay|Raw over reassigned|Net over reassigned",
                    (
                        (ms + " ms", lag + " ms", estimate(v["raw"]["delays"][lag], 7), estimate(d, 7))
                        for ms, v in windows.items()
                        for lag, d in v["net"]["delays"].items()
                    ),
                ),
            ]
        )
    parts.append(
        "Intervals resample the twelve training blocks. The central descriptive comparison is net gain over reassignment on the seven main bodies at 320 ms. A local benefit can coexist with a loss against always skipping. These short windows cannot establish planning or predict the result of changing every decision. The final update in each window pays a charge even if its benefit comes later."
    )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.fits)) != len(args.fits) or args.replay and args.resume:
        parser.error("Use positive jobs, unique fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)
