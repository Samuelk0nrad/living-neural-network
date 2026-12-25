"""Vary only the scalar feedback and score each visit under every objective."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from .. import goals, worlds
from . import archive, cohort, external, statistics, utility
from .rhythm import Rhythm

ROOT = cohort.FOLDER / "purposes"
FITS = utility.FITS
FAMILIES = (*worlds.FAMILIES, worlds.HOLDOUT)
BASELINES = ("idle", "random")
CASES = (*utility.LEARNED, *BASELINES)
OBJECTIVES = ("seek", "reflect", "avoid", "ring", "combined")
SIGNALS = (*OBJECTIVES, "muted")
WRONG = {"seek": "reflect", **dict.fromkeys(OBJECTIVES[1:], "seek")}
BEHAVIOR = ("distance", "reflected_distance", "ring_error", "near", "clear", "both", "wall")
FIELDS = (*OBJECTIVES, *BEHAVIOR)
PACKETS = 200
RADIUS = 0.75
NEAR = 0.6
# At a clearance of 0.6, being near automatically implies clearance by the triangle inequality.
CLEARANCE = 1.2
OFFSET = 0.45


def seeds(i, family):
    j = FITS.index(i) * len(FAMILIES) + FAMILIES.index(family)
    first = 862000 + j * cohort.LIVES
    return 861000 + j, tuple(range(first, first + cohort.LIVES)), 863000 + j


def setup(family, draws):
    world, starts, offset = draws
    batch = worlds.Batch(np.random.default_rng(world), len(starts), family=family, sensors=5, motors=3, ticks=2)
    target = np.random.default_rng(offset).choice([-OFFSET, OFFSET], (len(starts), 2))
    return batch, target


def measure(observation, target, wall):
    """Only one of the first five columns can go back to a controller."""
    x = observation[:, :2]
    seek = goals._score(x, target)
    reflect = goals._score(x, -target)
    distance = np.linalg.norm(x - target, axis=1)
    opposite = np.linalg.norm(x + target, axis=1)
    error = abs(distance - RADIUS)
    ring = goals._score(np.column_stack((error, np.zeros_like(error))), 0)
    near, clear = distance <= NEAR, opposite >= CLEARANCE
    return np.column_stack(
        (
            seek,
            reflect,
            -seek,
            ring,
            (seek - reflect) / 2,
            distance,
            opposite,
            error,
            near,
            clear,
            near & clear,
            wall,
        )
    )


def visit(case, net, family, draws, delay, *, packets=PACKETS):
    """Restart from the same template, with independent state and identical motor randomness."""
    if (
        case not in CASES
        or (net is None) != (case in BASELINES)
        or delay not in archive.DELAYS
        or packets < 2
        or packets % 2
    ):
        raise ValueError("Check controller, delay and complete scoring halves")
    _, starts, _ = draws
    n = len(starts)
    template, target = setup(family, draws)
    every = np.ones(n, bool)

    def run(signal):
        body = template.fork(np.arange(n))
        driver = None if net is None else Rhythm(net, 5, 3, starts)
        commands = np.zeros((packets, n, 3))
        if case == "random":
            commands = np.stack(
                [np.random.default_rng([s, 120785]).uniform(-1, 1, (packets, 3)) for s in starts], axis=1
            )
        messages = np.zeros((packets + 1, n))
        x = np.empty((packets + 1, n, 5))
        x[0] = body.observation
        scores = np.empty((packets, n, len(FIELDS)))
        pending = np.zeros((n, 3))
        for t in range(packets):
            if driver is not None:
                commands[t] = (
                    driver.start(x[t], messages[t], requests=every) if t % 2 == 0 else driver.middle(x[t], messages[t])
                )
            body.step(pending if delay else commands[t])
            pending = commands[t]
            x[t + 1] = body.observation
            # Physical boundary contact is recorded after movement and never sent to the model.
            wall = np.any(abs(body._x[0]) >= 1.5, axis=1)
            scores[t] = measure(x[t + 1], target, wall)
            if signal != "muted":
                messages[t + 1] = scores[t, :, OBJECTIVES.index(signal)]
        return {
            "values": scores.reshape(2, packets // 2, n, len(FIELDS)).mean(1),
            "layout": external.fingerprint(x[0], target),
            "first": external.fingerprint(x[0], messages[0], commands[0]),
            "prefix": external.fingerprint(x[1 : 2 + int(delay > 0)]),
            "trace": external.fingerprint(x, messages, commands, scores),
        }

    # Neither reference consumes the message. Score the same trajectory under all outcomes once.
    rows = [run("muted")] * len(SIGNALS) if net is None else [run(k) for k in SIGNALS]
    if any(len({row[k] for row in rows}) != 1 for k in ("layout", "first", "prefix")):
        raise ValueError("A goal changed the action or movement before feedback could matter")
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def path(i):
    if i not in FITS:
        raise ValueError("Unregistered purpose block")
    return ROOT / f"visits-{i}.npz"


def identity(i):
    draws = [seeds(i, f) for f in FAMILIES]
    return {
        "fit": i,
        "cases": CASES,
        "sources": [utility.identity(k, i) for k in utility.LEARNED],
        "families": FAMILIES,
        "delays": archive.DELAYS,
        "signals": SIGNALS,
        "fields": FIELDS,
        "packets": PACKETS,
        "packet_ms": 40,
        "radius": RADIUS,
        "near": NEAR,
        "clearance": CLEARANCE,
        "offset": OFFSET,
        "world_seeds": [d[0] for d in draws],
        "motor_seeds": [d[1] for d in draws],
        "target_seeds": [d[2] for d in draws],
    }


def check(i, data):
    meta = identity(i)
    keys = ("layout", "first", "prefix", "trace")
    if set(data) != set(meta) | set(keys) | {"values"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Wrong goals, starts or source models")
    shape = (len(CASES), len(FAMILIES), len(archive.DELAYS), len(SIGNALS))
    for k in keys:
        if (
            data[k].shape != shape
            or data[k].dtype != np.dtype("U64")
            or any(len(s) != 64 or set(s) - set("0123456789abcdef") for s in data[k].flat)
        ):
            raise ValueError("Invalid purpose trace fingerprint")
    worlds_and_targets = (setup(f, seeds(i, f)) for f in FAMILIES)
    layouts = np.array([external.fingerprint(body.observation, target) for body, target in worlds_and_targets])
    if (
        np.any(data["layout"] != layouts[None, :, None, None])
        or np.any(data["first"] != data["first"][:, :, :1, :1])
        or np.any(data["prefix"] != data["prefix"][..., :1])
    ):
        raise ValueError("Initial state or action differs before feedback could matter")
    a = data["values"]
    if a.shape != (*shape, 2, cohort.LIVES, len(FIELDS)) or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError("Invalid purpose measurements")
    seek, reflect, avoid, _, combined = np.moveaxis(a[..., :5], -1, 0)
    near, clear, both, _ = np.moveaxis(a[..., 8:], -1, 0)
    if (
        np.max(abs(a[..., :5])) > 1
        or np.any(a[..., 5:] < 0)
        or np.any(a[..., 5:8] > np.sqrt(2) * (1 + 1.5 + OFFSET))
        or np.any(a[..., 8:] > 1)
        or np.any(both > np.minimum(near, clear))
        or np.any(both < near + clear - 1 - 1e-12)
        or np.any(avoid != -seek)
        or not np.allclose(combined, (seek - reflect) / 2, rtol=0, atol=1e-12)
    ):
        raise ValueError("Impossible reward, distance or occupancy")
    for k in ("values", "trace"):
        ref = data[k][-len(BASELINES) :]
        if np.any(ref != ref[:, :, :, :1]):
            raise ValueError("A passive reference changed with the message")


def read(i):
    with np.load(path(i), allow_pickle=False) as t:
        data = dict(t)
    check(i, data)
    return data


def _visit(args):
    i, case, f, lag = args
    net = utility.model(case, i) if case in utility.LEARNED else None
    return visit(case, net, f, seeds(i, f), lag)


def collect(pool, i):
    cells = list(pool.map(_visit, product([i], CASES, FAMILIES, archive.DELAYS)))
    shape = (len(CASES), len(FAMILIES), len(archive.DELAYS))
    return {
        **identity(i),
        **{k: np.stack([r[k] for r in cells]).reshape(*shape, *v.shape) for k, v in cells[0].items()},
    }


def evaluate(fits, jobs, *, resume, replay):
    with ProcessPoolExecutor(jobs) as pool:
        for i in fits:
            target = path(i)
            if replay or resume and target.exists():
                for case in utility.LEARNED:
                    utility.model(case, i)
                previous = read(i)
                if not replay:
                    continue
            elif target.exists():
                raise ValueError("Existing purpose visits. Use --resume or --replay.")
            data = collect(pool, i)
            check(i, data)
            if replay:
                for k, v in previous.items():
                    if not np.array_equal(data[k], v):
                        raise ValueError(f"Purpose replay differs in block {i}, field {k}")
            else:
                archive.output(target, **data)
                read(i)
            print("Replayed" if replay else "Recorded", "purposes", i, flush=True)


def validate():
    files = {path(i) for i in FITS}
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Wrong purpose trial inventory")
    for i in FITS:
        for case in utility.LEARNED:
            utility.model(case, i)
            files.add(utility.path(case, i))
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def _effect(a, b):
    """Keep the per-fit paired differences. All of these intervals are descriptive."""
    result = statistics.effect(a, b)
    return {k: result[k] for k in ("gain", "low", "high", "positive", "blocks")}


def summarize(values):
    """Axes are fit, controller, family, delay, supplied feedback, half, start and score."""
    if values.shape != (
        len(FITS),
        len(CASES),
        len(FAMILIES),
        len(archive.DELAYS),
        len(SIGNALS),
        2,
        cohort.LIVES,
        len(FIELDS),
    ):
        raise ValueError("Expected complete comparable visits")
    # First average the eight starts so all subsequent comparisons preserve pairing.
    by_case = dict(zip(CASES, np.moveaxis(values.mean(-2), 1, 0), strict=True))
    records = {}
    effects = {}
    for k, x in by_case.items():
        mean = x.mean((0, 1, 2, 4))
        matrix = {s: dict(zip(FIELDS, row.tolist(), strict=True)) for s, row in zip(SIGNALS, mean, strict=True)}
        targets = {}
        for j, o in enumerate(OBJECTIVES):
            own = x[:, :, :, j, :, j]
            refs = {
                "wrong": x[:, :, :, SIGNALS.index(WRONG[o]), :, j],
                "muted": x[:, :, :, -1, :, j],
                **{ref: by_case[ref][:, :, :, -1, :, j] for ref in BASELINES},
            }
            effects[k, o] = own - refs["muted"]
            targets[o] = {
                "mean": float(own.mean()),
                "early": float(own[..., 0].mean()),
                "late": float(own[..., 1].mean()),
                "blocks": own.mean((1, 2, 3)).tolist(),
                "comparisons": {ref: _effect(own, v) for ref, v in refs.items()} if k in utility.LEARNED else {},
                "families": dict(zip(FAMILIES, own.mean((0, 2, 3)).tolist(), strict=True)),
                "delays": dict(zip(map(str, archive.DELAYS), own.mean((0, 1, 3)).tolist(), strict=True)),
            }
        # Clearance and approach define an intersection, whereas the reward
        # varies continuously even outside it. Track them on identical starts.
        joint = {
            f: _effect(
                x[:, :, :, SIGNALS.index("combined"), :, FIELDS.index(f)],
                x[:, :, :, SIGNALS.index("seek"), :, FIELDS.index(f)],
            )
            for f in ("near", "clear", "both")
        }
        records[k] = {"matrix": matrix, "targets": targets, "joint": joint}
    return {
        "fits": list(FITS),
        "families": FAMILIES,
        "objectives": OBJECTIVES,
        "signals": SIGNALS,
        "wrong": WRONG,
        "records": records,
        "feedback_effect": {
            k: {o: _effect(effects[k, o], effects["visible", o]) for o in OBJECTIVES} for k in ("changing", "mixed")
        },
    }


def summary():
    return summarize(np.stack([read(i)["values"] for i in FITS]))


def results(study):
    """Show every score in its own units and compare trajectories on the same purpose."""
    from .tables import estimate, label, number, table

    records = study["records"]

    def rows():
        for k in utility.LEARNED:
            for o, v in records[k]["targets"].items():
                yield k, o, v

    parts = [
        "# Same bodies, different purposes",
        "[Protocol and interpretation](purposes-design.md) · [Earlier hidden goals](utility-design.md) · [Overview](README.md)",
        "All controllers get the same anonymous sensor interface and start with zero feedback. Every visit lasts eight seconds. Only the feedback rule changes across visits at fixed weights. All outcomes below use twelve training blocks. Intervals are descriptive 95% paired bootstrap intervals.",
        "## Does the matching feedback help?",
        "Each row scores the named purpose, even when the network receives a different message. The comparison signal for Seek is Reflect. All other purposes use Seek as the comparison. Muted sends zero feedback. Idle sends zero commands, and Random sends uniform commands. Positive differences favor the run receiving the matching message.",
        table(
            "Controller|Purpose|Mean|First 4 s|Last 4 s|Over comparison|Over muted|Positive vs muted|Over idle|Over random",
            (
                (
                    label(k),
                    label(o),
                    number(v["mean"]),
                    number(v["early"]),
                    number(v["late"]),
                    estimate(v["comparisons"]["wrong"]),
                    estimate(v["comparisons"]["muted"]),
                    v["comparisons"]["muted"]["positive"],
                    estimate(v["comparisons"]["idle"]),
                    estimate(v["comparisons"]["random"]),
                )
                for k, o, v in rows()
            ),
        ),
        "## Does practice with changing goals improve the use of feedback?",
        "For each model subtract its muted score from its own matching score. Subtract the same difference for Visible. A gain can reflect a worse muted score. Check the original means above.",
        table(
            "Controller|Purpose|Change in benefit relative to Visible|Positive runs",
            (
                (label(k), label(o), estimate(v), v["positive"])
                for k, r in study["feedback_effect"].items()
                for o, v in r.items()
            ),
        ),
        "## Do the objectives reward the same movement?",
        "Distances use the first two readings. Ring error is absolute deviation from radius 0.75. Near counts the fraction of time within 0.6 of the first point. Clear counts time at least 1.2 from the reflected point. Both requires both conditions at once. Wall counts packets ending at a physical boundary. A large Avoid reward can arise from staying at a wall.",
        table(
            "Controller|Supplied feedback|Distance|Reflected distance|Ring error|Near|Clear|Both|Wall",
            (
                (label(k), label(s) if k in utility.LEARNED else "None", *(number(row[f]) for f in BEHAVIOR))
                for k, r in records.items()
                for s, row in r["matrix"].items()
                if k in utility.LEARNED or s == "muted"
            ),
        ),
        "### Approach and avoid together",
        "Combined feedback minus Seek feedback on exactly the same bodies and goals. Reward is continuous. Both counts the fraction of time satisfying the two distance limits simultaneously. Moving a little closer to a boundary can change that fraction even when the average score moves the other way. The intervals for the distance limits are a follow-up after inspecting their averages.",
        table(
            "Controller|Combined reward|Near|Clear|Both|Positive for Both",
            (
                (
                    label(k),
                    estimate(records[k]["targets"]["combined"]["comparisons"]["wrong"]),
                    *(estimate(records[k]["joint"][f]) for f in ("near", "clear", "both")),
                    records[k]["joint"]["both"]["positive"],
                )
                for k in utility.LEARNED
            ),
        ),
        "## Cross-scoring each trajectory",
        "Compare rows within a column. For example, a high Combined score on the Seek row shows that approaching one point can already fulfill both requirements. Scores from different columns have different meanings.",
        table(
            "Controller|Supplied feedback|" + "|".join(map(label, OBJECTIVES)),
            (
                (label(k), label(s) if k in utility.LEARNED else "None", *(number(row[o]) for o in OBJECTIVES))
                for k, r in records.items()
                for s, row in r["matrix"].items()
                if k in utility.LEARNED or s == "muted"
            ),
        ),
        "## Matching feedback by family and delay",
        "Family columns average both delays. Delay columns average five families. The cable is the held-out family.",
        table(
            "Controller|Purpose|" + "|".join(map(label, FAMILIES)) + "|0 ms|40 ms",
            (
                (
                    label(k),
                    label(o),
                    *(number(v["families"][f]) for f in FAMILIES),
                    *(number(v["delays"][str(d)]) for d in archive.DELAYS),
                )
                for k, o, v in rows()
            ),
        ),
        "## Matching feedback by training block",
        table(
            "Controller|Purpose|" + "|".join(map(str, study["fits"])),
            ((label(k), label(o), *(number(a) for a in v["blocks"])) for k, o, v in rows()),
        ),
    ]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=list(FITS))
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.fits)) != len(args.fits) or args.replay and args.resume:
        parser.error("Use positive jobs, unique fits and --resume only with --evaluate")
    evaluate(args.fits, args.jobs, resume=args.resume, replay=args.replay)
