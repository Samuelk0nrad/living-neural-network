"""Descriptive development curves on the 24 starts used during physical practice.

Only fit 1240. Keep the same final weights and starts in each registered test,
even if a network earlier in training looked better here.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from . import archive, cohort, coverage, development, rover_history, streaming

FIT = 1240
ORIGINAL = ("raw_drone", "polar", "arm", "tray")
BODIES = (*ORIGINAL, *(k for k in archive.BODIES if k not in ORIGINAL))
FIELDS = (*archive.RESULTS, "saturation")
STARTS = np.arange(1280000, 1280024).reshape(3, 8)
SHORT = tuple(range(256, 1025, 256))
LONG = tuple(range(512, 4097, 512))
ROWS = (("parent", 0), *product(coverage.TRAIN, SHORT), *product(("extended", "preserve"), LONG))
INTERIOR = tuple(product(("focus", "lag"), (0.25, 0.5, 0.75)))
ROOT = cohort.FOLDER / "coverage-curves"
FILE = ROOT / "visits.npz"


def path(case, step):
    if (case, step) not in ROWS:
        raise ValueError("Unregistered development checkpoint")
    if case == "parent" or step == coverage.schedule(case, FIT).updates:
        return coverage.path(case, FIT)
    return ROOT / "models" / f"{case}-{step}.npz"


def model(case, step, *, save=False):
    p = path(case, step)
    if p.parent != ROOT / "models":
        return coverage.model(case, FIT)
    if save:
        src = coverage.folder(case, FIT) / f"step-{step}.npz"
        coverage.snapshot(case, FIT, step, src)
        development.copy_once(src, p)
    return coverage.snapshot(case, FIT, step, p)


def interpolated(case, fraction):
    """Recreate one static set of weights from a parent and its own continuation."""
    if (case, fraction) not in INTERIOR:
        raise ValueError("Unregistered interpolation")
    parent, final = (coverage.model(k, FIT) for k in ("parent", case))
    weights = {
        k: np.float32(1 - fraction) * getattr(parent, k) + np.float32(fraction) * getattr(final, k)
        for k in ("mix", "mix_bias", "read", "read_bias")
    }
    return replace(parent, **weights)


def metadata(rows):
    return {
        "cases": [c for c, _ in rows],
        "steps": [s for _, s in rows],
        "fit": FIT,
        "bodies": BODIES,
        "delays": archive.DELAYS,
        "starts": STARTS,
        "fields": FIELDS,
        "threshold": rover_history.LIMIT,
        "weights": [archive.digest(path(*r)) for r in rows],
        "endpoints": [k for k, _ in INTERIOR],
        "fractions": [f for _, f in INTERIOR],
    }


def check(v, rows=ROWS):
    shape = (len(rows), len(BODIES), len(archive.DELAYS), STARTS.size, len(FIELDS))
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError("Wrong development measurements")
    if np.max(abs(v[..., :3])) > 1.00001 or (v[..., 4] < 0).any() or (v[..., 4] > 1.00001).any():
        raise ValueError("Invalid reward or command power")
    if (v[..., 3] < 0).any() or (v[..., 3] % 1).any():
        raise ValueError("Invalid failure counts")
    power, sat = v[..., 4], v[..., 5]
    bound = rover_history.LIMIT**2
    if (
        (sat < 0).any()
        or (sat > 1).any()
        or (power < sat * bound - 1e-6).any()
        or (power > sat + (1 - sat) * bound + 1e-6).any()
    ):
        raise ValueError("Invalid command saturation or power")


def read(*, interior=False):
    meta = metadata(ROWS)
    with np.load(FILE, allow_pickle=False) as data:
        if set(data.files) != {*meta, "values", "interior"} or any(
            not np.array_equal(data[k], v) for k, v in meta.items()
        ):
            raise ValueError("Different development models, visits or starts")
        values, mixtures = data["values"], data["interior"]
    check(values)
    check(mixtures, INTERIOR)
    return mixtures if interior else values


def validate():
    inventory = {FILE}
    for r in ROWS:
        model(*r)
        p = path(*r)
        if p.parent == ROOT / "models":
            inventory.add(p)
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected physical practice development files")
    read()
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


class Commands:
    """Passively count both issued commands in every pair, including a final pending one."""

    windows = ()

    def __init__(self):
        self.extreme = 0
        self.count = 0

    def observe(self, t, first, second, mean, calls):
        for action in (first, second):
            self.extreme += np.count_nonzero(np.abs(action) > rover_history.LIMIT, axis=1)
            self.count += action.shape[1]

    @property
    def fraction(self):
        return self.extreme / self.count


def _job(args):
    trace = Commands()
    record, calls = streaming.rollout(*args, schedule=np.full((250, 8), 2, np.uint8), trace=trace)
    if not np.all(calls == 2):
        raise ValueError("Expected a sensor reading every 40 ms")
    return np.column_stack((record[:, : len(archive.RESULTS)], trace.fraction))


def collect(jobs, *, replay):
    if jobs < 1:
        raise ValueError("Expected at least one worker")
    if not replay and FILE.exists():
        raise FileExistsError(FILE)
    expected = np.concatenate((read(), read(interior=True))) if replay else None
    outputs = []
    with ProcessPoolExecutor(jobs) as pool:
        for i, row in enumerate(ROWS + INTERIOR):
            net = model(*row, save=not replay) if i < len(ROWS) else interpolated(*row)
            tasks = ((net, body, seeds.tolist(), d) for body, d, seeds in product(BODIES, archive.DELAYS, STARTS))
            data = np.stack(list(pool.map(_job, tasks))).reshape(len(BODIES), 2, STARTS.size, len(FIELDS))
            if replay:
                np.testing.assert_array_equal(data, expected[i])
            outputs.append(data)
            print("Replayed" if replay else "Measured", *row, flush=True)
    values, mixtures = np.stack(outputs[: len(ROWS)]), np.stack(outputs[len(ROWS) :])
    check(values)
    check(mixtures, INTERIOR)
    if not replay:
        archive.output(FILE, values=values, interior=mixtures, **metadata(ROWS))
    validate()


def summary(values=None, *, interior=False):
    v = read(interior=interior) if values is None else values
    rows = INTERIOR if interior else ROWS
    check(v, rows)
    return [
        {
            "case": k,
            ("fraction" if interior else "step"): step,
            "air": score[0, ..., 0].mean(-1).tolist(),
            "clear": (score[0, ..., 3] == 0).sum(-1).tolist(),
            "events": score[0, ..., 3].sum(-1).astype(int).tolist(),
            "previous": score[1 : len(ORIGINAL), ..., 0].mean((1, 2)).tolist(),
            "bodies": {
                name: {"reward": body[..., 0].mean(-1).tolist(), "saturation": body[..., 5].mean(-1).tolist()}
                for name, body in zip(BODIES, score, strict=True)
            },
        }
        for (k, step), score in zip(rows, v, strict=True)
    ]


def results(curves, interior=()):
    from .tables import label, number, table

    def row(r):
        return [
            "Long Changing" if r["case"] == "parent" else r["case"].title(),
            r.get("step", r.get("fraction")),
            *map(number, r["air"]),
            *(" / ".join(map(str, r[m])) for m in ("clear", "events")),
            *map(number, r["previous"]),
            number(sum(r["bodies"]["rover"]["reward"]) / 2),
        ]

    return (
        "\n\n".join(
            [
                "# How did flight and earlier skills change during practice?",
                "[Training decisions](development.md) · [Practice design](coverage-design.md) · [Refinements](refinement-design.md)",
                "Short schedules and interpolations use CPU files. Extended and Preserve use [GPU training](device-design.md). Differences across devices can include arithmetic effects.",
                "These are development checks of one training run, fit 1240. They informed the experiments and cannot serve as independent evidence. Each checkpoint uses the same 24 starts from 1280000 to 1280023. Every visit starts with empty memory and lasts 20 seconds.",
                "Flight shows mean planar reward at each motor delay. Clear visits and total crashes list 0 ms first, then 40 ms. The last four columns average both delays on earlier tasks. We added the rover after seeing a large loss there. Crashes can recur after a forced pause. A clear flight can miss its target.",
                table(
                    "Training|Updates|Flight 0 ms|Flight 40 ms|Clear out of 24|Crashes|Polar|Arm|Tray|Rover",
                    [row(r) for r in curves],
                ),
                "Focus replaces ordinary practice with a second group of flight exercises. It changes both the amount of flight experience and the amount of rehearsal. Extended and Preserve stretch the entire learning rate schedule. Comparing earlier points on these curves with another method's endpoint can also change the rate. All formal comparisons use the scheduled final checkpoints.",
            ]
            + (
                [
                    "## Between the parent and the final weights",
                    "These six files are reconstructed from the four parameter arrays of the parent and a continuation of that same parent. A fraction of 0.25 takes 25% of the final weights and 75% of the parent weights. Neither model is active as a separate controller. Use the zero-update parent above for fraction zero and the corresponding 1,024-update row for fraction one.",
                    table(
                        "End file|Fraction|Flight 0 ms|Flight 40 ms|Clear out of 24|Crashes|Polar|Arm|Tray|Rover",
                        [row(r) for r in interior],
                    ),
                ]
                if interior
                else []
            )
            + [
                "## Which commands reached the limits?",
                "Each row counts the percentage of issued motor components above .95 in absolute value. Count all 500 intervals including any final pending command. A strong command may be useful. Compare reward at the same delay. The [rover check](rover-history-design.md) also tests the commands on a common history.",
            ]
            + [
                "### "
                + label(body)
                + "\n\n"
                + table(
                    "Training|Updates or final weight fraction|Reward 0 ms|Reward 40 ms|Extreme 0 ms|Extreme 40 ms",
                    [
                        [
                            "Long Changing" if r["case"] == "parent" else label(r["case"]),
                            r["step"] if "step" in r else f"{r['fraction']:.0%}",
                            *map(number, r["bodies"][body]["reward"]),
                            *(f"{v:.2%}" for v in r["bodies"][body]["saturation"]),
                        ]
                        for r in (*curves, *interior)
                    ],
                )
                for body in BODIES
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    collect(args.jobs, replay=args.replay)


if __name__ == "__main__":
    main()
