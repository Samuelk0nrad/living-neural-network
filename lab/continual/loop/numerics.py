"""Re-evaluate a shared FP32 cell with each motor at identical matrix row offsets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product

import numpy as np

from . import archive, cohort, motor_noise, policy, statistics, streaming

ROOT = cohort.FOLDER / "numerics"
CASES = motor_noise.CASES
CONTROLS = ("shared", "zero")


@dataclass(frozen=True)
class MotorMajor(policy.Weights):
    """Same weights, inputs and operations. Batch the projection by motor rather than life alone."""

    peaks: list | None = None

    def project_inputs(self, p):
        return (p.swapaxes(1, 2) @ self.mix.T).swapaxes(1, 2) + self.mix_bias

    def advance(self, *args, **kwargs):
        state, out = super().advance(*args, **kwargs)
        if self.peaks is not None:
            self.peaks.append(np.ptp(state, axis=2).max((1, 2)))
        return state, out


def conditions():
    return tuple(("usual", b) for b in archive.BODIES) + tuple((k, "quad") for k in CONTROLS)


def path(case, i):
    if case not in CASES or i not in cohort.FITS:
        raise ValueError("Unregistered arithmetic control")
    return ROOT / "trials" / f"{case}-{i}.npz"


def reference(rows):
    keys, bodies = zip(*conditions(), strict=True)
    methods = [motor_noise.METHODS.index(k) for k in keys]
    names = [archive.BODIES.index(b) for b in bodies]
    return rows["values"][methods, names], rows["traces"][methods, names]


def identity(case, i, original):
    return {
        **{
            k: original[k]
            for k in ("case", "fit", "init", "source", "starts", "fields", "delays", "cycles", "price", "clock_ms")
        },
        "baseline": archive.digest(motor_noise.path(case, i)),
        "projection": "per motor FP32",
        "conditions": conditions(),
        "hidden_controls": CONTROLS,
    }


def check(rows, expected):
    if set(rows) != set(expected) | {"values", "traces", "peak_state"} or any(
        not np.array_equal(rows[k], v) for k, v in expected.items()
    ):
        raise ValueError("Different arithmetic control, checkpoint or reference")
    shape = len(conditions()), len(archive.DELAYS)
    n = len(expected["starts"])
    v, traces, state = rows["values"], rows["traces"], rows["peak_state"]
    if (
        v.shape != (*shape, n, len(motor_noise.FIELDS))
        or not np.isfinite(v).all()
        or np.any(abs(v[..., :3]) > 1.00001)
        or np.any(v[..., 3:] < 0)
        or np.any(v[..., 3] % 1)
        or np.any(v[..., 4] > 1.00001)
        or np.any(v[..., 5] != 2)
        or np.any(v[..., 6] > 1)
        or np.any(v[..., 7:] > 2.00001)
        or np.any(v[..., -2] > v[..., -1])
        or traces.shape != shape
        or traces.dtype.kind != "U"
        or np.any(np.char.str_len(traces) != 64)
        or state.shape != (len(CONTROLS), len(archive.DELAYS), n)
        or not np.isfinite(state).all()
        or np.any((state < 0) | (state > 2.00001))
    ):
        raise ValueError("Invalid arithmetic measurements")


def read(case, i):
    original = motor_noise.read(case, i)
    with np.load(path(case, i), allow_pickle=False) as data:
        rows = dict(data)
    check(rows, identity(case, i, original))
    return rows, original


def _visit(args):
    case, i, condition, delay = args
    method, body = condition
    net, _ = motor_noise.source(case, i)
    measured = MotorMajor(**vars(net), peaks=[] if method in CONTROLS else None)
    v, trace = motor_noise.visit(
        measured, body, motor_noise.starts(i), delay, method, cycles=motor_noise.CYCLES, replay=False
    )
    if measured.peaks is None:
        return v, trace, None
    if len(measured.peaks) != 2 * motor_noise.CYCLES:
        raise ValueError("A state update was skipped")
    return v, trace, np.max(measured.peaks, axis=0)


def collect(pool, case, i, *, resume, replay):
    dest = path(case, i)
    if dest.exists() and not replay:
        if not resume:
            raise FileExistsError(dest)
        read(case, i)
        return
    if replay:
        saved, original = read(case, i)
    else:
        original = motor_noise.read(case, i)
    expected = identity(case, i, original)
    jobs = product([case], [i], conditions(), archive.DELAYS)
    values, traces, peaks = zip(*pool.map(_visit, jobs), strict=True)
    shape = len(conditions()), len(archive.DELAYS)
    rows = {
        **expected,
        "values": np.stack(values).reshape(*shape, -1, len(motor_noise.FIELDS)),
        "traces": np.asarray(traces).reshape(shape),
        "peak_state": np.stack([x for x in peaks if x is not None]).reshape(len(CONTROLS), shape[1], -1),
    }
    check(rows, expected)
    if replay:
        for field in ("values", "traces", "peak_state"):
            np.testing.assert_array_equal(saved[field], rows[field])
    else:
        archive.output(dest, **rows)
    print("Replayed" if replay else "Measured", case, i, flush=True)


def validate():
    inventory = set()
    for k, i in product(CASES, cohort.FITS):
        read(k, i)
        inventory.add(path(k, i))
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Unexpected arithmetic archive")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def compare(original, measured, changed):
    """Keep the timing and start dimensions paired within each training block."""
    a, b = original[..., 0], measured[..., 0]
    return {
        "original": float(a.mean()),
        "measured": float(b.mean()),
        "change": statistics.effect(b, a),
        "absolute": float(abs(b - a).mean()),
        "failures": [int(v[..., 3].sum()) for v in (original, measured)],
        "different": int(changed.sum()),
        "batches": changed.size,
        "visits": a.size,
        "spread": [float(v[..., -2].mean()) for v in (original, measured)],
        "peak": [float(v[..., -1].max()) for v in (original, measured)],
        "asymmetric": [int((v[..., -1] > 0).sum()) for v in (original, measured)],
    }


def summarize(samples):
    if len(samples) != len(cohort.FITS):
        raise ValueError("Expected a complete set of training blocks")
    data, original = zip(*samples, strict=True)
    v, traces = map(np.stack, zip(*(reference(rows) for rows in original), strict=True))
    measured = np.stack([rows["values"] for rows in data])
    changed = np.stack([rows["traces"] for rows in data]) != traces
    peaks = np.stack([rows["peak_state"] for rows in data])
    n = len(streaming.MAIN)
    groups = {"main": slice(n), "transfer": slice(n, len(archive.BODIES))}
    groups.update({b: j for j, b in enumerate(archive.BODIES)})
    groups.update({k: len(archive.BODIES) + j for j, k in enumerate(CONTROLS)})
    out = {k: compare(v[:, j], measured[:, j], changed[:, j]) for k, j in groups.items()}
    for j, k in enumerate(CONTROLS):
        out[k]["peak_state"] = float(peaks[:, j].max())
    return out


def summary():
    return {k: summarize([read(k, i) for i in cohort.FITS]) for k in CASES}


def results(study):
    from .tables import estimate, label, number, table

    def changes(items):
        return table(
            "Group|Usual arithmetic|By motor|Change [95% interval]|Mean absolute change|Failures before → after|Changed batches",
            (
                (
                    title,
                    number(v["original"], 6),
                    number(v["measured"], 6),
                    estimate(v["change"], 6),
                    f"{v['absolute']:.6g}",
                    " → ".join(map(str, v["failures"])),
                    f"{v['different']} / {v['batches']}",
                )
                for title, v in items
            ),
        )

    text = [
        "# Can arithmetic make identical motors behave differently?",
        "[Protocol and reproducer](numerics-design.md) · [Random input study](motor-noise.md) · [Overview](README.md)",
        "The same weights receive the same input schedule in both runs. Only the arrangement of rows in one FP32 matrix multiplication changes. Every visit lasts 20 seconds. Paired intervals resample twelve training blocks. They describe sensitivity to this calculation on these machines and starts.",
        "## Four motors with identical inputs",
        "Shared broadcasts one random value to all four quad motors. Zero removes that value. A split is any visit with unequal simultaneous commands at least once. Ranges give maximum minus minimum across motors. The mean pools all readings, the peak is the largest split over the entire experiment. State peak is the largest difference across motors for the same sensor and recurrent coordinate in the alternate calculation. Each pair shows usual arithmetic first and the motor-batched calculation second.",
        table(
            "Model|Input|Visits|Splits|Mean range|Peak range|State peak by motor",
            (
                (
                    label(k),
                    label(method),
                    r["visits"],
                    " → ".join(map(str, r["asymmetric"])),
                    *(" → ".join(f"{x:.7g}" for x in r[field]) for field in ("spread", "peak")),
                    f"{r['peak_state']:.7g}",
                )
                for k, rows in study.items()
                for method in CONTROLS
                for r in [rows[method]]
            ),
        ),
        "## Does the numerical change affect actual control?",
        "Change subtracts usual arithmetic from the calculation grouped by motor. Mean absolute change takes the absolute difference in reward inside each paired visit before averaging. A changed batch has at least one unequal command or reward in a group of eight visits on the same body, delay and training block. Failures count events across all visits.",
        "The seven main bodies, four additional bodies and individual body rows use ordinary random inputs. The last two rows repeat the symmetry controls on the quad. Those two rows do not enter either aggregate.",
    ]
    for k, rows in study.items():
        titles = {"main": "Main seven", "transfer": "Additional four", "shared": "Quad · shared", "zero": "Quad · zero"}
        text.extend(["### " + label(k), changes((titles.get(name, label(name)), v) for name, v in rows.items())])
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=cohort.FITS)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(set(keys)) != len(keys) for keys in (args.cases, args.fits)):
        parser.error("Use a positive job count and distinct cases and fits")
    with ProcessPoolExecutor(args.jobs) as pool:
        for i, k in product(args.fits, args.cases):
            collect(pool, k, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
