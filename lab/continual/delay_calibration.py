"""Recalibrate six saved 80 ms mixed-delay models on selection visits only."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from ..worlds.base import DT
from . import (
    command_interval,
    demo,
    latency_selection,
    screen,
    selection,
    timing_check,
    transfer_check,
)
from .run import arguments, run

ARCHIVES = screen.ROOT / "latency-selection"
SOURCE = demo.FOLDER.with_name("round-6") / "data" / "latency-selection.json"
CONDITIONS = ("trials", "delayed")
TICKS = 4
CASES = {
    f"{scale}-{penalty}": (variant, penalty)
    for (scale, variant), penalty in product((("full", "full-slope"), ("half", "slope")), (0.001, 0.003, 0.01))
}
CURRENT = "full-0.001"
STRONGER = "full-0.01"
CONTROL = "Clean 100 ms"
FAST = "Clean 80 ms"


def configure(base, case):
    """Keep the slope estimator's own denominator fixed. Change only the ridge fit."""
    if case not in CASES:
        raise ValueError(f"Unknown calibration {case!r}")
    variant, penalty = CASES[case]
    net = selection.configure(base, variant)
    net.penalty = penalty
    return net


def reference(variant, ticks, init, source):
    """Require exactly one archived fit for the requested selection setting."""
    matches = [row for row in source["runs"] if (row["variant"], row["ticks"], row["init"]) == (variant, ticks, init)]
    if len(matches) != 1:
        raise ValueError("Missing or repeated selection fit")
    return matches[0]


def measure(init, case, archives=ARCHIVES):
    draws = latency_selection.seeds(init)
    base = demo.load(Path(archives) / f"ends-{TICKS}-{init}.npz", centered=True)
    model = configure(base, case)
    row = {"init": init, "variant": "ends", "ticks": TICKS, "updates": 8192}
    for key in CONDITIONS:
        samples = []
        for name, seed in product(screen.BODIES, draws):
            body = screen.body(name, seed)
            if key == "delayed":
                body = timing_check.Delay(body)
            scores = command_interval.visit(model, body, seed, TICKS, "budget")
            samples.append({"body": name, "seed": seed, **scores})
        row[key] = samples
    if case == CURRENT and row != reference("ends", TICKS, init, json.loads(SOURCE.read_text())):
        raise ValueError(f"Current calibration did not reproduce selection fit {init}")
    return {"case": case, **row}


def paired_runs(raw, source):
    """Align the controls and calibration runs by fit, body, condition and visit."""
    for data in (raw, source):
        if (
            tuple(data["bodies"]) != screen.BODIES
            or data["lives"] != selection.LIVES
            or data["duration"] != command_interval.DURATION
            or data["dt"] != DT
            or data["delay"] != timing_check.DELAY
            or data["calibration"] != transfer_check.CALIBRATION
        ):
            raise ValueError("Incompatible selection protocol")
    if raw["cases"] != {case: list(pair) for case, pair in CASES.items()}:
        raise ValueError("Unexpected calibration cases")
    expected = list(product(CASES, selection.INITS))
    if [(r["case"], r["init"]) for r in raw["runs"]] != expected:
        raise ValueError("Missing or repeated calibration fit")
    runs = {
        CONTROL: [reference("clean", 5, init, source) for init in selection.INITS],
        FAST: [reference("clean", 4, init, source) for init in selection.INITS],
        **{case: [] for case in CASES},
    }
    for row in raw["runs"]:
        case = row["case"]
        if row["variant"] != "ends" or row["ticks"] != TICKS:
            raise ValueError("Wrong checkpoint or command interval")
        if case == CURRENT:
            actual = {k: v for k, v in row.items() if k != "case"}
            if actual != reference("ends", TICKS, row["init"], source):
                raise ValueError("Current calibration differs from its selection record")
        runs[case].append(row)
    for rows in runs.values():
        for row in rows:
            pairs = list(product(screen.BODIES, latency_selection.seeds(row["init"])))
            for key in CONDITIONS:
                if [(t["body"], t["seed"]) for t in row[key]] != pairs:
                    raise ValueError("Unpaired calibration visits")
                if any(
                    t["decisions"] * row["ticks"] != command_interval.DURATION
                    or t["proposals"] != 5000
                    or not -1 <= t["mean"] <= 1
                    or t["crashes"] < 0
                    for t in row[key]
                ):
                    raise ValueError("Invalid budget or trial outcome")
    return runs


def report(raw, source):
    """Render scores and paired wins. A fit is one group of 28 visits."""
    runs = paired_runs(raw, source)
    lines = []
    bodies = {body: [body] for body in screen.BODIES}
    for key, label in zip(CONDITIONS, ("No added delay", "40 ms of motor delay"), strict=True):
        values = {case: np.asarray([[t["mean"] for t in row[key]] for row in rows]) for case, rows in runs.items()}
        lines.extend(
            [
                f"### {label}",
                "",
                "| Setting | Reward | Δ vs 100 ms | Fits | Visits | Δ vs current | Fits | Visits | Planar | Cart | Quad |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for case, rows in runs.items():
            fields = [case, f"{values[case].mean():+.4f}"]
            for control in (CONTROL, CURRENT):
                if case == control:
                    fields.extend(["—"] * 3)
                else:
                    diff = values[case] - values[control]
                    fits = diff.mean(axis=1)
                    fields.extend(
                        [
                            f"{diff.mean():+.4f}",
                            f"{(fits > 0).sum()}/{len(fits)}",
                            f"{(diff > 0).sum()}/{diff.size}",
                        ]
                    )
            for name in transfer_check.FAILURES:
                fields.append(str(sum(t["crashes"] for row in rows for t in row[key] if t["body"] == name)))
            lines.append("| " + " | ".join(fields) + " |")
        lines.append("")
        for i, body in enumerate(screen.BODIES):
            block = slice(i * selection.LIVES, (i + 1) * selection.LIVES)
            scores = values[STRONGER][:, block]
            bodies[body].append(f"{scores.mean():+.4f}")
            for control in (CONTROL, CURRENT):
                bodies[body].append(f"{(scores - values[control][:, block]).mean():+.4f}")
    lines.extend(
        [
            f"### {STRONGER} by body",
            "",
            "Each mean covers 24 visits. The two differences after each mean use the same delay.",
            "",
            "| Body | No delay | Δ vs 100 ms | Δ vs current | 40 ms | Δ vs 100 ms | Δ vs current |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    lines.extend("| " + " | ".join(fields) + " |" for fields in bodies.values())
    return "\n".join(lines).strip()


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--report-only", action="store_true", help="Check and summarize an existing output")
    args = parser.parse_args()
    if not 1 <= args.jobs <= 4:
        parser.error("Choose between one and four workers")
    if not args.report_only:
        jobs = [(i, case, args.archives) for case, i in product(CASES, selection.INITS)]
        run(
            args,
            jobs,
            measure,
            cases=CASES,
            bodies=screen.BODIES,
            lives=selection.LIVES,
            dt=DT,
            duration=command_interval.DURATION,
            delay=timing_check.DELAY,
            calibration=transfer_check.CALIBRATION,
        )
    print(report(json.loads(args.output.read_text()), json.loads(SOURCE.read_text())))
