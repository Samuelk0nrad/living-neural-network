"""Check the frozen paired command study and print tables without loading network checkpoints."""

import argparse
import json
from itertools import product

import numpy as np

from . import choice, recovery_results, screen, trust
from . import command_study as study

OUTPUT = trust.FOLDER / "command-audit.md"
CONTROLS = ("motion_rmse", "motion_null_rmse", "reward_null_rmse", "random_regret", "zero_regret")
RATES = ("rank", "rank_nonzero", "rank_zero", "best_rate", "zero_rate")


def _pool(values, metric):
    """Pool equal-sized cells within a fit, taking the root only after averaging squared errors."""
    if metric.endswith("_rmse"):
        return np.sqrt(np.mean(values**2, axis=-1))
    return np.mean(values, axis=-1)


def validate(raw, cases, reference, fields, *, same_motion, inits=study.INITS, seed=study.seed):
    """Return one fit-by-cell array per metric, verifying controllers and shared outcomes."""
    cases = tuple(cases)
    settings = json.loads(json.dumps(study.settings(cases)))
    settings["inits"] = list(inits)
    if any(raw.get(k) != v for k, v in settings.items()) or [(r["case"], r["init"]) for r in raw["runs"]] != list(
        product(cases, inits)
    ):
        raise ValueError("Missing or unexpected study pairs or settings")
    source = {(row["case"], row["init"]): row for row in reference}
    arrays = {}
    for row in raw["runs"]:
        case, init = row["case"], row["init"]
        record = source[case, init]
        identity = {k: record[k] for k in fields if k in record}
        if {k: v for k, v in row.items() if k not in ("seed", "rows", "summary")} != identity:
            raise ValueError("Unexpected checkpoint")
        if row["seed"] != seed(init):
            raise ValueError("Unpaired generated worlds")
        values = np.asarray(row["rows"], dtype=float)
        if (
            values.shape != (len(study.CELLS), len(study.METRICS))
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Invalid command measurements")
        for key, column, total in zip(study.METRICS, values.T, row["summary"], strict=True):
            if key in RATES and np.any(column > 1):
                raise ValueError("Invalid rate")
            if key.endswith("regret") and np.any(column > 2):
                raise ValueError("Invalid measured regret")
            if not np.isclose(_pool(column, key), total, rtol=0, atol=1e-14):
                raise ValueError("Cell scores disagree with whole-fit means")
        arrays[case, init] = values
    data = {}
    for case in cases:
        rows = np.stack([arrays[case, init] for init in inits])
        data[case] = {key: rows[:, :, j] for j, key in enumerate(study.METRICS)}
        for key in CONTROLS:
            if (same_motion or key != "motion_rmse") and not np.array_equal(data[case][key], data[cases[0]][key]):
                raise ValueError("Unmatched physical outcomes or changed movement predictor")
            # All four views share the same motion and each coordinate pair shares rewards.
            values = data[case][key].reshape(-1, 4 if key.startswith("motion") else 2)
            if not np.allclose(values, values[:, :1], rtol=0, atol=1e-14):
                raise ValueError("Relabeling changed a shared control")
    return data


def summarize(raw):
    reference = json.loads(screen.SOURCE.read_text())["runs"]
    fields = ("case", "init", "source", "weights", "parameters")
    return validate(raw, trust.CASES, reference, fields, same_motion=True)


def scores(data, case, metric="menu_regret", **where):
    """Keep training pairs intact when conditioning on any combination of the five factors."""
    fields = {study.audit.GROUPS.index(k): v for k, v in where.items()}
    mask = [all(cell[j] == value for j, value in fields.items()) for cell in study.CELLS]
    if not any(mask):
        raise ValueError("Unknown group")
    return _pool(data[case][metric][:, mask], metric)


def _estimate(difference):
    mean, low, high = recovery_results.interval(difference)
    return f"{mean:+.6f} [{low:+.6f}, {high:+.6f}]"


def _estimators(data):
    menu = [
        "| Estimator | Regret | Change from Fixed 8 [95% interval] | Lower fits | Best chosen | Ranks correct | Gap RMSE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    pairs = [
        "| Estimator | Two nonzero | Cost | Against zero | Cost | Zero chosen |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in trust.CASES:
        name = choice.NAMES[case]
        avg = {key: scores(data, case, key).mean() for key in study.METRICS}
        change = scores(data, case) - scores(data, "fixed8")
        relative = f"{_estimate(change)} | {(change < 0).sum()}/6" if case != "fixed8" else "— | —"
        menu.append(
            f"| {name} | {avg['menu_regret']:.6f} | {relative} | {avg['best_rate']:.2%} | "
            f"{avg['rank']:.2%} | {avg['reward_rmse']:.6f} |"
        )
        pairs.append(
            f"| {name} | {avg['rank_nonzero']:.2%} | {avg['pair_regret']:.6f} | "
            f"{avg['rank_zero']:.2%} | {avg['pair_zero_regret']:.6f} | {avg['zero_rate']:.3%} |"
        )
    return "\n".join(menu), "\n".join(pairs)


def _conditions(data, groups):
    lines = [
        "| Fixed 8 | Motion / null | Reward gap / null | Ranks correct | Regret | Random | Zero |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, where in groups:
        avg = {key: scores(data, "fixed8", key, **where).mean() for key in study.METRICS}
        lines.append(
            f"| {label} | {avg['motion_rmse']:.5f} / {avg['motion_null_rmse']:.5f} | "
            f"{avg['reward_rmse']:.5f} / {avg['reward_null_rmse']:.5f} | {avg['rank']:.2%} | "
            f"{avg['menu_regret']:.5f} | {avg['random_regret']:.5f} | {avg['zero_regret']:.5f} |"
        )
    return "\n".join(lines)


def report(raw):
    data = summarize(raw)
    menu, pairs = _estimators(data)
    attention = scores(data, "attention") - scores(data, "local")
    history = _conditions(
        data,
        [
            ("All", {}),
            ("After 32 commands", {"prefix": 32}),
            ("After 128 commands", {"prefix": 128}),
            ("Uniform, immediate", {"history": "uniform", "delay_ms": 0}),
            ("Held, immediate", {"history": "held4", "delay_ms": 0}),
            ("Uniform, 40 ms", {"history": "uniform", "delay_ms": 40}),
            ("Held, 40 ms", {"history": "held4", "delay_ms": 40}),
        ],
    )
    goals = _conditions(
        data,
        [
            (f"{goal.capitalize()}, {coords}", {"goal": goal, "coordinates": coords})
            for goal, coords in product(study.audit.GOALS, study.audit.COORDINATES)
        ],
    )
    uniform, held = (scores(data, "fixed8", "motion_rmse", history=h) for h in study.audit.HISTORIES)
    original, centered = (scores(data, "fixed8", coordinates=c) for c in study.audit.COORDINATES)
    delayed = {"history": "held4", "delay_ms": 40}
    gap = scores(data, "fixed8", "reward_rmse", **delayed) - scores(data, "fixed8", "reward_null_rmse", **delayed)
    saved = 1 - scores(data, "fixed8").mean() / scores(data, "fixed8", "random_regret").mean()
    return f"""# Can the model tell which command will help?

**Fixed 8 avoids {saved:.1%} of the reward lost by random choice over 160 ms.**
Its main weakness here is predicting the size of a command's effect after
the motor has been held steady. Making goal error visible also helps every
estimator. Neither finding calls for a new controller.

The [protocol](command-audit-protocol.md) was locked at `3bb7973`.
Each frozen estimator saw the same 6,144 simulated states. Trying every
command on a copy gives the actual mean reward at 80 and 160 ms. Regret
is the difference between the best command and the one the model chose.
Lower is better. The four versions of each state share physical outcomes.

## Which estimator picked better commands?

{menu}

Attention 18 changed regret by **{_estimate(attention)}** against the
equally sized Feedforward 18 and improved {(attention < 0).sum()}/6 fits. Attention trained
on fixed goals had the lowest regret on these fixed targets. In the
[closed-loop trials](memory.md) it earned less than Fixed 8 at both motor
timings. Short forecasts alone cannot establish long-term control.

Each mean averages six paired fits. Intervals use the 2.5th and 97.5th
percentiles of all 46,656 ways to resample the six complete pairs with
replacement. They are descriptive and unadjusted for multiple comparisons.

## What changed when commands persisted?

Holding each past command for 320 ms raised motion error from
{uniform.mean():.5f} to {held.mean():.5f} in the aggregate, with increases in {(held > uniform).sum()}/6 fits.
All eight estimators share that motion predictor. Motion and reward
columns show root mean square error for effects relative to the zero
command, followed by the error from predicting no effect. We average
squared errors within each fit before taking its square root.

{history}

After held commands with 40 ms delay, Fixed 8's reward gap error exceeded
the no-effect error in {(gap > 0).sum()}/6 fits, even though it usually ranked pairs
correctly. Smaller true effects also reduced the cost of random choices.
The history pattern, delay and elapsed time each change the states visited.
The later snapshot cannot isolate a benefit from longer memory.

## How much does seeing the target help?

{goals}

Subtracting the target from positional readings lowered Fixed 8 regret
from {original.mean():.5f} to {centered.mean():.5f} on identical states, commands and rewards.
The direction held for every estimator in each fit. Reached targets came
from the first 31 completed commands. Independently sampled targets have
different reward gaps, so raw regret across target types mixes task
difficulty with how targets were sampled.

## Can the model distinguish acting from doing nothing?

Percentages measure correct ordering with half credit for ties. Cost is
the mean reward lost when choosing between just those two commands.
The final column counts zero choices on the complete 19 or 21 command menu.

{pairs}

**Next test.** At fixed training cost, vary how long simulated commands
persist. Check motion and reward effects with hidden goals under both
motor timings, then test closed-loop control on fresh mechanisms. These
new draws use familiar simulators and the planner normally replans after
80 ms. No model was trained or selected here.

## Reproduce

The [full precision scores](./data/command-audit.json) store one row per
128 menus in `cells` order, with columns in `metrics` order. The
[report](../../lab/continual/attention/command_results.py) checks checkpoint
identities against the [original fits](./data/memory.json), the full
schedule, shared controls and aggregate scores. Verify without weights.

```sh
.venv/bin/python -m lab.continual.attention.command_results --check
.venv/bin/python -m unittest lab.tests.test_attention_command_audit lab.tests.test_attention_command_results
```

To repeat the [audit](../../lab/continual/attention/command_study.py),
use the [same cached checkpoints](memory.md) and run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.command_study --jobs 5 --output research/round-7/data/command-audit.json
.venv/bin/python -m lab.continual.attention.command_results
```
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(study.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the command audit report")
    else:
        OUTPUT.write_text(content)
