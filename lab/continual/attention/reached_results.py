"""Verify common physical states and report changes on whole matched training groups."""

import argparse
import json

import numpy as np

from . import command_results, motion, motion_choice, trust
from . import command_study as command
from . import reached_study as study
from .reached import DRIVERS, HISTORIES, STEPS, audit

OUTPUT = trust.FOLDER / "reached-states.md"
NAMES = {
    "uniform": "Uniform",
    "held4": "Held",
    "random": "Random menu",
    **{k: k.removeprefix("long-").replace("-", " ").capitalize() for k in DRIVERS},
}
SHUFFLED = tuple("shuffle-" + k for k in DRIVERS)
PAIRS = (("Attention", *DRIVERS[:2]), ("Signed", *DRIVERS[2:]))


def _validate_cell(rows, live):
    fields = (*study.METRICS, *study.REPLAN) if live else study.METRICS
    paths = np.array([r[0] for r in rows], dtype=float)
    points = np.array([r[1:] for r in rows], dtype=float)
    if (
        paths.shape != (6, len(study.PATH))
        or points.shape != (6, len(DRIVERS), len(fields))
        or not np.isfinite(paths).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid history or observer scores")
    values = dict(zip(study.PATH, paths.T, strict=True))
    values.update(zip(fields, points.transpose(2, 0, 1), strict=True))
    if np.any(np.abs(paths[:, 0]) > 1) or np.any(paths[:, 1:] < 0) or np.any(paths[:, 1:] > [1, 4]):
        raise ValueError("Unbounded trajectory statistics")
    for k in command.METRICS:
        v = values[k]
        if np.any(v < 0) or (k in command_results.RATES and np.any(v > 1)) or (k.endswith("regret") and np.any(v > 2)):
            raise ValueError("Unbounded prediction metrics")
        if k in command_results.CONTROLS and k != "motion_rmse" and not np.all(v == v[:, :1]):
            raise ValueError("Observers did not receive identical alternatives")
    for k in ("first", "held", *study.REPLAN):
        if k in values and np.any(np.abs(values[k]) > 1):
            raise ValueError("Unbounded branch reward")
    best = values["held"] + values["menu_regret"]
    if not np.allclose(best, best[:, :1], rtol=0, atol=1e-14):
        raise ValueError("Different best command rewards for an identical menu")
    if live and np.any(np.abs(2 * values["replan2"] - values["first"]) > 1 + 1e-14):
        raise ValueError("Invalid second outcome")
    return values


def summarize(raw):
    expected = json.loads(json.dumps(study.settings()))
    if any(raw.get(k) != v for k, v in expected.items()):
        raise ValueError("Mismatched command audit settings")
    for row, init in zip(raw["runs"], command.INITS, strict=True):
        if (
            row["init"] != init
            or row["seed"] != command.seed(init)
            or row["sha256"] != study.checkpoints(init)
            or len(row["rows"]) != len(study.CELLS)
        ):
            raise ValueError("Missing or unexpected saved checkpoint or trajectory")
    data = {}
    for i, key in enumerate(study.CELLS):
        data[key] = _validate_cell([r["rows"][i] for r in raw["runs"]], key[0] in DRIVERS)
    for src in HISTORIES[:3]:
        for prefix in audit.PREFIXES:
            for metric in ("power", "change"):
                if not np.array_equal(data[src, 0, prefix][metric], data[src, 40, prefix][metric]):
                    raise ValueError("Forced requests changed with delay")
    for owner, replay in zip(DRIVERS, SHUFFLED, strict=True):
        for delay in audit.DELAYS:
            if not np.allclose(data[owner, delay, 32]["power"], data[replay, delay, 32]["power"], rtol=0, atol=1e-14):
                raise ValueError("Reordering altered command power over the first block")
    return data


def scores(data, sources, metric, observer=None, *, delay=None, prefix=None):
    """Keep every training fit intact. Pool only across the specified equal-sized cells."""
    cells = [
        row[metric]
        for (src, timing, t), row in data.items()
        if src in sources and (delay is None or timing == delay) and (prefix is None or t == prefix)
    ]
    if not cells or (observer is None) != (metric in study.PATH):
        raise ValueError("Specify a valid group and an observer only for a branch metric")
    values = np.stack(cells, axis=1)
    if observer is not None:
        values = values[..., DRIVERS.index(observer)]
    return command_results._pool(values, metric)


def change(data, mode, sources, metric, **filters):
    _, short, long = PAIRS[mode]
    return scores(data, sources, metric, long, **filters) - scores(data, sources, metric, short, **filters)


def _paired(values, *, lower=False):
    wins = (values < 0) if lower else (values > 0)
    return f"{values.mean():+.5f} ({wins.sum()}/6)"


def _visits(data):
    lines = [
        "| Path | Reward 0 ms | Reward 40 ms | Power | Squared change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    groups = [(label, (k,)) for k, label in NAMES.items()] + [("Requests shuffled", SHUFFLED)]
    for name, sources in groups:
        fields = [name]
        for d in audit.DELAYS:
            fields.append(f"{scores(data, sources, 'mean', delay=d, prefix=STEPS).mean():+.4f}")
        for metric in ("power", "change"):
            fields.append(f"{scores(data, sources, metric).mean():.4f}")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _sources(data):
    lines = [
        "| History | Timing | Random cost | Attention 8 | Change at 32 | Signed 8 | Change at 32 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    groups = [(label, (k,)) for k, label in NAMES.items()]
    groups += [("All drivers", DRIVERS), ("Requests shuffled", SHUFFLED)]
    for label, sources in groups:
        for delay in audit.DELAYS:
            cost = scores(data, sources, "random_regret", DRIVERS[0], delay=delay).mean()
            fields = [label, f"{delay} ms", f"{cost:.5f}"]
            for i, (_, short, _) in enumerate(PAIRS):
                fields.append(f"{scores(data, sources, 'menu_regret', short, delay=delay).mean():.5f}")
                fields.append(_paired(change(data, i, sources, "menu_regret", delay=delay), lower=True))
            lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _handoff(data):
    lines = [
        "| Model | Timing | First 80 ms | Hold 160 ms | Replan 160 ms | Replan 800 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (name, _, _) in enumerate(PAIRS):
        for d in audit.DELAYS:
            fields = [name, f"{d} ms"]
            for metric in ("first", "held", "replan2", "replan10"):
                fields.append(_paired(change(data, i, DRIVERS, metric, delay=d)))
            lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _accuracy(data):
    lines = [
        "| Observer | Timing | Rank | Motion / null RMSE | Reward gap / null RMSE | Regret |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in DRIVERS:
        for d in audit.DELAYS:
            values = {k: scores(data, DRIVERS, k, case, delay=d).mean() for k in study.METRICS}
            lines.append(
                f"| {NAMES[case]} | {d} ms | {values['rank']:.2%} | "
                f"{values['motion_rmse']:.5f} / {values['motion_null_rmse']:.5f} | "
                f"{values['reward_rmse']:.5f} / {values['reward_null_rmse']:.5f} | {values['menu_regret']:.5f} |"
            )
    return "\n".join(lines)


def _control(data):
    previous = motion_choice.summarize(json.loads(motion.SOURCE.read_text()))[0]
    lines = [
        "| Model | Motor delay | Generated worlds, 10.24 s | Seven bodies, 20 s |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, short, long in PAIRS:
        for delay, key in zip(audit.DELAYS, ("main", "delayed"), strict=True):
            low, high = [scores(data, [case], "mean", delay=delay, prefix=STEPS) for case in (short, long)]
            difference = previous[long][key] - previous[short][key]
            lines.append(f"| {label} | {delay} ms | {_paired(high - low)} | {_paired(difference)} |")
    return "\n".join(lines)


def report(raw):
    data = summarize(raw)
    wins = sum(
        change(data, mode, (source,), "menu_regret", delay=d).mean() < 0
        for source in DRIVERS
        for d in audit.DELAYS
        for mode in range(len(PAIRS))
    )
    return f"""# Does longer history still help on states reached by the controller?

**Yes, on these generated worlds.** Reading 32 movements instead of eight
improved sustained reward for both models in all six fits, with immediate
and delayed motors. The same models lost reward in all six fits on the
seven evaluation bodies. Neither using controller-generated histories
nor handing control back after 80 ms reproduced that reversal here.

## What changed when each model drove?

The [protocol](reached-protocol.md) was locked at `2df198c`. Both columns
give the change in mean reward from eight to 32 observations. **Higher
is better.** Parentheses count improvements in six paired training fits.
The [seven-body results](motion.md) come from earlier saved visits.
All new simulations use only the four familiar training families.

{_control(data)}

Each fit uses 32 starts with hidden, independently sampled goals. Share
starts, targets, menus and wiring across all policies and both delays.
An actual 40 ms motor delay keeps the previous request active for half
the first interval after each change. The controller gets no delay flag.
The next table gives absolute 128-command reward. Power is the mean
squared request. Change is the mean squared difference between successive
requests. Both use the last 32 commands at each checkpoint, averaged over
the two checkpoints and both timings.

{_visits(data)}

## Did a different command help on the same history?

After 32 and 128 real commands, all four observers ranked the same 19
or 21 alternatives. Each branch inherited the full physical state,
including the pending request. **Regret** is the reward lost against
the best choice if held for 160 ms. Random cost is the expected regret
for a uniform choice from the menu. It measures the available reward
spread. For this table **lower is better**. Changes subtract the eight
observation model from its matched 32 observation model.

{_sources(data)}

All drivers gives each of the four controller paths equal weight.
The mean advantage held for {wins}/16 combinations of observer type, driver
and delay, although some individual fits lost. Uniform and Held reproduce
a subset of the [earlier audit](motion-command.md). Random menu uses the
same proposal distribution as the controller paths. Shuffling replays
each driver's requested vectors in a different order within commands
1–32 and 33–128. This preserves the complete set of past actions at
both checkpoints, while changing the states reached.

## Does the choice still help if the next command changes?

On the four controller paths, try the chosen command once, then let the
same frozen Original controller replan using the actual branch feedback
and matched menus. Report mean reward differences over the indicated
duration, including the first 80 ms. The held column uses the first
request twice. **Higher is better.**

{_handoff(data)}

At 800 ms all four mean differences still favor a longer history.
A common continuation policy isolates the initial choice under that
policy. A different continuation could favor different initial actions.

## How accurate were the forecasts?

On the same controller paths, errors measure command effects relative
to zero drive. Null predicts no effect. We pool squared errors within
each fit before taking its square root, then average the six fits.
Ranking counts all command pairs with half credit for ties.

{_accuracy(data)}

## What remains unexplained?

The models handle the histories they create in these worlds. The
other study also changes the mechanisms, sensors, reward functions,
duration and failure resets. This experiment cannot isolate those
differences. It reuses development fits and simulation seeds. The
same physical prefix can appear in several comparisons.

**Next test.** Repeat the same four-observer comparison on the seven
evaluation bodies. First compare reward at the same 10.24 s duration,
then at 20 s. Record resets and preserve all pending motor requests in
every fork. If a body loses the short advantage before a reset, compare
motion and reward errors separately on its visited histories.

## Reproduce

The [saved data](./data/reached-states.json) have one row per `cells`
entry. Each row begins with `paths`, followed by one `metrics` vector
per model in `drivers` order. Only live histories append `live_extra`.
The [report](../../lab/continual/attention/reached_results.py) checks all
checkpoint hashes, matched branch controls and request statistics.

```sh
.venv/bin/python -m lab.continual.attention.reached_results --check
.venv/bin/python -m unittest lab.tests.test_attention_reached
```

The [evaluation](../../lab/continual/attention/reached_study.py) uses the
[matched simulator forks](../../lab/continual/attention/reached.py) and
the existing files in `lab/.cache/r7/motion`. Run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.reached_study --jobs 3 --output research/round-7/data/reached-states.json
.venv/bin/python -m lab.continual.attention.reached_results
```
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(study.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the reached-state report")
    else:
        OUTPUT.write_text(content)
