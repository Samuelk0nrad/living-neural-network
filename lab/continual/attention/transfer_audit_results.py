"""Reconstruct the paired transfer audit and separate movement and readout contributions."""

import argparse
import json

import numpy as np

from .. import latency_selection, screen, selection, transfer_results
from . import reached_study, trust
from . import transfer_audit_study as study
from .transfer_audit import CHECKS, DRIVERS, METRICS, PRIMARY, SHARED

OUTPUT = trust.FOLDER / "transfer-audit.md"
NAMES = {k: k.removeprefix("long-").replace("-", " ").capitalize() for k in DRIVERS}
PAIRS = (("Attention", *DRIVERS[:2]), ("Signed", *DRIVERS[2:]))
VISITS = study.settings()["visits"]


def _validate(data):
    for key in ("flat", "recent_failure", "branch_failure", "eligible", "failure10"):
        rates = data[key]
        if np.any((rates < 0) | (rates > 1) | ((4 * rates) % 1 != 0)):
            raise ValueError("Invalid flag count")
    flags = np.stack([data[k] for k in ("flat", "recent_failure", "branch_failure")])
    if np.any(flags.max(0) + data["eligible"] > 1) or np.any(flags.sum(0) + data["eligible"] < 1):
        raise ValueError("Incorrect sensitivity subset")
    if np.any(data["eligible_regret"] > data["menu_regret"] + 1e-14):
        raise ValueError("Subset regret exceeds the full cost")
    for key in (*SHARED, *METRICS, *VISITS):
        x = data[key]
        if key in ("held", "first", "replan2", "replan10", "mean128", "mean250"):
            if np.any(np.abs(x) > 1 + 1e-14):
                raise ValueError("Reward out of range")
        elif np.any(x < 0):
            raise ValueError("Negative error or frequency")
        elif key in ("rank", "endpoint_rank") and np.any(x > 1):
            raise ValueError("Invalid rank")
        elif key in (
            "menu_regret",
            "cross",
            "endpoint",
            "proxy",
            "proxy_random",
            "random_regret",
            "zero_regret",
        ) and np.any(x > 2 + 1e-14):
            raise ValueError("Invalid regret")
    best = data["held"] + data["menu_regret"]
    if not np.allclose(best, best[..., :1], rtol=0, atol=1e-14):
        raise ValueError("Observers disagree on measured best")
    if np.any(data["failures128"] % 1 != 0) or np.any(data["failures128"] > data["failures250"]):
        raise ValueError("Invalid failure counts")


def summarize(raw):
    """Axes are fit, body, driver, delay, checkpoint and observer. Visits have starts instead of checkpoints."""
    config = json.loads(json.dumps(study.settings()))
    if any(raw.get(k) != v for k, v in config.items()):
        raise ValueError("Unexpected transfer audit schedule")
    identities = {i: reached_study.checkpoints(i) for i in config["inits"]}
    visits, shared, observer = [], [], []
    for record, (init, body) in zip(raw["runs"], study.JOBS, strict=True):
        if record["init"] != init or record["body"] != body or record["sha256"] != identities[init]:
            raise ValueError("Changed model or body assignment")
        for (driver, delay), row in zip(study.GROUPS, record["rows"], strict=True):
            paths, physical, predictions = row
            for path, seed in zip(paths, latency_selection.seeds(init), strict=True):
                prior = study.reference()[init, body, driver, delay, seed]
                if path[2:] != [prior["mean"], prior["crashes"]]:
                    raise ValueError("An archived control visit changed")
            visits.append(paths)
            shared.append(physical)
            observer.append(predictions)
    common = len(identities), len(screen.BODIES), len(DRIVERS), len(study.DELAYS)
    data = {}
    for rows, axes, fields in (
        (visits, (selection.LIVES,), VISITS),
        (shared, (len(CHECKS),), SHARED),
        (observer, (len(CHECKS), len(DRIVERS)), METRICS),
    ):
        array = np.asarray(rows, dtype=float)
        if array.shape != (np.prod(common), *axes, len(fields)) or not np.isfinite(array).all():
            raise ValueError("Missing or invalid transfer audit cells")
        data.update(zip(fields, np.moveaxis(array.reshape(*common, *axes, len(fields)), -1, 0), strict=True))
    _validate(data)
    return data


def samples(data, field, observer=None, *, body=None, source=None, delay=None, prefixes=PRIMARY):
    if (observer is None) != (field not in METRICS):
        raise ValueError("Specify an observer only for a forecast measure")
    x = data[field] if observer is None else data[field][..., DRIVERS.index(observer)]
    for axis, key, index in ((1, body, screen.BODIES), (2, source, DRIVERS), (3, delay, study.DELAYS)):
        if key is not None:
            x = x.take([index.index(key)], axis=axis)
    if field not in VISITS:
        x = x.take([CHECKS.index(t) for t in prefixes], axis=4)
    return x.reshape(len(x), -1)


def scores(data, field, observer=None, **where):
    x = samples(data, field, observer, **where).mean(1)
    return np.sqrt(x) if field.endswith("_mse") else x


def components(data, pair, **where):
    """Symmetric motion/readout contrasts, keeping the complete six paired fits."""
    _, s, l = PAIRS[pair]
    ss, ll = (scores(data, "menu_regret", k, **where) for k in (s, l))
    sl, ls = (scores(data, "cross", k, **where) for k in (s, l))
    return ll - ss, ((ls - ss) + (ll - sl)) / 2, ((sl - ss) + (ll - ls)) / 2


def difference(data, pair, field, **where):
    _, s, l = PAIRS[pair]
    if field in VISITS:
        short, long = [scores(data, field, source=k, **where) for k in (s, l)]
    else:
        short, long = [scores(data, field, k, **where) for k in (s, l)]
    return long - short


def _paired(values, lower=False):
    wins = (values < 0) if lower else (values > 0)
    return f"{values.mean():+.5f} ({wins.sum()}/{len(values)})"


def _duration(data):
    lines = [
        "| Model | Delay | Reward, 10.24 s | Reward, 20 s | Failures, 10.24 s | Failures, 20 s |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (name, s, l) in enumerate(PAIRS):
        for d in study.DELAYS:
            row = [name, f"{d} ms"]
            for key in ("mean128", "mean250"):
                row.append(_paired(difference(data, i, key, delay=d)))
            for key in ("failures128", "failures250"):
                row.append(" / ".join(str(int(samples(data, key, source=k, delay=d).sum())) for k in (s, l)))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _effects(data):
    lines = [
        "| Model | Delay | Native regret | Motion part | Readout part | Eligible regret | Proxy regret |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (name, _, _) in enumerate(PAIRS):
        for d in study.DELAYS:
            row = [name, f"{d} ms", *[_paired(v, True) for v in components(data, i, delay=d)]]
            fraction = scores(data, "eligible", delay=d)
            cost = difference(data, i, "eligible_regret", delay=d)
            row.append(_paired(cost[fraction > 0] / fraction[fraction > 0], True))
            row.append(_paired(difference(data, i, "proxy", delay=d), True))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _accuracy(data):
    lines = [
        "| Model | Delay | Motion / null RMSE | Gap / null RMSE | Rank / measured | Regret / measured | Proxy / random |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in DRIVERS:
        for d in study.DELAYS:
            row = [NAMES[k], f"{d} ms"]
            for first, second in (
                ("motion_mse", "motion_null_mse"),
                ("reward_mse", "reward_null_mse"),
                ("rank", "endpoint_rank"),
                ("menu_regret", "endpoint"),
                ("proxy", "proxy_random"),
            ):
                fmt = ".2%" if first == "rank" else ".5f"
                row.append(
                    " / ".join(
                        format(scores(data, key, k if key in METRICS else None, delay=d).mean(), fmt)
                        for key in (first, second)
                    )
                )
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _body(data):
    lines = [
        "| Body | Delay | Attention, regret / motion / readout | Signed, regret / motion / readout | Random cost |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for body in screen.BODIES:
        for d in study.DELAYS:
            row = [transfer_results.NAMES[body], f"{d} ms"]
            for i in range(len(PAIRS)):
                row.append(" / ".join(f"{v.mean():+.5f}" for v in components(data, i, body=body, delay=d)))
            row.append(f"{scores(data, 'random_regret', body=body, delay=d).mean():.5f}")
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _mechanisms(data):
    lines = [
        "| Body | Attention, 20 s reward | Signed, 20 s reward | Motion error | Proxy regret | Native rank |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for body in screen.BODIES:
        row = [transfer_results.NAMES[body]]
        for i in range(len(PAIRS)):
            row.append(
                " / ".join(f"{difference(data, i, 'mean250', body=body, delay=d).mean():+.4f}" for d in study.DELAYS)
            )
        for key in ("motion_mse", "proxy", "rank"):
            fmt = "+.2%" if key == "rank" else "+.5f"
            row.append(" / ".join(format(difference(data, i, key, body=body).mean(), fmt) for i in range(len(PAIRS))))
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _continuation(data):
    lines = [
        "| Model | Delay | First 80 ms | Hold 160 ms | Replan 160 ms | Replan 800 ms | Failure chance, 800 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, (name, _, _) in enumerate(PAIRS):
        for d in study.DELAYS:
            row = [name, f"{d} ms"]
            for metric in ("first", "held", "replan2", "replan10", "failure10"):
                row.append(_paired(difference(data, i, metric, delay=d), lower=metric == "failure10"))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _sources(data):
    lines = [
        "| History | Attention, 0 ms | Attention, 40 ms | Signed, 0 ms | Signed, 40 ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    groups = [(NAMES[k], {"source": k}) for k in DRIVERS]
    groups += [(f"All after {t}", {"prefixes": (t,)}) for t in (9, 223)]
    for label, kwargs in groups:
        fields = [label]
        for i in range(len(PAIRS)):
            for d in study.DELAYS:
                fields.append(_paired(difference(data, i, "menu_regret", delay=d, **kwargs), True))
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _sensitivity(data):
    lines = [
        "| Delay | Menus | Flat | Recent failure | Branch failure | Eligible |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in study.DELAYS:
        fields = [f"{d} ms", str(samples(data, "flat", delay=d).size * selection.LIVES)]
        for flag in ("flat", "recent_failure", "branch_failure", "eligible"):
            fields.append(str(int(samples(data, flag, delay=d).sum() * selection.LIVES)))
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def report(raw):
    data = summarize(raw)
    remaining = [
        np.mean([difference(data, i, "mean250", body=b) for b in screen.BODIES if b != "rover"])
        for i in range(len(PAIRS))
    ]
    return f"""# Why does longer history lose reward on the seven evaluation bodies?

**Better predictions of movement did not reliably identify the commands
that earn more reward.** More history reduced average motion error and
regret on known distance objectives in every fit at both timings for
both model types. Yet accuracy ranking commands by the body's actual
reward fell in all four comparisons. The rover lost the most reward and
was also an exception to the improvement in motion prediction.

The [protocol](transfer-audit-protocol.md) was locked at `e9c8fb5`.
All 1,344 visits reproduced the [saved scores and failure counts](./data/motion.json)
exactly. Compare the same [long-visit models](motion.md) reading 32
past movements versus eight, keeping their reward window at eight.
Each figure averages six paired fits. Counts in parentheses show how
many fits improved. These are reused development starts, with no new
selection or training.

## Did the longer test cause the reversal?

Reward columns give the change in mean reward. Higher is better.
Failure columns count events over all visits, eight-history model first
and 32-history model second. The shorter duration matches the
[generated-world test](reached-states.md).

{_duration(data)}

The loss is already present at 10.24 s. The longer models recorded
fewer total failures in each comparison. A simple increase in crash
count cannot account for their lower reward.

## Which bodies account for the difference?

Reward changes show **0 ms / 40 ms**. The final three columns show
**attention / signed** changes pooled over both timings. A lower
motion error or proxy regret is better. A higher rank percentage is
better. Rank changes are percentage-point differences.

{_mechanisms(data)}

The rover exposes only two offset readings and hides its heading. Its
motion error and proxy regret worsened at both timings. On the tracker,
motion error fell but native ranking got worse. The cart and pole gained
reward at both timings. Even setting the rover aside after seeing these
results, mean 20 s reward over the other six bodies changed by
{remaining[0]:+.4f} for attention and {remaining[1]:+.4f} for signed weighting.

## Which part of the prediction changed?

After 32 and 128 real commands, all four observers ranked the same menu
from the driver's complete history. Every command was tried twice on its
own copy of the physical state, including any pending motor request.
Regret is the loss against the best choice over 160 ms. **Negative
changes in regret are improvements.**

Swap the two models' predicted readings offline. The motion part is the
change in regret from substituting longer-history motion, averaged over
the two readouts. The readout part does the reverse. Their sum recovers
the native change. The two components trained together and may interact.

{_effects(data)}

The movement and readout changes have mixed signs. Absolute changes in
short-term regret are small relative to the 20 s reward losses. The
proxy scores use the known distance formula described below. They
measure the usefulness of motion predictions for a different objective.

Eligible regret uses only menus with a reward difference, no fall or
crash in the preceding 32 commands and none in any measured branch.
Pool these menus within each fit before averaging fits. Flags may overlap.

{_sensitivity(data)}

## What if sensor movement were known?

Rank and regret compare the normal forecast with the result of supplying
the **measured** endpoints to that model's readout offline. Endpoints
cannot fully represent a reward averaged over four ticks or a hidden
reset. This check is neither a usable policy nor an upper bound.

The proxy replaces the entire readout offline with four known distance
scores on pairs of visible wires. Apply each score to predicted and
measured endpoints. Compare its regret with random choice on those
same objectives. These wires can have little connection with the native
goal. Neither the actual endpoints nor proxy scores entered the live
controller. Motion and reward gap errors compare effects relative to zero
drive, alongside a null prediction of no effect.

{_accuracy(data)}

Using measured readings improved average rank for each model and
timing. The longer model's readout also gave slightly lower mean regret
than the shorter one with these measurements. That weakens a simple
explanation in which the longer model only learned a worse readout.
Every model's reward gap error exceeded the no-effect error despite
ranking more than half of all pairs correctly.

## Where did command choices change?

The three numbers for each method are the change in native regret and
its motion and readout contributions, respectively. Random cost is the
regret from uniform choice among proposals.

{_body(data)}

The delayed reaching arm and the rover show higher regret mainly when
substituting longer-history motion forecasts. On the cart and pole that
substitution helps. These averages allow different effects across bodies
to cancel. They cannot establish a single cause of the transfer loss.

The first four rows below condition on which controller generated the
history. The last two change the checkpoint and pool all drivers.
These checks use 21 proposals, versus 19 at the main checkpoints.
Only nine commands are available at the first check.

{_sources(data)}

## Does releasing the command after 80 ms change the answer?

Every observer's preferred command runs once, followed by the same
frozen Original controller replanning from the actual branch feedback.
Reward differences include the first command. Higher is better for
reward. The last column changes the fraction of continuations with a
failure, where lower is better. The hold column repeats the initial
command for a second interval.

{_continuation(data)}

The small 800 ms changes have inconsistent signs across fits. Giving
the Original controller responsibility for later decisions tests the
first choice under one continuation. It does not measure how errors
accumulate under the longer model's own subsequent decisions.

**Next test.** At the same example and update budget, vary hidden
orientation and turning dynamics across generated worlds. Independently
vary whether reward is measured at the endpoint or averaged over physics
ticks. Compare the four combinations using the same anonymous signals
and no body-specific rules. Check short command rankings alongside
full visits. These data cannot tell which intervention will help.

## Reproduce

The [data](./data/transfer-audit.json) group fits by body. Each entry
in `groups` order contains the individual visits, then shared scores and
observer scores by checkpoint. Each checkpoint averages four starts.
Columns are defined by `visits`, `shared` and `metrics`. Error columns
store squared errors. Take their root after pooling within a fit.
The [report](../../lab/continual/attention/transfer_audit_results.py)
checks visit identities, branch consistency and failure flags.

```sh
.venv/bin/python -m lab.continual.attention.transfer_audit_results --check
.venv/bin/python -m unittest lab.tests.test_attention_transfer_audit
```

The [runner](../../lab/continual/attention/transfer_audit_study.py) uses the
[matched copies](../../lab/continual/attention/transfer_audit.py) and the
frozen files in `lab/.cache/r7/motion`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.transfer_audit_study --jobs 4 --output research/round-7/data/transfer-audit.json
.venv/bin/python -m lab.continual.attention.transfer_audit_results
```
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(study.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the transfer audit report")
    else:
        OUTPUT.write_text(content)
