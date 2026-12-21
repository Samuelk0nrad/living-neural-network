"""Verify paired command effects and summarize the joint motion models without running a policy."""

import argparse
import json

import numpy as np

from . import command_results, motion, motion_choice, trust
from . import command_study as study
from . import motion_command as run
from .command_results import scores
from .motion_choice import NAMES

OUTPUT = trust.FOLDER / "motion-command.md"


def summarize(raw):
    """Reconstruct every comparison and require bit-identical original scores and controls."""
    reference = [meta for _, _, meta in run.jobs()]
    data = command_results.validate(raw, motion.CASES, reference, run.FIELDS, same_motion=False)
    prior = command_results.summarize(json.loads(study.SOURCE.read_text()))
    for metric in study.METRICS:
        if not np.array_equal(data["original"][metric], prior["fixed8"][metric]):
            raise ValueError("Original differs from Fixed 8 on a command audit cell")
    return data


def _performance(data):
    lines = [
        "| Model | Motion RMSE | Gap RMSE | Ranks correct | Regret |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in motion.CASES:
        fields = [NAMES[name]]
        for key in ("motion_rmse", "reward_rmse", "rank", "menu_regret"):
            fmt = ".2%" if key == "rank" else ".5f"
            fields.append(
                " / ".join(format(scores(data, name, key, history=h).mean(), fmt) for h in study.audit.HISTORIES)
            )
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _longer(data):
    """Compare more history on identical visits, including the independent control outcome."""
    control = motion_choice.summarize(json.loads(motion.SOURCE.read_text()))[0]
    lines = [
        "| Longer history | Regret, independent | Regret, held | Control, 0 ms | Control, 40 ms |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("attention", "signed"):
        short, long = [f"long-{mode}-{h}" for h in (8, 32)]
        fields = [mode.capitalize()]
        for history in study.audit.HISTORIES:
            diff = scores(data, long, history=history) - scores(data, short, history=history)
            fields.append(f"{diff.mean():+.6f} ({(diff < 0).sum()}/6)")
        for metric in ("main", "delayed"):
            diff = control[long][metric] - control[short][metric]
            fields.append(f"{diff.mean():+.5f} ({(diff > 0).sum()}/6)")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _contrasts(data):
    """Hold input data, model size and normalization fixed wherever the design permits."""
    lines = [
        "| Model | Compared with | Motion RMSE | Regret | Regret, 0 ms | Regret, 40 ms |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name, ref in motion_choice.CONTRASTS:
        fields = [NAMES[name], NAMES[ref]]
        for metric, where in (
            ("motion_rmse", {}),
            ("menu_regret", {}),
            ("menu_regret", {"delay_ms": 0}),
            ("menu_regret", {"delay_ms": 40}),
        ):
            a, b = [scores(data, case, metric, history="held4", **where) for case in (name, ref)]
            change = a - b
            fields.append(f"{change.mean():+.6f} ({(change < 0).sum()}/6)")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def _zero(data):
    """Check the distinction between absolute calibration and choosing a direction under lag."""
    lines = [
        "| Model | Gap RMSE | Correct vs zero | Cost vs zero | Hidden regret | Centered regret |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in motion.CASES:
        fields = [NAMES[case]]
        for key, where in (
            ("reward_rmse", {}),
            ("rank_zero", {}),
            ("pair_zero_regret", {}),
            ("menu_regret", {"coordinates": "original"}),
            ("menu_regret", {"coordinates": "centered"}),
        ):
            avg = scores(data, case, key, history="held4", delay_ms=40, **where).mean()
            fields.append(f"{avg:.2%}" if key == "rank_zero" else f"{avg:.6f}")
        lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def report(raw):
    data = summarize(raw)
    uniform, held = study.audit.HISTORIES
    effects = []
    for mode in ("attention", "signed"):
        short, long = [f"long-{mode}-{h}" for h in (8, 32)]
        change = data[long]["menu_regret"] - data[short]["menu_regret"]
        effects.append(
            (
                1 - scores(data, long, history=held).mean() / scores(data, short, history=held).mean(),
                int((change.mean(0) < 0).sum()),
            )
        )
    uniform_regret, held_regret = (
        scores(data, "signed", history=h).mean() / scores(data, "original", history=h).mean() - 1
        for h in (uniform, held)
    )
    delayed = {"history": held, "delay_ms": 40}
    null = scores(data, "original", "reward_null_rmse", **delayed).mean()
    below_null = sum(scores(data, case, "reward_rmse", **delayed).mean() < null for case in motion.CASES)
    return f"""# Does better prediction translate to better control?

**Longer motion history improved short-term choices in every fit and
reduced closed-loop reward in every fit.** After a motor command had been
held steady, moving from eight to 32 observations cut the average reward
lost to a poor choice by {effects[0][0]:.1%} for attention and {effects[1][0]:.1%} for signed weighting.
Keep the [motion study's selection decision](motion.md).

## Does a longer history carry over to control?

On identical training visits of 128 commands, compare reading 32 past
movements with reading eight. The reward estimator still uses eight
outcomes. **Less regret** is better in this audit. **More reward** is
better in the separate [closed-loop visits](motion.md) across seven bodies.
Parentheses count improvements out of six paired training seeds.

{_longer(data)}

The reduction in mean regret held in **{effects[0][1]}/32 conditions** for attention
and **{effects[1][1]}/32** for signed weighting. Those conditions combine two
history patterns, motor delays, elapsed times, target sources and ways
to display the target. Each condition averages the same six fits.

## What did each model predict?

The small signed model changed regret relative to the original by
{uniform_regret:+.1%} after independent commands and {held_regret:+.1%} after repeated commands.
Each entry below gives **independent / held** history. Independent commands
change every 80 ms. Held histories repeat each draw for 320 ms. This
changes the states visited. Each proposed command is tried for 160 ms
in both cases. The previous request may continue for the first 40 ms.
The [same 6,144 simulated states](command-audit-protocol.md) and menus
were reused across all predictors. Every score for the original matched
[Fixed 8](command-audit.md) in all 192 cells.

Motion and reward gap errors compare predicted effects with measured
effects relative to zero drive. We pool squared errors within each fit,
take the square root, then average the six fits. Rank accuracy covers all pairs.
Regret is the reward lost against the best command in the same menu.
Lower error and regret are better.

{_performance(data)}

## What helped with held commands?

Each row subtracts the second model from the first on held histories.
Negative means less error or regret. Parentheses count fits with a
reduction. Long visits contain 128 training commands instead of 32,
which reduces the number of simulated worlds at the same training budget.

{_contrasts(data)}

## What happens with both held commands and a 40 ms motor delay?

Predicting no reward difference gives a gap error of **{null:.6f}**.
{below_null} of {len(motion.CASES)} models beat that mean. Correct ordering can still be useful
when the estimated size of an effect is wrong. The first pair of choice
columns compares each command with zero. The final two give full-menu
regret with the goal hidden or subtracted from the position readings.
Both use the same physical outcomes.

{_zero(data)}

The [original audit](command-audit.md) exposed this condition before
this extension. These are exploratory reuses of training families and
development fits. Each fit gets one simulation seed. The two command
histories and four goal views are paired observations. This evaluation
does not test recovery, crashes, or sustained control after replanning.

**Next test.** Repeat the menu audit on states visited by both controllers
on the seven test bodies. At each state, give the two models the same
history and score every command from a private copy. First check whether
the 160 ms advantage survives. Then compare a single 80 ms command followed
by the same continuation policy for both models. This separates mistakes
on the states actually visited from the cost of a short planning horizon.

## Reproduce

The [scores](./data/motion-command.json) follow the same `cells` and
`metrics` order as the [command audit](./data/command-audit.json).
The [validator](../../lab/continual/attention/motion_command_results.py)
checks all 66 identities against the [training records](./data/motion.json),
all shared physical controls and the original scores. Verify from saved data.

```sh
.venv/bin/python -m lab.continual.attention.motion_command_results --check
.venv/bin/python -m unittest lab.tests.test_attention_motion_command
```

To repeat the [evaluation](../../lab/continual/attention/motion_command.py)
from the frozen files in `lab/.cache/r7/motion`, run from the project root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 11 .venv/bin/python -m lab.continual.attention.motion_command --jobs 7 --output research/round-7/data/motion-command.json
.venv/bin/python -m lab.continual.attention.motion_command_results
```
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(run.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the motion command report")
    else:
        OUTPUT.write_text(content)
