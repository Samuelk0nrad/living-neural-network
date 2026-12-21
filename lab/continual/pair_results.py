"""Evaluate short and longer first-command comparisons on outcomes withheld from both."""

import argparse
import json
from itertools import product

import numpy as np

from . import candidates, ring, screen, transfer_results
from . import pair_audit as audit
from . import replanning_audit as study
from . import replanning_results as replan

OUTPUT = transfer_results.FOLDER / "pair-audit.md"
GROUPS = {"main": screen.BODIES, "generated": ring.FAMILIES}
MODELS = ("460", "341")
METHODS = ("short", "one", "long", "mixed")


def predictions(differences):
    short, first, second, third = np.moveaxis(differences, -1, 0)
    long = (first + second + third) / 3
    return {"short": short, "one": first, "long": long, "mixed": (short + long) / 2}


def regret(predicted, measured):
    """Reward forgone by taking the wrong side of a pair. Favor zero in ties."""
    take_command = predicted > candidates.TOLERANCE
    return np.maximum(0, np.where(take_command, -measured, measured))


def first_look():
    """Recreate exploratory estimates using the four source menus, never the independent checks."""
    raw = json.loads(study.AVERAGED_SOURCE.read_text())
    samples = replan.rows(raw, averaged=True)
    results = {}
    for group in GROUPS:
        costs = []
        for row in samples[group]:
            scores = np.asarray([row["held"], row["source"][str(study.WINDOW)], *row["source"]["extra"]])
            # The first member of a proposal menu is always zero.
            short, *futures = scores[:, 1:] - scores[:, 0:1]
            pairs = []
            for j, target in enumerate(futures):
                other = np.delete(futures, j, axis=0).mean(axis=0)
                pairs.append([regret(s, target).mean() for s in (short, (short + other) / 2)])
            costs.append(np.mean(pairs, axis=0))
        current, mixed = np.mean(costs, axis=0)
        results[group] = 1 - mixed / current
    return results


def validate(raw):
    settings = json.loads(json.dumps(audit.settings()))
    if any(raw.get(k) != v for k, v in settings.items()) or [
        (r["body"], r["seed"], r["delay"]) for r in raw["runs"]
    ] != list(product(study.NAMES, audit.STARTS, audit.DELAYS)):
        raise ValueError("Unexpected pair design")
    for row in raw["runs"]:
        values = np.asarray(row["differences"])
        if (
            values.shape != (len(study.STEPS), len(audit.KEYS))
            or not np.all(np.abs(values) <= 2)
            or not abs(row["visit"]) <= 1
        ):
            raise ValueError("Unexpected pair outcomes")


def summarize(raw):
    validate(raw)
    draws = np.random.default_rng(621).integers(len(audit.STARTS), size=(10000, len(audit.STARTS)))
    data = np.asarray([r["differences"] for r in raw["runs"]]).reshape(
        len(study.NAMES), len(audit.STARTS), len(audit.DELAYS), len(study.STEPS), len(audit.KEYS)
    )
    if tuple(audit.KEYS[-2:]) != MODELS:
        raise ValueError("Unexpected continuations")
    # Predict from only the four source columns. Preserve the seed axis
    # until after averaging bodies within each group and the eight states.
    choices = predictions(data[..., :4])
    groups = {**GROUPS, **{k: (k,) for k in study.NAMES}}
    results = {}
    for i, model in enumerate(MODELS):
        heldout = data[..., 4 + i]
        losses = {k: regret(v, heldout) for k, v in choices.items()}
        for name, bodies in groups.items():
            pos = [study.NAMES.index(n) for n in bodies]
            for j, delay in enumerate(audit.DELAYS):
                rows = {k: v[pos, :, j].mean(axis=(0, 2)) for k, v in losses.items()}
                gains = rows["short"] - rows["mixed"]
                result = results[model, name, delay] = {
                    **{k: float(v.mean()) for k, v in rows.items()},
                    "gain": float(gains.mean()),
                    "wins": int((gains > 0).sum()),
                    "changes": int(
                        np.count_nonzero(
                            (choices["short"][pos, :, j] > candidates.TOLERANCE)
                            != (choices["mixed"][pos, :, j] > candidates.TOLERANCE)
                        )
                    ),
                }
                if name in GROUPS:
                    result["low"], result["high"] = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975])
    good = sum(results[k]["gain"] > 0 for k in product(MODELS, GROUPS, audit.DELAYS))
    return results, good


def report(rows, good):
    pilot = first_look()
    lines = [
        "# Can we tell when one random command beats zero?",
        "",
        "**Test the mixed signal in training.**" if good == 8 else "**Keep the short training labels.**",
        f"Combining short and long scores reduced the loss from wrong choices in {good} of 8 comparisons.",
        "The [rule](pair-protocol.md) was fixed at `66112cb` before testing",
        "64 new starts. This study measures the potential value of training",
        "examples using simulator copies. These measurements never enter",
        "training. The [training test](branch-choice.md) uses separate examples.",
        "",
        "## Why compare only two commands?",
        "",
        "Much of our [two-step training](two-step.md) asks how much better",
        "a random command was than zero. In an exploratory analysis of the",
        "[previous test](averaged.md), we paired every nonzero proposal with",
        "zero, scoring on one of four sequences and averaging the other three.",
        "We rotated the held-out sequence and gave each recorded state equal",
        f"weight. Mixing the short and long estimates reduced the loss by {pilot['main']:.1%}",
        f"on seven bodies and {pilot['generated']:.1%} on generated worlds. Those proposals",
        "had been scaled toward zero. We now use fresh uniform commands.",
        "",
        "## How much reward did each kind of mistake cost?",
        "",
        "We measured both branches again with different future menus and",
        "fit 460 or 341 in control after the first command. A correct choice",
        "costs zero. A wrong choice costs the difference in mean reward over",
        "1.20 seconds. **Lower is better** in the four cost columns.",
        "",
        "- **Short** holds each command twice and compares the 160 ms returns.",
        "- **One** tests the first command on one 1.20 second sequence with",
        "  fit 460 replanning every 80 ms. **Long** averages three sequences.",
        "- **Mixed** averages the Short and Long reward differences before",
        "  deciding between the two commands.",
        "",
        "Reduction is Short cost minus Mixed cost. Positive favors Mixed.",
        "The 95% intervals resample all bodies and decisions from each start",
        "together. Changed counts how often Mixed picked a different command.",
        "",
        "| Group | Extra delay | Replans | Short | One | Long | Mixed | Reduction | 95% interval | Changed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for name, delay, model in product(GROUPS, audit.DELAYS, MODELS):
        r = rows[model, name, delay]
        fields = [replan.NAMES[name], f"{delay * 20} ms", model]
        fields.extend(f"{r[k]:.5f}" for k in METHODS)
        count = len(GROUPS[name]) * len(audit.STARTS) * len(study.STEPS)
        fields.extend([f"{r['gain']:+.5f}", f"[{r['low']:+.5f}, {r['high']:+.5f}]", f"{r['changes']}/{count}"])
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "All four intervals for the seven evaluation bodies exclude zero.",
        "All four intervals for generated worlds include zero.",
        "",
        "## Reduction in loss by body",
        "",
        "Each body has 512 sampled states per timing. States during resets",
        "count. A zero first command can still produce movement and thrust.",
        "",
        "| Body | 460 ordinary | 341 ordinary | 460 delayed | 341 delayed |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in study.NAMES:
        fields = [replan.NAMES[name]] + [f"{rows[m, name, t]['gain']:+.5f}" for t, m in product(audit.DELAYS, MODELS)]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "These states come from actual fit 460 visits. Generated bodies",
        "use center feedback. The training distribution also has random",
        "prefixes, shifted and reached goals, and different wiring layouts.",
        "Even a reliable teaching signal can be difficult to predict from",
        "a short anonymous history. The copies are for measurement only.",
        "",
        "[Saved differences](./data/pair-audit.json) · [Simulator](../../lab/continual/pair_audit.py) ·",
        "[Analysis](../../lab/continual/pair_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows, good = summarize(json.loads(audit.SOURCE.read_text()))
    content = report(rows, good)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the paired audit")
    else:
        OUTPUT.write_text(content)
    print(good, "of eight differences favor mixing")
