"""Reconstruct paired regret from saved menu values and decisions, without running a policy."""

import argparse
import json
import re

import numpy as np

from . import learning, trust
from . import twin_audit as study

OUTPUT = trust.FOLDER / "twin-audit.md"
PANELS = {
    "Opposite on all layouts": (1, False),
    "Opposite on four and six sensors": (1, True),
    "Source on four and six sensors": (2, True),
}


def validate(raw, training):
    settings = json.loads(json.dumps(study.settings()))
    if any(raw.get(k) != v for k, v in settings.items()) or not re.fullmatch("[0-9a-f]{64}", raw["panel"]):
        raise ValueError("Unexpected audit design")
    values = raw["values"]
    if len(values) != len(study.GROUPS) * study.audit.WORLDS:
        raise ValueError("Incomplete panel of visits")
    for i, menu in enumerate(values):
        layout = study.GROUPS[i // study.audit.WORLDS][0]
        goals = 3 if study.audit.SHAPES[layout][0] >= 4 else 2
        x = np.asarray(menu)
        if x.shape != (goals, 19 + 2 * (i % 2)) or not np.isfinite(x).all() or np.abs(x).max() > 1:
            raise ValueError("Invalid measured menu")
    small = [r for r in training if r["case"] in study.CASES]
    trained = {(r["case"], r["init"]): r["sha256"] for r in small}
    if (
        tuple((r["case"], r["init"]) for r in raw["runs"]) != study.KEYS
        or len(small) != len(study.KEYS)
        or set(trained) != set(study.KEYS)
    ):
        raise ValueError("Missing or repeated audit fits")
    for r in raw["runs"]:
        if (
            not re.fullmatch("[0-9a-f]{64}", r["sha256"])
            or r["sha256"] != trained[r["case"], r["init"]]
            or r["panel"] != raw["panel"]
        ):
            raise ValueError("Unmatched fit or simulated evidence")
        study.check_choices(r["choices"], values)


def metrics(menu, choices):
    """Two objectives by menu, and fits by objective by endpoint source."""
    regret = menu.max(axis=1, keepdims=True) - menu
    goals = np.arange(2)[:, None]
    same = regret[goals, choices]
    swapped = regret[goals, choices[:, ::-1]]
    return {
        "matched": same[..., 0].mean(axis=1),
        "exchanged": swapped[..., 0].mean(axis=1),
        "original": same[:, 0, 0],
        "alternate": same[:, 1, 0],
        "endpoint_original": same[:, 0, 1],
        "endpoint_alternate": same[:, 1, 1],
        "endpoint": same[..., 1].mean(axis=1),
        "endpoint_exchanged": swapped[..., 1].mean(axis=1),
        "changed": choices[:, 0, 0] != choices[:, 1, 0],
        "disjoint": not np.any((regret == 0).all(axis=0)),
        "random": regret.mean(),
    }


def summarize(raw, training):
    validate(raw, training)
    result = {}
    for name, (goal, shared) in PANELS.items():
        rows = []
        for i, menu in enumerate(raw["values"]):
            if shared and len(menu) != 3:
                continue
            choices = np.asarray([r["choices"][i] for r in raw["runs"]])
            rows.append(metrics(np.asarray(menu)[[0, goal]], choices[:, [0, goal]]))
        mean = {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}
        common = {k: float(mean.pop(k)) for k in ("disjoint", "random")}
        fits = {k: v.reshape(len(study.CASES), -1) for k, v in mean.items()}
        result[name] = {**common, "count": len(rows), "fits": fits}
    return result


def table(name, data):
    fits = data["fits"]
    matched = fits["matched"]
    lines = [
        f"## {name}",
        "",
        (
            f"On {data['count']} paths the two objectives have disjoint sets of best commands "
            f"on {data['disjoint']:.1%} of menus. Uniform random choice loses {data['random']:.5f}."
        ),
        "",
        (
            "| Predictor and training | Matched | Exchanged | Benefit | Changed | Original / alternate | "
            "Measured matched / exchanged | Δ vs base | Δ vs Labels |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, case in enumerate(study.CASES):
        variant, model = learning.CASES["twins"][case]
        label = f"{model.removeprefix('small-').title()} · {variant.replace('-', ' ').title()}"
        row = {k: v[i].mean() for k, v in fits.items()}

        def change(reference, i=i, model=model):
            delta = matched[i] - matched[study.CASES.index(reference + "-" + model)]
            return f"{delta.mean():+.5f} ({(delta < 0).sum()}/6)"

        base = change("base") if variant != "base" else "—"
        control = change(variant.replace("contrast", "labels")) if variant.endswith("contrast") else "—"
        lines.append(
            f"| {label} | {row['matched']:.5f} | {row['exchanged']:.5f} | "
            f"{row['exchanged'] - row['matched']:+.5f} | {row['changed']:.1%} | "
            f"{row['original']:.5f} / {row['alternate']:.5f} | "
            f"{row['endpoint']:.5f} / {row['endpoint_exchanged']:.5f} | {base} | {control} |"
        )
    return "\n".join(lines)


def overview(data):
    """Compare the training intervention to its own type of objective, holding predictor fixed."""
    lines = [
        "| Test | Base regret | Labels regret | Contrast regret | Labels beat base | Contrast beat both |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in data.items():
        source = study.settings()["goals"][PANELS[name][0]]
        base, labels, contrast = [
            row["fits"]["matched"][[i for i, k in enumerate(study.CASES) if k.startswith(variant + "-")]].mean(1)
            for variant in ("base", source + "-labels", source + "-contrast")
        ]
        lines.append(
            f"| {name} | {base.mean():.5f} | {labels.mean():.5f} | {contrast.mean():.5f} | "
            f"{(labels < base).sum()}/3 | {(contrast < np.minimum(base, labels)).sum()}/3 |"
        )
    return "\n".join(lines)


def source_breakdown(raw, data):
    """Split the two rewards behind the same aggregate, without picking any additional models."""
    fits = data["Source on four and six sensors"]["fits"]
    spread = np.mean([np.ptp(menu, axis=1) for menu in raw["values"] if len(menu) == 3], axis=0)
    lines = [
        "## Which goal improved?",
        "",
        "This follow-up separates the two goals behind the Source average above.",
        "The original goal rewards position. The alternate goal rewards a different",
        "pair of readings. A mistake can cost more on the alternate goal. The mean",
        f"gap between the best and worst commands was {spread[0]:.5f} for the original",
        f"goal and {spread[2]:.5f} for the alternate goal.",
        "",
        "| Motion used for scoring | Goal | Base | Labels | Contrast | Labels beat base | Contrast beat base |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, prefix in (("Predicted", ""), ("Measured", "endpoint_")):
        for goal in ("original", "alternate"):
            base, labels, contrast = [
                fits[prefix + goal][[i for i, k in enumerate(study.CASES) if k.startswith(variant + "-")]]
                for variant in ("base", "source-labels", "source-contrast")
            ]
            lines.append(
                f"| {kind} | {goal.title()} | {base.mean():.5f} | {labels.mean():.5f} | {contrast.mean():.5f} | "
                f"{(labels < base).sum()}/{base.size} | {(contrast < base).sum()}/{base.size} |"
            )
    lines += [
        "",
        "Each count compares three predictors at six shared training seeds on the",
        "same paths. These pairs reuse the same worlds. The measured rows give the",
        "scoring step perfect future readings to isolate the reward estimate.",
        "The [full visits](twins.md) use predictions throughout.",
    ]
    return "\n".join(lines)


def report(raw, training):
    data = summarize(raw, training)
    sections = "\n\n".join(table(name, d) for name, d in data.items())
    return f"""# Do different rewards lead to better commands on identical movements?

This [diagnostic](twin-audit-protocol.md) has no role in model selection.
All 90 Small files saw the same 128 generated starts at both motor delays
after 32 random commands. Opposite mirrors the hidden target. Source
changes which readings earn reward. The last two tables use identical paths.

**Lower regret is better.** Matched uses the right past rewards for each
objective. Exchanged uses the other's history. Both average the two losses
against the best measured command on each menu over 160 ms. Benefit is
exchanged minus matched regret. An increase can come from doing worse
when given the wrong feedback. Check matched regret and both components.

For each test, the overview uses the corresponding type of training labels.
It averages matched regret over all three predictors. Counts compare the
six-fit mean for each predictor against its own controls.

{overview(data)}

Changed counts choices that differed with feedback. Measured substitutes
the true simulator endpoints after each choice has been recorded. These
endpoints isolate the reward estimate under unachievable perfect forecasts.
They provide no guarantee of long-run control.

Changes compare matched regret with the same predictor under unchanged
training and, for Contrast, with ordinary training on the same pair of
labels. Counts show how many of six paired fits reduced regret. The
common panel limits inference about new worlds.

{source_breakdown(raw, data)}

{sections}

[Measured values and choices](./data/twin-audit.json) ·
[Training study](learning-protocol.md) ·
[Reproduce](twin-audit-protocol.md#reproduce-from-frozen-files)
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    training = json.loads(learning.SOURCES["twins"].read_text())["training"]
    content = report(json.loads(study.SOURCE.read_text()), training)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the paired reward audit")
    else:
        OUTPUT.write_text(content)
