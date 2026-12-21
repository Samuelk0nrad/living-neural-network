"""Report whether the value of one first command persists under independent replanning."""

import argparse
import json
from itertools import product

import numpy as np

from . import replanning_audit as study
from . import ring, screen, transfer_check, transfer_results

OUTPUT = transfer_results.FOLDER / "replanning.md"
AVERAGED_OUTPUT = OUTPUT.with_name("averaged.md")
NAMES = {
    **transfer_results.NAMES,
    "main": "Seven-body mean",
    "generated": "Generated mean",
    "slide": "Sliding body",
    "lattice": "Spring joints",
    "rotors": "Paired rotors",
    "contact": "Colliding discs",
}
LENGTHS = {str(n) for n in study.HORIZONS}
MODELS = (str(study.PRIMARY), str(study.SECOND))


def validate_sample(row, step, averaged=False):
    count = 19 + 2 * (step % 2)
    choices = row["choices"]
    if (
        row["step"] != step + 1
        or type(row["down"]) is not bool
        or set(choices) != LENGTHS | {"short", "live"} | ({"average"} if averaged else set())
        or set(row["source"]) != LENGTHS | ({"extra"} if averaged else set())
        or set(row["checks"]) != set(MODELS)
        or any(type(j) is not int or not 0 <= j < count for j in choices.values())
    ):
        raise ValueError("Unexpected action menu or continuation design")
    values_by_choice = {"short": row["held"], **row["source"]}
    if averaged:
        extra = np.asarray(values_by_choice.pop("extra"))
        if extra.shape != (len(study.EXTRA_OFFSETS), count) or not np.isfinite(extra).all():
            raise ValueError("Invalid extra menus")
        values_by_choice["average"] = np.mean([values_by_choice[str(study.WINDOW)], *extra], axis=0)
    for k, values in values_by_choice.items():
        v = np.asarray(values)
        if v.shape != (count,) or not np.isfinite(v).all() or study.winner(v, choices["live"]) != choices[k]:
            raise ValueError("Selected action does not match the recorded outcomes")
    for outcomes in row["checks"].values():
        if set(outcomes) != {str(j) for j in choices.values()}:
            raise ValueError("Missing or unexpected action on independent continuation")
        for r in outcomes.values():
            if type(r["crashes"]) is not int or r["crashes"] < 0 or any(not np.isfinite(r[k]) for k in LENGTHS):
                raise ValueError("Invalid independent measurement")


def rows(raw, averaged=False):
    starts = study.AVERAGED_STARTS if averaged else study.STARTS
    if (
        tuple(raw["bodies"]) != study.NAMES
        or tuple(raw["starts"]) != starts
        or tuple(raw.get("extra_offsets", ())) != (study.EXTRA_OFFSETS if averaged else ())
        or tuple(raw["steps"]) != study.STEPS
        or tuple(raw["horizons"]) != study.HORIZONS
        or (raw["ticks"], raw["primary"], raw["second"], raw["tail_offset"])
        != (study.TICKS, study.PRIMARY, study.SECOND, study.TAIL_OFFSET)
        or [(r["body"], r["seed"]) for r in raw["runs"]] != list(product(study.NAMES, starts))
    ):
        raise ValueError("Unexpected replanning study")
    source = None if averaged else study.reference()
    groups = {name: [] for name in study.NAMES}
    for r in raw["runs"]:
        name = r["body"]
        if not np.isfinite(r["recorded"]) or (source is not None and r["recorded"] != source[name, r["seed"]]):
            raise ValueError("Original visit changed")
        for sample, step in zip(r["samples"], study.STEPS, strict=True):
            validate_sample(sample, step, averaged)
            groups[name].append(sample)
    for name in transfer_check.FAILURES:
        groups["active_" + name] = [s for s in groups[name] if not s["down"]]
    groups["main"] = [s for k in screen.BODIES for s in groups[k]]
    groups["generated"] = [s for k in ring.FAMILIES for s in groups[k]]
    return groups


def compare(samples, horizon, model):
    def score(row, choice, key):
        return row["checks"][model][str(row["choices"][choice])][key]

    key = str(horizon)
    selected = np.array([score(row, key, key) for row in samples])
    actual = np.array([score(row, "live", key) for row in samples])
    immediate = np.array([score(row, "short", key) for row in samples])

    def source_gain(row):
        return row["source"][key][row["choices"][key]] - row["source"][key][row["choices"]["live"]]

    return {
        "n": len(samples),
        "source": float(np.mean([source_gain(r) for r in samples])),
        "live": float(np.mean(selected - actual)),
        "short": float(np.mean(selected - immediate)),
        "wins": int((selected > actual).sum()),
        "losses": int((selected < actual).sum()),
        "crashes": sum(score(r, key, "crashes") - score(r, "live", "crashes") for r in samples)
        if horizon == study.WINDOW
        else None,
    }


def summarize(raw):
    data = rows(raw)
    scores = {
        h: {model: {k: compare(v, h, model) for k, v in data.items()} for model in MODELS} for h in study.HORIZONS
    }
    promising = all(
        scores[study.WINDOW][model][group][key] > 0
        for model, group, key in product(MODELS, ("main", "generated"), ("live", "short"))
    )
    return scores, promising


def report(scores, promising):
    lines = [
        "# Can one 80 ms choice make a difference a second later?",
        "",
        "**Replanned branches merit a training experiment.**" if promising else "**Keep the current targets for now.**",
        "This diagnostic combines real choices by the 80 ms controller with",
        "experiments on simulator copies. We ask how much difference one",
        "command can make if the model reacts to the result. The choices",
        "with perfect knowledge of future rewards are available only in the",
        "simulator. None of these scores represents a new trained controller.",
        "",
        "The [rule](replanning-protocol.md) was fixed at `aa0cd36` before",
        "scoring the alternatives. All 176 original visits reproduced the",
        "[development records](file-choice.md). We froze fit 460, sampled",
        "eight states from each visit and completed the visit first.",
        "",
        "## Three ways of choosing the first command",
        "",
        "- **Live** uses the actual command chosen by fit 460.",
        "- **Short** uses the best measured 160 ms score when repeating",
        "  each command twice, the forecast target used in pretraining.",
        "- **Long** picks a first command, then lets fit 460 make fresh",
        "  decisions on that branch. It chooses the best total reward",
        "  across the whole horizon on the original sequence of menus.",
        "",
        "For evaluation we enforce only the first command. All branches",
        "then see new menus, with the same options for every branch at",
        "each subsequent decision. We repeat with a different model",
        "taking over after the first command. The first reward must match",
        "in every version. Replanning the live action on the original menus",
        "must reproduce all fifteen recorded rewards exactly.",
        "",
        "## How to read the tables",
        "",
        "All changes use mean reward per decision. Source is the advantage",
        "over live measured on the same menus used to find the long winner.",
        "It is optimistic. The next columns score long minus live and long",
        "minus short on independent menus, using fit 460 and then fit 341.",
        "Wins and losses compare long against live. Ties are omitted from",
        "both counts. The two means include every state on each body.",
    ]
    for horizon in reversed(study.HORIZONS):
        a, b = [scores[horizon][key] for key in MODELS]
        lines += [
            "",
            f"## {horizon} decisions over {horizon * 0.08:.2f} seconds",
            "",
            "| Body | States | Source | 460 vs live | 460 vs short | W / L | 341 vs live | 341 vs short | W / L |",
            "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
        ]
        for k in ("main", *screen.BODIES, "generated", *ring.FAMILIES):
            fields = [NAMES[k], str(a[k]["n"]), f"{a[k]['source']:+.5f}"]
            for row in (a[k], b[k]):
                fields.extend((f"{row['live']:+.5f}", f"{row['short']:+.5f}", f"{row['wins']} / {row['losses']}"))
            lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## Crashes and falls over 1.20 seconds",
        "",
        "The reward columns compare long with live only at states outside",
        "a reset countdown. Event changes count **all** sampled windows,",
        "including those that begin in a reset. Negative is fewer events.",
        "",
        "| Body | Active states | 460 reward | 341 reward | 460 events | 341 events |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    a, b = [scores[study.WINDOW][key] for key in MODELS]
    for k in transfer_check.FAILURES:
        active = "active_" + k
        lines.append(
            f"| {NAMES[k]} | {a[active]['n']} | {a[active]['live']:+.5f} | {b[active]['live']:+.5f} | "
            f"{a[k]['crashes']:+d} | {b[k]['crashes']:+d} |"
        )
    lines += [
        "",
        "The four generated families use center feedback. The seven lab",
        "bodies have their ordinary objectives. All use immediate motors.",
        "These states share trajectories and initial conditions. Selecting",
        "an action on a simulator copy is expensive.",
        "",
        "With either model replanning, the longer choice improved on the",
        "short choice on the cart and quadcopter. On the four families",
        "we actually train on, the short choice still won on average.",
        "The [next test](averaged-protocol.md) checks whether the long",
        "choice depended on getting lucky with the next menus.",
        "",
        "[Recorded comparisons](./data/replanning.json) · [Simulator](../../lab/continual/replanning_audit.py) ·",
        "[Analysis](../../lab/continual/replanning_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


def averaged_comparison(samples, model):
    """Reuse the same fifth sequence for every action. Compare outcomes within each snapshot."""
    key = str(study.WINDOW)

    def outcomes(row, choice):
        return row["checks"][model][str(row["choices"][choice])]

    def difference(choice, metric):
        return np.asarray([outcomes(r, "average")[metric] - outcomes(r, choice)[metric] for r in samples])

    return {
        "n": len(samples),
        **{k: difference(k, key) for k in ("live", "short", key)},
        "changed": sum(r["choices"]["average"] != r["choices"][key] for r in samples),
        "events": int(difference("live", "crashes").sum()),
    }


def averaged_summary(raw):
    groups = rows(raw, averaged=True)
    scores = {model: {k: averaged_comparison(v, model) for k, v in groups.items()} for model in MODELS}
    promising = all(
        scores[model][group][key].mean() > 0
        for model, group, key in product(MODELS, ("main", "generated"), ("live", "short", str(study.WINDOW)))
    )
    return scores, promising


def by_start(delta):
    """Groups contain whole bodies, then the same ordered starts and snapshots."""
    return delta.reshape(-1, len(study.AVERAGED_STARTS), len(study.STEPS)).mean(axis=(0, 2))


def averaged_report(scores, promising):
    key = str(study.WINDOW)
    a, b = [scores[model] for model in MODELS]
    lines = [
        "# Can four possible futures teach us more than one?",
        "",
        "**Test whether the network can learn this signal.**" if promising else "**Keep the current two-step target.**",
        "We tested the [rule agreed before scoring](averaged-protocol.md)",
        "at `9359c50` on 16 new development starts per body. We did not",
        "train a new network. The simulator lets us measure consequences",
        "which the controller cannot see when it actually chooses a command.",
        "",
        "Fit 460 made a full visit. At eight recorded moments we tested every",
        "first command on copies of the world. The controller replanned from",
        "each copy's measurements every 80 ms. We selected the best first",
        "command over 1.20 seconds, averaging across four different sequences",
        "of possible future commands. The first menu was always identical.",
        "",
        "## Did the choice hold up on a fifth sequence?",
        "",
        "Each column subtracts an alternative from the **four-sequence**",
        "choice. Positive is better. Live is the command the controller sent.",
        "Short is the best measured 160 ms return from holding a command twice.",
        "One is the best measured 1.20 second return on the original sequence.",
        "Changed counts different first commands compared with One.",
        "After that command, fit 460 or 341 takes over on the same new menus.",
        "",
        "| Body | Changed | 460 vs live | vs short | vs one | 341 vs live | vs short | vs one |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in ("main", *screen.BODIES, "generated", *ring.FAMILIES):
        fields = [NAMES[k], f"{a[k]['changed']}/{a[k]['n']}"]
        fields.extend(f"{row[metric].mean():+.5f}" for row in (a[k], b[k]) for metric in ("live", "short", key))
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## How stable are the differences?",
        "",
        "The decision uses the signs of the twelve mean differences above,",
        "six for each group. As a sensitivity check, these 95% intervals",
        "resample 16 starting seeds together across all bodies in a group",
        "and retain all eight snapshots of each visit. They describe only",
        "these two frozen controllers and four training families.",
        "",
        "| Group | Replans | Relative to live | Relative to short | Relative to one |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    draws = np.random.default_rng(70000).integers(len(study.AVERAGED_STARTS), size=(10000, len(study.AVERAGED_STARTS)))
    for k, model in product(("main", "generated"), MODELS):
        fields = [NAMES[k], model]
        for metric in ("live", "short", key):
            values = by_start(scores[model][k][metric])
            lo, hi = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
            fields.append(f"[{lo:+.5f}, {hi:+.5f}]")
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "## Falls and crashes",
        "",
        "Reward changes compare with live outside any reset countdown.",
        "Event changes count all sampled windows. Negative is fewer events.",
        "",
        "| Body | Active states | 460 reward | 341 reward | 460 events | 341 events |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in transfer_check.FAILURES:
        active = "active_" + k
        lines.append(
            f"| {NAMES[k]} | {a[active]['n']} | {a[active]['live'].mean():+.5f} | {b[active]['live'].mean():+.5f} | "
            f"{a[k]['events']:+d} | {b[k]['events']:+d} |"
        )
    lines += [
        "",
        "Four sequences beat all three alternatives on the seven-body",
        "mean with either model replanning. On the generated families,",
        "the advantage over short switched from +0.00619 with 460 to",
        "−0.00331 with 341. Both intervals include zero. That misses one",
        "of twelve checks. Keep the [two-step forecast](two-step.md) and",
        "[test changing its examples](experience-protocol.md) first.",
        "",
        "These outcomes are from simulator copies with immediate motors and",
        "the original goals. No simulated outcome entered a live choice.",
        "",
        "[First study](replanning.md) · [Raw measurements](./data/averaged.json) ·",
        "[Simulator](../../lab/continual/replanning_audit.py) ·",
        "[Analysis](../../lab/continual/replanning_results.py) · [Reproduce](reproduce.md)",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for source, output, analyze, describe in (
        (study.SOURCE, OUTPUT, summarize, report),
        (study.AVERAGED_SOURCE, AVERAGED_OUTPUT, averaged_summary, averaged_report),
    ):
        scores, promising = analyze(json.loads(source.read_text()))
        content = describe(scores, promising)
        if args.check:
            if output.read_text() != content:
                raise SystemExit(f"Regenerate {output.name}")
        else:
            output.write_text(content)
        print(output.name, "promising", promising)
