"""Build the result tables and the read-only research view from saved measurements."""

import argparse

from .results import FOLDER, STATIC, aggregate, read, serialize


def n(x):
    return "—" if x is None else f"{x:+.3f}".replace("-", "−")


def f(x):
    return f"{x:.5f}"


def wins(r):
    return f"{r['wins']}/{r['n']}"


def row(cells):
    return "| " + " | ".join(str(s) for s in cells) + " |"


def table(headers, rows):
    return "\n".join([row(headers), row(["---"] + ["---:"] * (len(headers) - 1)), *(row(v) for v in rows)])


def seeds(items):
    items = list(items)
    init = list(items[0][1]["by_init"])
    return table(
        ["Difference", "Mean", "Wins", *init],
        [[label, n(r["difference"]), wins(r), *(n(r["by_init"][i]) for i in init)] for label, r in items],
    )


def memory(data):
    yield """## A · What changed when the learner came back?

The [confirmation](confirmation.md) uses 48 paired two-minute lives per
condition and route. Six training initializations each contribute eight
lives. The five-second mean reward of the three returns is the primary
outcome. Each of the two first-body returns counts once. The second body
returns once. The third body is the raw drone. Crashes are per drone visit.

The gap is the returning learner's reward minus the reward of a private
copy that skipped intervening experience. A negative gap means lost
control. Source change is the final minus initial prediction error on
fresh examples of the original training distribution. Positive means
some prediction accuracy was lost. All errors are root mean squared errors
unless noted otherwise."""
    for name, title in (("original", "Ordinary arm, delayed arm and drone"), ("cable", "Tethered body, arm and drone")):
        methods = data["confirm"]["memory"][name]
        yield f"### {title}"
        yield table(
            [
                "Model / update",
                "First A",
                "First B",
                "Return A",
                "Return B",
                "Return A again",
                "Return mean",
                "Gap",
                "Crashes",
                "Source change",
            ],
            [
                [
                    k,
                    *(n(v["visits"][i]["early"]) for i in (0, 1, 2, 4, 5)),
                    n(v["return"]),
                    n(v["gap"]["difference"]),
                    f"{v['visits'][3]['crashes']:.2f}",
                    n(v["after"] - v["source"]),
                ]
                for k, v in methods.items()
            ],
        )
        yield "Each numbered column is one training seed. The last row compares the two GRUs directly with matched update rules."
        yield seeds(
            [
                *((k + " vs frozen", v["vs_frozen"]) for k, v in methods.items() if k != "base/frozen"),
                ("Switch GRU vs ordinary GRU", methods["switch_gru/slow"]["vs_gru"]),
            ]
        )
        yield "The following paired changes compare each returning learner with its own paused copy."
        yield seeds((k, v["gap"]) for k, v in methods.items())
    yield """### Development · all learning configurations

Twelve matched lifetimes per configuration on the original route. The
first two columns of reward show initial visits, before any return.
Early reward covers the first five seconds. The penultimate column
gives prediction error at birth. A scratch model can improve this
number while still controlling the body poorly. These development
trials informed candidate selection."""
    yield table(
        [
            "Model / update",
            "Weights",
            "First arm",
            "First delayed",
            "Return mean",
            "Gap",
            "Crashes",
            "Source before",
            "Source after",
        ],
        [
            [
                k,
                v["parameters"],
                n(v["visits"][0]["early"]),
                n(v["visits"][1]["early"]),
                n(v["return"]),
                n(v["gap"]["difference"]),
                f"{v['visits'][3]['crashes']:.2f}",
                f(v["source"]),
                f(v["after"]),
            ]
            for k, v in data["memory"].items()
        ],
    )
    yield """The base model has eight transitions of history. Long uses sixteen,
matched uses sixteen with fewer hidden units. The GRU trained on switches
is called switch_gru. The table counts predictor parameters. The learned
gate has three additional coefficients, and fitted rates and Adam moments
are update state. All baseline runs used the reference pretraining data
except scratch. For the learned-rate conditions, each column below is
the fitted rate for one weight array, fixed during deployment."""
    rows = []
    for r in read("extra")["runs"]:
        for method in ("learned_scalar", "learned_tensor"):
            rates = next(t["rates"] for t in r["lives"] if t["method"] == method)
            if len(rates) == 1:
                rates = 4 * rates
            rows.append([f"{r['init']} · {method}", *(f"{v:.6g}" for v in rates)])
    yield table(["Seed and method", "Input weights", "Input bias", "Output weights", "Output bias"], rows)
    yield """### New arrivals

Each position reports early reward of the experienced learner minus a
fresh copy of its original self on the same physical instance. Visit
one ties by construction. The mean is over visits two through six,
then over the 48 lives. Wins and ties count lives, not visits."""
    yield table(
        ["Model / update", "2", "3", "4", "5", "6", "Mean", "Wins", "Ties"],
        [
            [k, *(n(t["carried"] - t["fresh"]) for t in r["visits"][1:]), n(r["difference"]), wins(r), r["ties"]]
            for k, r in data["progression"].items()
        ],
    )
    yield seeds(data["progression"].items())


def control(data):
    yield """## B · Can it control unfamiliar interfaces?

### Confirmation · three bodies in one life

Each row averages 48 paired lives. Mean reward is computed over
whole visits to the named body and then over lives. A tethered body
with five readings and three motors was absent from training. The
arm and cart with a pole use all their native channels. No condition
receives a target index. A gap uses early rewards on returns compared
with the isolated copy. Falls are counted per 20-second cart visit."""
    tests = data["confirm"]["control"]
    yield table(
        ["Method", "Tether", "Arm", "Cart", "Tether gap", "Arm gap", "Falls"],
        [
            [
                k,
                *(n(v[name]["mean"]) for name in ("cable", "arm", "cartpole")),
                n(v["cable"]["gap"]),
                n(v["arm"]["gap"]),
                f"{v['cartpole']['crashes']:.2f}",
            ]
            for k, v in tests.items()
        ],
    )
    yield "The paired differences below compare the motion readout to sending zero commands and to leaving pretrained weights frozen."
    yield seeds(
        (f"{name} vs {comparison}", tests["motion"][name][key])
        for name in ("cable", "arm", "cartpole")
        for key, comparison in (("comparison", "zero"), ("vs_frozen", "frozen"))
    )
    yield """### Confirmation · reversing the goal on the tether

The physical observation function stays fixed. The hidden reward optimum
reverses after ten seconds. Both variants were trained on varied goals.
The endpoint is mean reward over seconds 10–20."""
    reversals = data["confirm"]["reversals"]
    yield table(
        ["Readings / motors", "Readout", "10–15 s", "15–20 s", "10–20 s"],
        [
            [shape, k, n(r[k + "_quarters"]["quarter3"]), n(r[k + "_quarters"]["quarter4"]), n(r[k])]
            for shape, r in reversals.items()
            for k in ("fixed", "temporary")
        ],
    )
    yield seeds((shape + " memory vs fixed", r["comparison"]) for shape, r in reversals.items())
    yield """### Development · predicting changes

These errors use identical random commands for the original shared
reward-channel model and a persistence baseline that predicts no change.
Each result averages twelve 200-decision trials. Compare errors within
the same body. Different sensor units can dominate their pooled error."""
    cases = data["control"]
    yield table(
        ["Body", "Readings / motors", "Sensor error", "No change", "Reward error", "Stable reward"],
        [
            [
                k,
                f"{r['sensors']}/{r['motors']}",
                *(f(r[m]) for m in ("reading", "persistence", "reward", "stable_reward")),
            ]
            for k, r in cases.items()
        ],
    )
    yield """### Development · whole-visit control

The same 12 trials per body, using native rewards. Slow, frozen, online
and four steps refer to the first model predicting changes in reward.
Four steps uses slow updates. The known-target control sees the two goal
indices and is available only in the generator. All other planners use
two steps and 25 candidate commands."""
    methods = ["neutral", "random", "scratch", "frozen", "online", "slow", "longer", "supplied"]
    yield table(
        ["Body", "Zero", "Random", "Scratch", "Frozen", "Online", "Slow", "Four steps", "Known target"],
        [[k, *(n(r["methods"].get(m, {}).get("mean")) for m in methods)] for k, r in cases.items()],
    )
    yield """The follow-up predicts absolute reward from predicted readings.
The motion version also sees the eight latest sensor changes.
The same initial states, proposal draws and exploration rules apply.
Actual command choices and later states can diverge.
Wins compare slow motion against zero motor input."""
    methods = ["absolute_frozen", "absolute", "motion_frozen", "motion"]
    yield table(
        [
            "Body",
            "Absolute frozen",
            "Absolute slow",
            "Motion frozen",
            "Motion slow",
            "Gain vs zero",
            "Wins",
            "Crashes or falls",
        ],
        [
            [
                k,
                *(n(r["methods"][m]["mean"]) for m in methods),
                n(r["methods"]["motion"]["difference"]),
                wins(r["methods"]["motion"]),
                f"{r['methods']['motion']['crashes']:.2f}",
            ]
            for k, r in cases.items()
        ],
    )
    yield """### Development · switching native interfaces

The original reward-channel network moved from cart and pole to arm to
cart and pole to quadcopter to arm to cart and pole. These rows show
early reward in each visit and the three return gaps."""
    yield table(
        ["Updates", "Cart", "Arm", "Cart", "Quad", "Arm", "Cart", "Gap 1", "Gap 2", "Gap 3"],
        [
            [k, *(n(t["early"]) for t in visits), *(n(t["gap"]) for t in visits if t["gap"] is not None)]
            for k, visits in data["switches"].items()
        ],
    )
    yield """### Development · reward memory and varied tasks

Fixed and temporary refer to the absence or presence of a fast regression
on the last eight real rewards. Varied changes the reward labels used
during pretraining. The shifted and reversal conditions share their first
half. Whole-visit rewards are shown except for the two columns after the
reversal. The original arm and tracker rewards are unchanged."""
    rows = []
    for model in ("fixed", "fixed_varied", "temporary", "temporary_varied"):
        for method in ("slow", "frozen"):
            scores = {
                (r["body"], r["task"]): r for r in data["objectives"] if r["model"] == model and r["method"] == method
            }
            for body in ("slide", "contact"):
                last = scores[body, "reversal"]
                rows.append(
                    [
                        f"{body} · {model} · {method}",
                        *(n(scores[body, task]["mean"]) for task in ("centered", "shifted", "reversal")),
                        n(last["quarter3"]),
                        n(last["quarter4"]),
                    ]
                )
    yield table(["Body / fit / updates", "Centered", "Shifted", "Reversal", "10–15 s", "15–20 s"], rows)
    yield table(
        ["Fit / updates", "Arm", "Tracker"],
        [
            [
                f"{a} · {b}",
                *(
                    n(
                        next(
                            r["mean"]
                            for r in data["objectives"]
                            if r["model"] == a and r["method"] == b and r["body"] == body
                        )
                    )
                    for body in ("arm", "tracker")
                ),
            ]
            for a in ("fixed", "fixed_varied", "temporary", "temporary_varied")
            for b in ("frozen", "slow")
        ],
    )


def scale(data):
    yield """## C · What improved with scale?

Frozen weights and known goal channels. Source error is the average of
four family-specific root mean square errors. The test reward is native
to each body. Early reward spans five seconds. The scale study trained
a single two-sensor, two-motor layout. The count shown is trainable
weights including biases. Distinct transitions count each experience
once regardless of training repetitions."""

    yield "### Confirmation · frozen models on the tether"
    tests = data["confirm"]["scale"]
    yield table(
        ["Condition", "Weights", "Transitions", "Updates", "Source error", "Early", "Full"],
        [
            [
                k,
                v["parameters"],
                v["unique"],
                v["updates"],
                f(v["source"]),
                n(v["bodies"]["cable"]["early"]),
                n(v["bodies"]["cable"]["mean"]),
            ]
            for k, v in tests.items()
        ],
    )
    yield "Differences compare early reward with the anchor. A method can win more paired lives but have a lower mean if its losses are larger."
    yield seeds((k + " vs anchor", v["comparison"]) for k, v in tests.items() if k != "anchor")
    yield """### Development · budgets and control

The anchor trains a width-48 model on a four-family mixture with randomized
coefficients. Small and large change only width. Narrow uses sliding bodies.
Fixed coefficients leave placement, orientation, topology and wiring free.
The steps rows match 8,192 updates using repeated data. The passes rows
match eight passes instead. Both series include the anchor."""
    yield table(
        [
            "Condition",
            "Weights",
            "Episodes",
            "Transitions",
            "Passes",
            "Updates",
            "Source error",
            "Arm early",
            "Delayed early",
            "Drone early",
            "Drone crashes",
        ],
        [
            [
                k,
                v["parameters"],
                v["episodes"],
                v["unique"],
                v["epochs"],
                v["updates"],
                f(v["source"]),
                *(n(v["bodies"][body]["early"]) for body in ("arm", "delayed_arm", "raw_drone")),
                f"{v['bodies']['raw_drone']['crashes']:.2f}",
            ]
            for k, v in data["scale"].items()
        ],
    )
    yield """### Development · action effects and full visits

A copied world answers what would happen under the opposite command.
No copy is used for control or learning. Effect error measures the error
in the predicted difference between the two changes. In the delayed arm
the next reading cannot depend on the command just issued. Its true
immediate effect is zero. Low effect error there can indicate that the
model ignores the current motor rather than understanding the delay."""
    for name in ("arm", "delayed_arm", "raw_drone"):
        yield table(
            [name, "Full reward", "Late reward", "Prediction error", "No change", "Effect error", "No effect"],
            [
                [
                    k,
                    n(r["mean"]),
                    n(r["late"]),
                    f(r["rmse"]),
                    f(r["persistence"]),
                    f(r["effect_rmse"]),
                    f(r["no_effect"]),
                ]
                for k, v in data["scale"].items()
                for r in [v["bodies"][name]]
            ],
        )


def followups(data):
    yield """## Development after confirmation

These [additional controls](integration.md) use the development families
and public bodies. They add no tuning trials on the tether."""
    yield """### More readings or more motors?

Readings and motor counts change independently on the same physical
system. A zero command replaces the hidden third motor. The score is mean
reward in the ten seconds after reversal. Fixed and temporary share the
same varied training objectives. Each row has 24 paired trials."""
    rows = data["channels"]
    yield channel_table(rows, "Fixed", "Temporary")
    yield "Changes in the temporary fit's advantage at fixed counts are computed within each life. Columns 30–35 are training seeds."
    yield seeds(data["effects"].items())
    yield """### Switching experience with the shared interface

The motion model receives the same targets, commands and current readings.
Only the preceding history changes. Each condition has 24 lives per route.
The paired difference uses early reward averaged over three returns.
The lab route starts on the arm. The generated route starts on the slide."""
    yield table(
        [
            "Route / updates",
            "Ordinary",
            "Mixed",
            "First A",
            "First B",
            "Return A",
            "Return B",
            "Return A again",
            "Gap",
            "Crashes",
        ],
        [
            [
                k,
                n(v["ordinary"]),
                n(v["mixed"]),
                *(n(v["visits"][i]["early"]) for i in (0, 1, 2, 4, 5)),
                n(v["gap"]),
                f"{v['crashes']:.2f}",
            ]
            for k, v in data["mixed"].items()
        ],
    )
    yield "First visits, individual returns, gaps and total crashes above use mixed training. Paired changes below compare mixed to ordinary training."
    yield seeds((k, v["comparison"]) for k, v in data["mixed"].items())
    yield """### Learning to weight sensor histories

These 24 new paired trials per layout compare the same temporary
readout before and after adding a shared trainable weight for each
signal's contribution. Each cell reports the last ten seconds after
reversal. The same transformation applies to all wires."""
    yield channel_table(data["relevance"], "Uniform", "Learned")
    yield "Within each life, average across both motor counts and all four bodies before comparing training seeds."
    yield seeds(data["gain_effects"].items())
    yield """### Does it matter which wire gets each weight?

Six fresh models have frozen weights. The temporary fit still changes
on each observation. The same trained network either uses the gain on
the corresponding sensor, gives all of them the mean gain or rotates
the gains to other wires. Each of the 24 instances averages the four
development families. The target reverses at ten seconds. The score
covers seconds 10–20. Only the units on the three extra readings change."""
    yield table(
        ["Extra readings", "Aligned", "Mean", "Rotated"],
        [[f"×{r['scale']:g}", *(n(r["scores"][k]) for k in ("aligned", "mean", "rotated"))] for r in data["alignment"]],
    )
    yield seeds(
        (f"×{r['scale']:g} vs {mode}", comparison)
        for r in data["alignment"]
        for mode, comparison in r["comparisons"].items()
    )


def training_units(data):
    yield """### Training with different units

These six new pairs of models have the same architecture and training
budget. Only the scale of the training readings changes. Each reversal
score averages the four development families in the final ten seconds.
Quarter divides the extras by four. Random changes all visible units.
The native scores average full 20-second visits without any change to
the public body. Both use frozen weights and update reward memory."""
    generated = data["units"]["generated"]
    native = data["units"]["native"]
    yield table(
        ["Test units", "Original training", "Varied units", "Change", "Wins"],
        [
            [k, n(r["original"]), n(r["varied"]), n(r["comparison"]["difference"]), wins(r["comparison"])]
            for k, r in generated.items()
        ],
    )
    yield table(
        ["Public body", "Zero", "Original training", "Varied units", "Change", "Wins", "Wins vs zero"],
        [
            [
                k,
                n(r["neutral"]),
                n(r["original"]),
                n(r["varied"]),
                n(r["comparison"]["difference"]),
                wins(r["comparison"]),
                wins(r["vs_neutral"]),
            ]
            for k, r in native.items()
        ],
    )
    yield "Mean paired differences compare varied units with the original training."
    yield seeds((k, row["comparison"]) for k, row in {**generated, **native}.items())


def joint(data):
    yield """### Learned memory for every wire

The [joint study](integration.md#can-one-learner-combine-recurrence-and-flexible-wiring)
uses the same physical episodes, batch schedule, optimizer and two-step
search for all four models. Fixed history has 4,010 parameters. The
slightly narrower recurrent version has 4,002. Switch means that whole
action and response suffixes have been exchanged between episodes.
Each condition uses 24 matched lives from six new initializations.

On the lab route A is the arm, B the planar drone and C the tracker.
On the generated route A slides, B collides and C rotates. The reward
is the mean of the first five seconds of each visit. Each return counts
once. Gap compares the three returns with copies that skipped other
bodies. Crashes are per two-minute lifetime. The neutral row is shared
between the two update rules."""
    for route, methods in data["joint"].items():
        for update, result in methods.items():
            yield f"#### {route.capitalize()} route · {update} weights"
            yield table(
                ["Memory", "Weights", "A", "B", "A again", "C", "B again", "A last", "Returns", "Gap", "Crashes"],
                [
                    [
                        name,
                        r["parameters"],
                        *(n(v["early"]) for v in r["visits"]),
                        n(r["return"]),
                        n(r["gap"]["difference"]),
                        f"{r['crashes']:.2f}",
                    ]
                    for name, r in result["models"].items()
                ],
            )
            yield "Each difference is the return reward of learned memory trained on switches minus the named comparison."
            yield seeds(result["comparisons"].items())


def channel_table(rows, first, second):
    return table(
        ["Body", "Readings / motors", first, second, "Difference", "Wins"],
        [
            [
                r["body"],
                f"{r['sensors']}/{r['motors']}",
                n(r["baseline"]),
                n(r["test"]),
                n(r["comparison"]["difference"]),
                wins(r["comparison"]),
            ]
            for r in rows
        ],
    )


def report(data):
    intro = """# Round 5 · All measurements

These tables are computed from the [saved trials](./data) by the
[report code](../../lab/continual/report.py). See the [decisions](README.md)
and [reproduction guide](reproduce.md). Higher reward is better within
a body. Lower prediction error and fewer crashes are better. A paired
win requires a strictly higher score. Each difference is computed before
rounding. The same starting weights serve several trials. Read the
training-seed columns as replications, without treating individual
decisions as independent evidence. The [additional experiments](comparisons.md)\ninclude the rover and new controls for memory, reward and prediction."""
    return (
        "\n\n".join(
            [intro, *memory(data), *control(data), *scale(data), *followups(data), *training_units(data), *joint(data)]
        )
        + "\n"
    )


def study_tables(data):
    """One block per test, additional panels stay next to their own reference."""
    blocks = [
        """# Further experiments · Paired measurements

The [study guide](README.md) and each prespecified protocol explain
the decisions. Each table uses a named reference. **Positive gain** means
more reward or less error and fewer crashes, as appropriate. For a cost
the gain is the reference value minus the test value. Each seed column
reports the average paired gain at one independent training initialization.

A paired win is strict. Panels of 24 or 48 trials have four or eight
trials per training seed. Source evaluations aggregate by seed, so
those rows use six comparisons. The [motor experiment](drives.md) and
[signal scale test](signal-scale.md) also compare six fits. Each fit uses
the same physical recordings for a given apparatus. A trial that combines
multiple bodies or visits counts only once. Values below are rounded after the comparisons.
The same measurement can appear under more than one reference."""
    ]

    def measured(value):
        return f"{value:.6f}".replace("-", "−")

    for key, study in data["studies"].items():
        blocks.append("## " + study["title"])
        blocks.append(
            f"{study['finding']}\n\n{study['method']} See the [design]({key}.md) and [raw trials](./data/{key}.json)."
        )
        if "diagnostics" in study:
            d = study["diagnostics"]
            blocks.append(d["description"])
            blocks.append(
                table(d["headers"], [[measured(x) if isinstance(x, float) else x for x in row] for row in d["rows"]])
            )
        if "selection" in study:
            decision = study["selection"]
            blocks.append("### Schedule decision")
            blocks.append(
                table(
                    ["Schedule", "Ordinary", "Delayed", "Mean", "Worst shortfall"],
                    [
                        [case, *(measured(r[k]) for k in ("arm", "delayed_arm", "mean", "shortfall"))]
                        for case, r in decision["cases"].items()
                    ],
                )
            )
            blocks.append(
                f"The rule selected **{decision['selected']}**. The next table compares cumulative squared "
                "error to predicting no motion, pooled separately for each body and forecast horizon. "
                "Below one is better than predicting no motion."
            )
            blocks.append(
                table(
                    ["Body", "Schedule", "100 ms", "200 ms", "400 ms", "800 ms"],
                    [
                        [body, name, *(measured(row[h]) for h in ("1", "2", "4", "8"))]
                        for body, methods in study["relative"].items()
                        for name, row in methods.items()
                    ],
                )
            )
        for part in study["panels"]:
            rows = part["rows"]
            base = part["base"]
            direction = "Lower" if part["lower"] else "Higher"
            ids = list(rows[base]["by_init"])
            blocks.append("### " + part["title"])
            blocks.append(f"{part['metric']}. {direction} is better. The reference is **{base}**.")
            blocks.append(
                table(
                    ["Method", "Mean", "Gain", "Wins", "Ties", *ids],
                    [
                        [
                            name,
                            measured(r["mean"]),
                            measured(r["gain"]) if name != base else "—",
                            wins(r) if name != base else "—",
                            r["ties"] if name != base else "—",
                            *(measured(r["by_init"][i]) if name != base else "—" for i in ids),
                        ]
                        for name, r in rows.items()
                    ],
                )
            )
    return "\n\n".join(blocks) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the published files differ from computed results")
    args = parser.parse_args()
    data = aggregate()
    for path, text in (
        (STATIC, serialize(data)),
        (FOLDER / "results.md", report(data)),
        (FOLDER / "comparisons.md", study_tables(data)),
    ):
        if args.check:
            if not path.is_file() or path.read_text() != text:
                raise SystemExit(f"Out of date: {path}")
        else:
            path.write_text(text)
        print(path.name)


if __name__ == "__main__":
    main()
