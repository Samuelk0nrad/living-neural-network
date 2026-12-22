"""Regenerate the matched decision, transfer, compute and safety tables from the published archives."""

import argparse

import numpy as np

from .. import latency_results, screen, transfer_check
from ..attention.scale_choice import table
from . import evaluate, model, results, study, validate

BASE = results.ORIGINAL
P = evaluate.PROTOCOL
NAMES = {
    BASE: "Original",
    "ridge": "Ridge",
    "window": "Window",
    "ridge-window": "Ridge + window",
    "slope": "Slope",
    "ridge-slope": "Ridge + slope",
    "window-slope": "Window + slope",
    "matched": "Matched",
    "local": "Local",
    "cross": "Cross",
    "matched-local": "Matched + local",
    "matched-cross": "Matched + cross",
    "old": "Round 8 driver",
    "stop-slope": "Stop slope",
    "stop-matched": "Stop matched",
    "stop-both": "Stop both",
    "anchored": "Anchored",
    "prior-local": "Prior local",
    "prior-cross": "Prior cross",
    "fit-local": "Fit local",
    "fit-cross": "Fit cross",
    "prior-pool": "Prior pool",
    **{
        prefix + k: label + title
        for prefix, label in (("", ""), ("prior-", "Prior · "), ("fit-", "Fit · "))
        for k, title in (("self", "Self"), ("uniform", "Uniform"), ("select", "Select"))
    },
}
BODIES = {
    "polar": "Polar arm",
    "arm": "Arm",
    "raw_drone": "Planar drone",
    "cartpole": "Cart",
    "tracker": "Tracker",
    "quad": "Quad",
    "rover": "Rover",
    "tray": "Tray",
    "crane": "Crane",
    "tanks": "Tanks",
    "wheel": "Wheel",
}
LINKS = "[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)"


def header(*columns):
    return [table(*columns), table("---", *(["---:"] * (len(columns) - 1)))]


def interval(row, field="delta", scale=6):
    return f"{row[field]:+.{scale}f} [{row['low']:+.{scale}f}, {row['high']:+.{scale}f}]"


def yn(condition):
    return "Yes" if condition else "No"


def contrast(k, ref):
    return f"{NAMES[k]} vs {NAMES[ref]}"


def decision_page(data):
    fresh = data["fresh"]
    x, delta = fresh["scores"], fresh["contrasts"]
    n = len(P.INITS) * P.LIVES * len(screen.BODIES) * 2 * 8
    stats = fresh["common"]
    lines = [
        "# What did the chosen command cost?",
        "",
        f"Every observer faced the same {n:,} decisions. Original drove. We measured",
        "each model’s choice before simulating any alternatives. The cost is",
        "the reward the best available command earned over 160 ms minus the",
        "reward the chosen command earned over the same time. Lower is better.",
        "All commands in the set were equally good in",
        f"{stats['flat']:.2%} of decisions. At least one choice caused a crash or fall in",
        f"{stats['failure']:.2%}. Random selection would cost {stats['random_regret']:.6f} on average,",
        f"always choosing zero would cost {stats['zero_regret']:.6f}. All decisions count.",
        "",
        "## Three planned comparisons",
        "",
        "Each change subtracts Original. Intervals use 20,000 paired resamples",
        "of twelve training seeds. Wins count lower cost by training seed.",
        "The one-sided sign test omits exact ties. Holm adjusts the three",
        "probabilities together. Intervals themselves are unadjusted.",
        "",
        *header("Model", "Cost", "Change [95% interval]", "Wins", "Sign p", "Holm p", "Passed"),
    ]
    for k in results.PRIMARY:
        check, row = fresh["tests"][k], delta[k, BASE]
        lines.append(
            table(
                NAMES[k],
                f"{x[k]['mean']['menu_regret']:.6f}",
                interval(row),
                f"{row['lower']}/12",
                f"{row['p']:.5f}",
                f"{check['holm']:.5f}",
                yn(check["primary"]),
            )
        )
    lines.extend(
        [
            "",
            "The test needs at least ten wins, an interval below zero and adjusted p",
            "at most 0.05. Crediting a gain to interactions also requires beating",
            "the Local model with the same parameter count. For the combination",
            "we also compare with each change in isolation. See the controls below.",
            "A complete control recommendation requires [whole visits](visits.md).",
            "",
            "## What the models chose",
            "",
            "The two timing columns give the cost at each motor delay. Best counts",
            "any tied optimum. Best when different excludes decisions where all",
            "commands tied. Rank compares pairs and gives half credit to ties.",
            "",
            *header("Training", "Cost", "0 ms", "40 ms", "Best", "Best when different", "Rank"),
        ]
    )
    for k, item in x.items():
        m = item["mean"]
        lines.append(
            table(
                NAMES[k],
                f"{m['menu_regret']:.6f}",
                *(f"{v:.6f}" for v in item["timing"].values()),
                f"{m['best_rate']:.2%}",
                f"{item['hit']:.2%}" if item["hit"] is not None else "—",
                f"{m['rank']:.2%}",
            )
        )
    lines.extend(
        [
            "",
            "## Which setting helped?",
            "",
            "The first three rows average each training change over all four",
            "settings of the other two switches. Below them, each pair differs",
            "by one setting or compares a recipe with Original. A positive",
            "number in the last column means the candidate could cost more",
            "after excluding just one body. These are diagnostic comparisons.",
            "",
            *header(
                "Change",
                "Cost difference [95% interval]",
                "Lower cost",
                "Lowest after omission",
                "Highest after omission",
            ),
        ]
    )
    for k, row in fresh["effects"].items():
        lines.append(table(NAMES[k] + " on average", interval(row), f"{row['lower']}/12", "—", "—"))
    for (k, ref), row in delta.items():
        omitted = row["omitting"].values()
        lines.append(
            table(contrast(k, ref), interval(row), f"{row['lower']}/12", f"{min(omitted):+.6f}", f"{max(omitted):+.6f}")
        )
    lines.extend(
        [
            "",
            "## Where did choices change?",
            "",
            "Difference in cost against Original on each main body. The first",
            "row gives Original’s absolute cost. Negative changes save reward.",
            "",
            *header("Training", *(BODIES[b] for b in screen.BODIES)),
        ]
    )
    for k, row in x.items():
        cells = (
            [f"{v.mean():.5f}" for v in row["body"].values()]
            if k == BASE
            else [f"{v:+.5f}" for v in delta[k, BASE]["body"].values()]
        )
        lines.append(table(NAMES[k], *cells))
    lines.extend(
        [
            "",
            "## Did the forecasts improve?",
            "",
            "The first two errors are root mean squared errors in movement",
            "and reward relative to zero drive. True endpoints replaces predicted",
            "readings with actual readings at 80 and 160 ms for a second ranking.",
            "The controller never gets these readings before acting. No failures",
            "excludes sets where any alternative failed. Both cost columns use",
            "the same 160 ms reward. Other diagnostics include every set.",
            "",
            *header(
                "Training",
                "Movement error",
                "Reward gap error",
                "Cost with true endpoints",
                "Cost with no failures",
                "Predicted minus earned",
            ),
        ]
    )
    for k, row in x.items():
        m = row["mean"]
        lines.append(
            table(
                NAMES[k],
                f"{np.sqrt(m['motion_mse']):.6f}",
                f"{np.sqrt(m['reward_mse']):.6f}",
                f"{m['endpoint_regret']:.6f}",
                f"{m['no_failure_regret']:.6f}",
                f"{m['optimism']:+.6f}",
            )
        )
    lines.extend(
        [
            "",
            "[All measurements](data/decisions.json) · [Round 8 replay](bridge.md) · [Complete visits](visits.md)",
            "",
            LINKS,
        ]
    )
    return lines


def bridge_page(data):
    past = data["bridge"]
    scores = past["scores"]
    lines = [
        "# Replaying the previous decision test",
        "",
        "We ran the original Round 8 drivers again on starts 110000–110095.",
        "The old drivers’ full visits, all shared measurements and all ten",
        "choice and prediction statistics matched the [published records](../round-8/fresh-decisions.md)",
        "exactly. Each new network observes the old driver trained with a",
        "seed 100 lower. This check reuses the same twelve new model fits.",
        "",
        "The two changes below have different references. The first compares",
        "with the original Round 8 driver. The second keeps the training seed fixed",
        "and changes only the training recipe. Lower cost is better. The interval",
        "uses 20,000 paired resamples of twelve training seeds.",
        "",
        *header(
            "Observer",
            "Cost",
            "Change vs Round 8",
            "Change vs new Original [95% interval]",
            "Wins vs new Original",
            "True endpoints",
        ),
    ]
    for k in ("old", *model.CASES):
        m = scores[k]["mean"]
        a = None if k == "old" else past["contrasts"][k, "old"]
        b = past["contrasts"].get((k, BASE))
        lines.append(
            table(
                NAMES[k],
                f"{m['menu_regret']:.6f}",
                "—" if a is None else f"{a['delta']:+.6f}",
                interval(b) if b else "—",
                f"{b['lower']}/12" if b else "—",
                f"{m['endpoint_regret']:.6f}",
            )
        )
    lines.extend(["", "[Recorded observations](data/bridge.json) · [New starts](decisions.md)", "", LINKS])
    return lines


def body_page(data, *, followup=None, names=NAMES, column="Training"):
    full = data["driving"]
    scores = full["scores"]
    lines = [
        "# Full visits by body, delay and goal"
        if not followup
        else f"# {followup.capitalize()} study · visits by body, delay and goal",
        "",
        "These tests use the same starting states for each model and let the",
        "controller steer for itself every 80 ms. Each cell below gives",
        "a mean reward across twelve fits with eight visits each. Larger is",
        "better. At delay onset only the final ten seconds count.",
        "The extra four mechanisms are excluded from the main average.",
        "",
    ]
    for body_group in (screen.BODIES, tuple(b for b in P.BODIES if b not in screen.BODIES)):
        lines.extend(["## Main seven bodies" if body_group == screen.BODIES else "## Additional transfer bodies", ""])
        for condition, prefix in (
            ("Ordinary", ""),
            ("40 ms", "delayed_"),
            ("60 ms", "long_"),
            ("60 ms begins halfway", "change_"),
        ):
            lines.extend(["### " + condition, "", *header(column, *(BODIES[b] for b in body_group))])
            for k, row in scores.items():
                lines.append(table(names[k], *(f"{row[prefix + b]:+.4f}" for b in body_group)))
            lines.append("")
    lines.extend(
        [
            "## Changes in goals and motors",
            "",
            "Feedback compares the same target under correct and mismatched",
            "reward signals. Early and late are the first two and last ten",
            "seconds after changing the motor wiring. Tanks after uses the",
            "second half of the ordinary tank visit. These are separate tests.",
            "",
            *header(
                column, "Ring", "Feedback", "Reversed", "Moving", "Feedback on moving", "Early", "Late", "Tanks after"
            ),
        ]
    )
    for k, row in scores.items():
        lines.append(
            table(
                names[k],
                *(
                    f"{row[metric]:+.4f}"
                    for metric in (
                        "ring",
                        "feedback",
                        "reversal",
                        "moving",
                        "moving_benefit",
                        "early",
                        "late",
                        "tanks_after",
                    )
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Paired changes on each goal",
            "",
            "Both runs start with the same generated body and the same sequence",
            "of possible commands. On Ring the goal is a fixed distance from the",
            "center. For Ring and Moving we score each goal twice. First give",
            "the controller the correct feedback. Then give it feedback for",
            "reaching the center. The first score minus the second tells us how",
            "much the correct feedback helped. On Reversed the target changes",
            "sign halfway through a visit. All five scores use the last ten seconds.",
            "",
            "Each row subtracts the second score from the first within each",
            "seed before averaging. A positive change is better. Brackets give",
            "descriptive 95% intervals from",
            "20,000 paired resamples of twelve training seeds. Parentheses",
            "count fits with a higher score. These are secondary outcomes.",
            "",
            *header("Comparison", "Ring", "Ring feedback", "Reversed", "Moving", "Moving feedback"),
        ]
    )
    for (k, ref), paired in full["contrasts"].items():
        lines.append(
            table(
                f"{names[k]} vs {names[ref]}",
                *(
                    f"{interval(paired[m], 'gain', 5)} ({paired[m]['positive']})"
                    for m in ("ring", "feedback", "reversal", "moving", "moving_benefit")
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Crashes and falls",
            "",
            "Each cell counts planar drone crashes / cart falls / quad crashes across",
            "96 starts for each body. A single visit can have several failures.",
            "The last column counts both halves of the surprise-delay visit.",
            "",
            *header(column, "Ordinary", "40 ms", "60 ms", "60 ms begins halfway"),
        ]
    )
    for k, row in full["failures"].items():
        lines.append(
            table(
                names[k],
                *(
                    " / ".join(str(row[prefix + b]) for b in transfer_check.FAILURES)
                    for prefix in ("", "delayed_", "long_", "change_")
                ),
            )
        )
    destination = (
        f"[All visits](data/{followup}.json) · [Follow-up results]({followup}.md)"
        if followup
        else "[All visits](data/visits.json) · [Paired changes](visits.md)"
    )
    lines.extend(["", destination, "", LINKS])
    return lines


def name_field(field):
    return BODIES.get(field, latency_results.NAMES.get(field, "Tanks after" if field == "tanks_after" else field))


def visit_page(data):
    full = data["driving"]
    lines = [
        "# Can the model turn choices into better visits?",
        "",
        "Every model drives from the same 96 starts on each body. It compares",
        "5,000 proposed commands for 250 decisions over 20 simulated seconds.",
        "Larger rewards are better. The first four columns average the main",
        "seven bodies. The surprise delay begins at 10 seconds, and we score",
        "the second half. Each failure column sums events from 96 ordinary",
        "visits, including repeated events.",
        "",
        *header("Model", "Ordinary", "40 ms", "60 ms", "Surprise", "Planar crashes", "Cart falls", "Quad crashes"),
    ]
    for k, x in full["scores"].items():
        lines.append(
            table(
                NAMES[k],
                *(f"{x[field]:+.5f}" for field in ("main", "delayed", "long", "change")),
                *(full["failures"][k][b] for b in transfer_check.FAILURES),
            )
        )
    lines.extend(
        [
            "",
            "## What rules out a recommendation?",
            "",
            "An improvement needs positive mean reward changes and at least",
            "ten winning fits out of twelve at both ordinary and 40 ms timing.",
            "A loss on a protected measure in ten or more fits with a negative",
            "mean vetoes a change. So does any increase in a category of",
            "ordinary failures. Each row compares with Original. This test",
            "does not choose a checkpoint for deployment.",
            "",
            *header("Model", "Ordinary wins", "40 ms wins", "Protected losses", "More failures", "Visit pass"),
        ]
    )
    for k in tuple(P.CASES)[1:]:
        c = full["checks"][k, BASE]
        m = full["contrasts"][k, BASE]
        lines.append(
            table(
                NAMES[k],
                m["main"]["positive"],
                m["delayed"]["positive"],
                *((", ".join(name_field(v) for v in c[z]) or "—") for z in ("losses", "increased")),
                yn(c["promote"]),
            )
        )
    lines.extend(
        [
            "",
            "## Paired differences",
            "",
            "Subtract the reference on the same fit and start. Each interval",
            "uses 20,000 paired resamples of twelve training seeds. Wins count",
            "training seeds with higher reward. The first three rows average",
            "over the four paired settings of the other two switches.",
            "",
            *header("Change", "Ordinary [95% interval]", "Wins", "40 ms [95% interval]", "Wins"),
        ]
    )
    for k, c in full["effects"].items():
        lines.append(
            table(
                NAMES[k] + " on average",
                interval(c["main"], scale=5),
                c["main"]["higher"],
                interval(c["delayed"], scale=5),
                c["delayed"]["higher"],
            )
        )
    for (k, ref), c in full["contrasts"].items():
        lines.append(
            table(
                contrast(k, ref),
                interval(c["main"], "gain", 5),
                c["main"]["positive"],
                interval(c["delayed"], "gain", 5),
                c["delayed"]["positive"],
            )
        )
    lines.extend(
        [
            "",
            "[Results by body](transfer.md) · [All visits](data/visits.json) · [Identical decisions](decisions.md)",
            "",
            LINKS,
        ]
    )
    return lines


def training_page(data, raw):
    t = raw["training"][0]["time"]
    lines = [
        "# What each model used to learn",
        "",
        f"All {len(raw['training'])} fits used one {t['device']} running PyTorch {t['torch']}",
        f"with CUDA {t['cuda']}. The same twelve seeds generated the same 32,768",
        "trajectories and 262,144 two-command examples per fit. All variants",
        "use 8,192 updates of 256 examples. The full training data contain",
        "eighteen past reward records, including padding. Models using only",
        "the last eight see exactly the original examples.",
        "",
        "Setup includes transfer and graph capture. Train measures the updates.",
        "Both give the median across twelve fits and exclude world generation.",
        "Memory gives the largest peak framework allocation during any one fit.",
        "Other CPU work ran concurrently. These are descriptive estimates.",
        "The last column is mean training loss over the final 1,024 updates.",
        "A model can have lower loss and still choose worse actions.",
        "",
        *header(
            "Training", "Weights", "Ridge", "Adaptive", "Slope", "Features", "Setup (s)", "Train (s)", "MiB", "Loss"
        ),
    ]
    for k, x in data["timing"].items():
        r = model.CASES[k]
        lines.append(
            table(
                NAMES[k],
                f"{r.parameters:,}",
                r.ridge,
                yn(r.window),
                yn(r.slope),
                r.features,
                f"{x['setup']:.2f}",
                f"{x['train']:.2f}",
                f"{x['bytes'] / 2**20:.1f}",
                f"{x['loss']:.6f}",
            )
        )
    lines.extend(
        [
            "",
            "All models run the same calibrated adaptive estimator in the live test.",
            "The training options above change which operations the model learns",
            "through. They never assign names or functions to sensor inputs.",
            "",
            "[Full training records and timings](data/visits.json) · [Choices](decisions.md)",
            "",
            LINKS,
        ]
    )
    return lines


def followup_table(data, roles):
    x = data["fresh"]["scores"]
    control = data["driving"]
    lines = [
        *header("Model", "Cost", "True endpoints", "Best when different", "Ordinary", "40 ms", "Failures", "Seconds"),
    ]
    for k in roles:
        s = x[k]
        m = control["scores"][k]
        failure = " / ".join(str(control["failures"][k][b]) for b in transfer_check.FAILURES)
        lines.append(
            table(
                NAMES[k],
                f"{s['mean']['menu_regret']:.6f}",
                f"{s['mean']['endpoint_regret']:.6f}",
                f"{s['hit']:.2%}",
                f"{m['main']:+.5f}",
                f"{m['delayed']:+.5f}",
                failure,
                f"{data['timing'][k]['train']:.2f}",
            )
        )
    return lines


def calibration_page(data):
    fresh = data["fresh"]
    x, delta = fresh["scores"], fresh["contrasts"]
    control = data["driving"]
    lines = [
        "# What happened when we blocked a gradient?",
        "",
        "These seven models trained independently of the first comparison.",
        "They used seeds 920–931. Each faced the same 10,752 decisions on",
        "starts 144000–144095, then drove its own visits. All seven have",
        "4,073 parameters. Every one uses the complete adaptive rule live.",
        "",
        "Stop slope and Stop matched hold the calibration fraction fixed",
        "when computing derivatives. Stop both also holds the mixing weight",
        "fixed. Their forward values at fixed parameters remain identical",
        "to Slope or Matched. Anchored takes one update on the average of",
        "the Original and Matched losses on the same examples.",
        "",
        "## Choices and visits",
        "",
        "Lower costs are better. The true-endpoint diagnostic supplies the",
        "actual future observations after the model commits its choice.",
        "Higher visit rewards are better. Failures count planar crashes /",
        "cart falls / quad crashes at ordinary timing. Seconds are median",
        "GPU train times excluding setup and world generation.",
        "",
        *followup_table(data, model.CALIBRATION),
    ]
    for name, title, description in (
        (
            "recovery",
            "Does blocking the gradient or adding a second loss help?",
            "Each row uses the training control specified in advance. Stop both is compared with Stop matched to isolate the mixing derivative.",
        ),
        (
            "replacement",
            "Does it improve on Original?",
            "A recovery can still leave the model worse than Original. We test replacement separately.",
        ),
    ):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                description,
                "Each change subtracts the reference. Negative saves reward.",
                "We resampled whole training fits 20,000 times. Wins count lower cost by training fit.",
                "Holm adjusts the sign tests within this table. The decision test needs",
                "a negative interval, at least ten wins and adjusted p at most 0.05.",
                "",
                *header(
                    "Change", "Cost difference [95% interval]", "Wins", "Holm p", "Decision pass", "Worst omission"
                ),
            ]
        )
        for k, r in fresh["tests"][name].items():
            ref = r["reference"]
            d = delta[k, ref]
            lines.append(
                table(
                    contrast(k, ref),
                    interval(d),
                    f"{d['lower']}/12",
                    f"{r['holm']:.5f}",
                    yn(r["passed"]),
                    f"{max(d['omitting'].values()):+.6f}",
                )
            )
    lines.extend(
        [
            "",
            "## All contrasts and visit checks",
            "",
            "Positive changes in either visit column earned more reward.",
            "Parentheses give how many of the twelve fits earned more. Each",
            "check compares with the stated reference under the full",
            "[driving rules](protocol.md). Increased failures use ordinary timing.",
            "",
            *header(
                "Contrast",
                "Cost change",
                "Ordinary [95% interval] (wins)",
                "40 ms [95% interval] (wins)",
                "Protected losses",
                "More failures",
                "Visit pass",
            ),
        ]
    )
    for (k, ref), v in control["contrasts"].items():
        check = control["checks"][k, ref]
        lines.append(
            table(
                contrast(k, ref),
                f"{delta[k, ref]['delta']:+.6f}",
                *(f"{interval(v[metric], 'gain', 5)} ({v[metric]['positive']})" for metric in ("main", "delayed")),
                *((", ".join(name_field(b) for b in check[field]) or "—") for field in ("losses", "increased")),
                yn(check["promote"]),
            )
        )
    lines.extend(
        [
            "",
            "## What if we bypass calibration at inference?",
            "",
            "Each diagnostic observer uses the exact same weights as its",
            "partner. Both use the same history and forecast the same movements.",
            "We bypassed only the slope adjustment, including in the regressions",
            "used to weight the two histories. These extra observers never drove.",
            "A negative change means skipping the adjustment reduced cost.",
            "",
            *header(
                "Training",
                "Live cost",
                "Without slope",
                "Change [95% interval]",
                "Lower cost",
                "True endpoints without slope",
            ),
        ]
    )
    for k in model.CALIBRATION:
        alt = evaluate.BYPASS + k
        d = delta[alt, k]
        lines.append(
            table(
                NAMES[k],
                f"{x[k]['mean']['menu_regret']:.6f}",
                f"{x[alt]['mean']['menu_regret']:.6f}",
                interval(d),
                d["lower"],
                f"{x[alt]['mean']['endpoint_regret']:.6f}",
            )
        )
    lines.extend(
        [
            "",
            "[Follow-up design](calibration-protocol.md) · [When calibration switches off](saturation.md) · [Transfer and failures](calibration-transfer.md) · [Recorded choices](data/calibration-decisions.json) · [Recorded visits](data/calibration.json)",
            "",
            LINKS,
        ]
    )
    return lines


def sensor_page(data):
    lines = [
        "# In which part of the estimator do interactions help?",
        "",
        "These eight recipes trained on seeds 940–951. Original drove the",
        "10,752 paired decisions on starts 148000–148095. Lower cost means",
        "less missed reward. For the complete visits each model drove",
        "independently, and larger reward is better.",
        "",
        "Prior changes the features that predict reward before correction.",
        "Fit changes only the features used by the local regression.",
        "Cross and Local alone change both. Local uses the same sensor.",
        "Cross uses the other sensors. Pool transforms the shared summary",
        "of all sensors. Every variant except Original adds 576 weights.",
        "All eight have the same adaptation rule at deployment.",
        "",
        *followup_table(data, model.INTERACTIONS),
    ]
    return lines + interaction_details(data, "sensors", model.INTERACTIONS, "sensor", "Local")


def selection_page(data):
    lines = [
        "# Can the model learn which sensors matter to each other?",
        "",
        "These ten models trained from seeds 960–971. Original drove the",
        "10,752 paired decisions on starts 152000–152095. Lower cost means",
        "less reward missed per decision. Each network also drove full",
        "visits, where higher reward is better.",
        "",
        "Self uses only its own reading. Uniform averages the other readings.",
        "Select learns a separate weight for each other reading. All three",
        "use 576 extra weights and the same projection. Prior changes only",
        "the starting prediction. Fit changes only how the correction compares",
        "sensor readings. Names without a prefix change both.",
        "",
        *followup_table(data, model.SELECTION),
        "",
        "## Did the learned weights matter at inference?",
        "",
        "Freeze each Select network and force all other sensors to have",
        "equal weight at prediction time. Keep every learned feature and",
        "all motion forecasts. A negative change favors removing selection.",
        "These diagnostic copies did not drive. Uniform in the main table",
        "trained with equal weights from the beginning.",
        "",
        *header("Model", "Cost", "Forced equal", "Difference [95% interval]", "Better with equal weights"),
    ]
    fresh = data["fresh"]
    for k in results.SELECTION_CONTROLS:
        alt = evaluate.EQUAL + k
        d = fresh["contrasts"][alt, k]
        lines.append(
            table(
                NAMES[k],
                *(f"{fresh['scores'][key]['mean']['menu_regret']:.6f}" for key in (k, alt)),
                interval(d),
                d["lower"],
            )
        )
    lines.extend(["", "[Time per decision on four layouts](selection-times.md)"])
    return lines + interaction_details(data, "selection", model.SELECTION, "selection", "Self and Uniform")


def interaction_details(data, name, roles, protocol, controls):
    fresh = data["fresh"]
    delta = fresh["contrasts"]
    control = data["driving"]
    lines = []
    lines.extend(
        [
            "",
            "Failures are ordinary planar crashes / cart falls / quad crashes.",
            "Seconds give the median GPU time for 8,192 updates excluding setup.",
            "",
            "## Three planned checks against Original",
            "",
            "Negative changes save reward. The sign tests adjust for three",
            f"comparisons using Holm. A gain also needs to beat {controls}",
            "at the same size. The last column gives the largest",
            "mean cost difference when leaving out one body at a time.",
            "",
            *header(
                "Change",
                "Cost difference [95% interval]",
                "Wins",
                "Holm p",
                "Beat Original",
                "Beat " + controls,
                "Worst omission",
            ),
        ]
    )
    for k, check in fresh["tests"].items():
        d = delta[k, BASE]
        lines.append(
            table(
                NAMES[k],
                interval(d),
                f"{d['lower']}/12",
                f"{check['holm']:.5f}",
                yn(check["primary"]),
                yn(all(check["controls"].values())),
                f"{max(d['omitting'].values()):+.6f}",
            )
        )
    lines.extend(
        [
            "",
            "## All paired comparisons",
            "",
            "Cost wins count fits that missed less reward. Visit wins count",
            "fits that earned higher reward. Each check resamples twelve",
            "paired fits 20,000 times and uses the stated reference.",
            "Visit pass also requires no consistent protected loss or extra",
            "ordinary failures. Diagnostics cannot qualify a new treatment.",
            "",
            *header(
                "Contrast",
                "Cost difference [95% interval]",
                "Wins",
                "Ordinary [95% interval]",
                "Wins",
                "40 ms [95% interval]",
                "Wins",
                "Visit pass",
            ),
        ]
    )
    for (k, ref), v in control["contrasts"].items():
        d = delta[k, ref]
        lines.append(
            table(
                contrast(k, ref),
                interval(d),
                d["lower"],
                interval(v["main"], "gain", 5),
                v["main"]["positive"],
                interval(v["delayed"], "gain", 5),
                v["delayed"]["positive"],
                yn(control["checks"][k, ref]["promote"]),
            )
        )
    lines.extend(
        [
            "",
            "## What changed on each body?",
            "",
            "Differences in missed reward against Original. Negative saves reward.",
            "",
            *header("Training", *(BODIES[b] for b in screen.BODIES)),
        ]
    )
    for k in tuple(roles)[1:]:
        lines.append(table(NAMES[k], *(f"{v:+.5f}" for v in delta[k, BASE]["body"].values())))
    lines.extend(
        [
            "",
            *choice_scale(fresh, "fit-select" if name == "selection" else "fit-cross"),
            "",
            f"[Follow-up design]({protocol}-protocol.md) · [Transfer and failures]({name}-transfer.md) · [Recorded choices](data/{name}-decisions.json) · [Recorded visits](data/{name}.json)",
            "",
            LINKS,
        ]
    )
    return lines


def relative_costs(group):
    """Scale each body's mean regret by its own random baseline, for interpretation only."""
    baseline = {b: menu["random_regret"] for b, menu in group["menus"].items()}
    # A completely tied body cannot define a scale. Never silently omit one.
    if min(baseline.values()) <= 0:
        return None
    return {
        name: {b: np.mean(row["body"][b]) / cost for b, cost in baseline.items()}
        for name, row in group["scores"].items()
    }


def choice_scale(primary, key, transfer=None):
    """Describe how much the scale of native rewards varies, outside the decision tests."""
    label = NAMES[key]
    groups = {"Main seven": primary}
    if transfer is not None:
        groups["Four transfer"] = transfer
    lines = [
        "## How much does a mistake cost on each body?",
        "",
        "These descriptive checks help interpret the absolute differences.",
        "Random is the expected cost of choosing uniformly from the same",
        "menu. Tied is the fraction where every choice earned the same",
        "reward. The last two columns compare mean cost with random choice.",
        "A negative number means less reward missed than a random choice.",
        "These are short choices on fixed histories. Random never drives.",
        "",
        *header("Body", "Random", "Tied", "Original − random", f"{label} − random"),
    ]
    for group in groups.values():
        for body, menu in group["menus"].items():
            baseline = menu["random_regret"]
            lines.append(
                table(
                    BODIES[body],
                    f"{baseline:.6f}",
                    f"{menu['flat']:.2%}",
                    *(f"{group['scores'][role]['body'][body].mean() - baseline:+.6f}" for role in (BASE, key)),
                )
            )
    lines.extend(
        [
            "",
            "### How sensitive is the result to the reward scale?",
            "",
            "We added this descriptive check after seeing the results. Divide",
            "each model’s mean missed reward on a body by Random on that body,",
            "then average the ratios with equal weight per body. A score of",
            "1 matches random choice. Lower is better. Small denominators can",
            "magnify small absolute changes. The last two columns leave out",
            "one body at a time to show that sensitivity. The original",
            "decision and driving tests still use the simulator’s reward units.",
            "",
            *header(
                "Bodies",
                "Model",
                "Scaled cost",
                "Change vs Original",
                "Lowest change after omission",
                "Highest change after omission",
            ),
        ]
    )
    for name, group in groups.items():
        ratios = relative_costs(group)
        if ratios is None:
            lines.append(table(name, "Undefined with a zero random cost", "—", "—", "—", "—"))
            continue
        for role, by_body in ratios.items():
            if role.startswith(evaluate.EQUAL):
                continue  # Exclude diagnostic copies that never drive.
            delta = np.array([v - ratios[BASE][b] for b, v in by_body.items()])
            omitted = (delta.sum() - delta) / (len(delta) - 1)
            changes = [f"{v:+.6f}" for v in (delta.mean(), omitted.min(), omitted.max())] if role != BASE else ["—"] * 3
            lines.append(table(name, NAMES[role], f"{np.mean(list(by_body.values())):.6f}", *changes))
    return lines


def replication_page(data):
    main, held, drive = data["fresh"], data["transfer"], data["driving"]
    k = "fit-cross"
    check = main["tests"][k]
    contrast_main = main["contrasts"][k, BASE]
    repeat = check["attributed"]
    transfer = results.reliable(held["contrasts"][k, BASE])
    lines = [
        "# Does the correction-only result repeat?",
        "",
        "These models used training seeds 980–991 and starts 156000–156095.",
        "The single candidate, Fit cross, lets readings interact only in",
        "the fitted reward correction. It must beat both Original and the",
        "same-size Fit local control on the seven main bodies.",
        "",
        f"- Passed the primary decision test against Original — **{yn(check['primary'])}**. One-sided sign p = {check['holm']:.5f}.",
        f"- Also beat the size control under the decision rule — **{yn(repeat)}**.",
        f"- Retained a negative mean difference after every single omission — **{yn(max(contrast_main['omitting'].values()) < 0)}**.",
        f"- Passed the independent driving requirements against Original — **{yn(drive['checks'][k, BASE]['promote'])}**.",
        f"- Passed the separate four-body transfer check against Original — **{yn(transfer)}**.",
        "",
        "## Missed reward and full visits",
        "",
        "Lower missed reward is better. Higher visit rewards are better.",
        "Failures count ordinary planar crashes / cart falls / quad crashes.",
        "Seconds are median GPU training times excluding data and setup.",
        "",
        *followup_table(data, drive["scores"]),
        "",
        "## Did the improvement extend beyond the reaching arm?",
        "",
        "The main test uses 10,752 choices, and the transfer check uses",
        "6,144 additional choices. Each set uses its own Original visits.",
        "Intervals use 20,000 paired resamples of twelve training seeds.",
        "Wins count training pairs with less missed reward. Negative saves",
        "reward. Omitting the arm is a diagnostic on the other six main bodies.",
        "",
        *header("Bodies", "Comparison", "Change [95% interval]", "Wins"),
    ]
    for name, group in (("Main seven", main), ("Four transfer", held)):
        for (role, ref), row in group["contrasts"].items():
            lines.append(table(name, contrast(role, ref), interval(row), row["lower"]))
    draws = results.resample(range(12), 9817)
    by_body = main["scores"][k]["body"]
    differences = [v - main["scores"][BASE]["body"][b] for b, v in by_body.items() if b != "arm"]
    omitted = results.estimate(np.mean(differences, axis=0), draws)
    lines.append(table("Main without arm", contrast(k, BASE), interval(omitted), omitted["lower"]))
    lines.extend(
        [
            "",
            "Wins are paired wins for Fit cross over Original. Change if omitted",
            "removes that body from its own seven-body or four-body group.",
            "",
            *header("Body", "Original", "Fit local", "Fit cross", "Change vs Original", "Wins", "Change if omitted"),
        ]
    )
    for name, group in (("Main seven", main), ("Four transfer", held)):
        change = group["contrasts"][k, BASE]
        for b, cost in change["body"].items():
            lines.append(
                table(
                    BODIES[b],
                    *(f"{v['body'][b].mean():.6f}" for v in group["scores"].values()),
                    f"{cost:+.6f}",
                    int((group["scores"][k]["body"][b] < group["scores"][BASE]["body"][b]).sum()),
                    f"{change['omitting'][b]:+.6f}",
                )
            )
        lines.append(
            table(
                name,
                *(f"{v['mean']['menu_regret']:.6f}" for v in group["scores"].values()),
                f"{change['delta']:+.6f}",
                change["lower"],
                "—",
            )
        )
    lines.extend(
        [
            "",
            *choice_scale(main, k, held),
            "",
            "## Reward changes when each model drives",
            "",
            "Higher is better. Parentheses give winning training pairs out of twelve.",
            "",
            *header(
                "Comparison",
                "Ordinary [95% interval]",
                "40 ms [95% interval]",
                "Protected losses",
                "More failures",
                "Visit pass",
            ),
        ]
    )
    for (role, ref), row in drive["contrasts"].items():
        c = drive["checks"][role, ref]
        lines.append(
            table(
                contrast(role, ref),
                *(f"{interval(row[t], 'gain', 5)} ({row[t]['positive']})" for t in ("main", "delayed")),
                *((", ".join(name_field(b) for b in c[field]) or "—") for field in ("losses", "increased")),
                yn(c["promote"]),
            )
        )
    lines.extend(
        [
            "",
            "[Replication design](replication-protocol.md) · [Full visits](replication-transfer.md) · [Earlier study](sensors.md)",
            "",
            "[Main choices](data/replication-decisions.json) · [Transfer choices](data/replication-transfer.json) · [Training and visits](data/replication.json)",
            "",
            LINKS,
        ]
    )
    return lines


def pages(summary, raw):
    name = raw["study"]
    if name != "adaptation":
        page = {
            "calibration": calibration_page,
            "sensors": sensor_page,
            "selection": selection_page,
            "replication": replication_page,
        }[name]
        return {f"{name}.md": page(summary), f"{name}-transfer.md": body_page(summary, followup=name)}
    return {
        "decisions.md": decision_page(summary),
        "bridge.md": bridge_page(summary),
        "visits.md": visit_page(summary),
        "transfer.md": body_page(summary),
        "training.md": training_page(summary, raw),
    }


def render(summary, raw, check=False):
    for file, lines in pages(summary, raw).items():
        path = study.FOLDER / file
        output = "\n".join(lines) + "\n"
        if check:
            if output != path.read_text():
                raise ValueError(f"{path} differs from the records")
        else:
            path.write_text(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the published tables")
    parser.add_argument("--cohort", choices=study.COHORTS, default="adaptation")
    args = parser.parse_args()
    p = evaluate.Protocol(args.cohort, "original")
    raw, rows, observations = validate.read(p=p)
    summary = results.summarize(raw, rows, observations, p)
    render(summary, raw, args.check)
    print("Passing both the decision and the driving tests", summary["qualified"])
