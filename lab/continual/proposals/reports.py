"""Recreate the numerical chapters and dashboard directly from the saved evidence."""

import argparse
import csv
import io
import json
from itertools import product

import numpy as np

from ..attention import model_latency
from . import (
    analysis,
    budget,
    cable,
    fit,
    followup,
    headroom,
    live_files,
    paired,
    selection,
    spec,
    timing,
    visits,
)
from .analysis import BODIES, COUNTED, LABELS, paired_score

LINKS = "[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)"
ORDINARY = {"raw_drone": "Drone crashes", "cartpole": "Pole falls", "quad": "Quadcopter crashes"}
NAMES = {
    "both": "Both delays",
    "main": "Ordinary motors",
    "delayed": "40 ms delay",
    "long": "60 ms delay",
    "change": "Hidden 60 ms delay, final 10 s",
    "effect": "Change cost relative to ordinary",
    "transfer_both": "Four transfer bodies, both delays",
    "tanks_after": "Tanks after target swap",
    "ring": "Ring target",
    "feedback": "Benefit of own feedback",
    "reversal": "Reversed target",
    "moving": "Moving target",
    "moving_benefit": "Moving target feedback",
    "early": "Motor reversal, first 2 s",
    "late": "Motor reversal, final 10 s",
    **BODIES,
}


def signed(x):
    return f"{x:+.6f}".replace("-", "−")


def value(x):
    return f"{x:.6f}".replace("-", "−")


def bounds(r):
    return f"[{signed(r['low'])}, {signed(r['high'])}]"


def result(r):
    return [signed(r["gain"]), bounds(r), str(r["positive"]) + "/12"]


def table(head, rows, left=1):
    def line(cells):
        cells = list(map(str, cells))
        if len(cells) != len(head):
            raise ValueError(f"Different table widths for {head} and {cells}")
        return "| " + " | ".join(cells) + " |"

    return "\n".join([line(head), line(["---"] * left + ["---:"] * (len(head) - left)), *map(line, rows)])


def page(title, *parts):
    return "\n\n".join(["# " + title, LINKS, *parts]) + "\n"


def room():
    with np.load(headroom.OUTPUT, allow_pickle=False) as data:
        summary = headroom.summary(data)
        best, picked = headroom.verify(data)
    names = {"Main": "Main seven", "Transfer": "Transfer four", **BODIES}
    rows = []
    for name, r in summary.items():
        rows.append(
            [
                names[name],
                f"{r['count']:,}",
                value(r["ranking"]),
                signed(r["options"][1]),
                signed(r["gained"][1]),
                signed(r["options"][2]),
                signed(r["gained"][2]),
                f"{r['wins']}/12",
            ]
        )
    effect = paired_score(picked[:, :7, ..., 2], picked[:, :7, ..., 0])
    available = paired_score(best[:, :7, ..., 2], best[:, :7, ..., 0])
    main = summary["Main"]
    return page(
        "How much does the original sampler leave out?",
        f"**The model captured {100 * effect['gain'] / available['gain']:.1f}% of the improvement available from adding 108 commands** on the seven main bodies. The best available reward rose by {signed(available['gain'])} with a paired 95% interval of {bounds(available)}. The reward of the command actually chosen changed by {signed(effect['gain'])} with interval {bounds(effect)}.",
        "On each identical physical state we extended the normal 19 or 21 commands with 10 additional symmetric pairs and then 44 more pairs. The model rescored each complete menu. All three selections were committed before any outcomes were measured. We then held each command twice for 160 ms in isolated copies.",
        "## Changes from the original menu",
        "Gap is the original difference between the best command found and the one selected. Best and picked show changes after adding 20 or 108 commands. Wins count blocks improving the actual choice at the largest budget.",
        table(["Bodies", "States", "Gap", "+20 best", "+20 picked", "+108 best", "+108 picked", "Wins"], rows),
        f"The larger search found a strictly better candidate on {main['opportunities']:.1%} of main states (threshold 1e−10). The reaching arm illustrates the problem. Rank could choose from substantially better options yet selected worse commands on average. Sampling and ranking both warrant separate tests.",
        "## Scope",
        "This diagnostic uses the older fits 1000–1011, one fresh start per fit (200000–200011), both motor delays and eight checkpoints. The intervals resample paired blocks. The selected reward is a two-command measurement on a common trajectory. It cannot measure later course corrections. The best measured option is restricted to this finite search.",
        "[Full measurements](data/headroom.npz) · [Fixed-state test](decisions.md) · [Autonomous budget test](budgets.md)",
    )


def decisions(study):
    d = study["fixed"]
    rows = []
    for k in fit.CASES:
        main = d["main"][k]
        x = main["means"]
        rows.append(
            [
                LABELS[k],
                signed(main["best"]["gain"]),
                *result(main["selected"]),
                signed(d["transfer"][k]["selected"]["gain"]),
                f"{x['additional']:.1%}",
                f"{x['saturated']:.1%}",
                f"{x['distinct']:.2f}",
            ]
        )
    by_body = [
        [BODIES[b], *[signed(d[b][k][v]["gain"]) for k, v in product(fit.PRIMARY, ("best", "selected"))]]
        for b in spec.BODIES
    ]
    anchors = []
    for k in fit.CASES:
        if k == "solo":
            continue
        x = d["main"][k]
        anchors.append(
            [
                LABELS[k],
                value(x["means"]["predicted_gain"]),
                signed(x["means"]["gain"]),
                signed(x["gain_when_added"]),
                value(x["means"]["power"]),
                f"{x['means']['failed']:.2%}",
            ]
        )
    return page(
        "Better alternatives can still lead to worse decisions",
        "**All three methods raised the best available return on the main bodies. Only refinement had a positive average change in the chosen command, and its uncertainty spans zero.** The reaching arm lost under all three methods. The pattern changed on the four transfer bodies.",
        "Each method saw the exact same physical state, 16-row feedback record, command history and predictor. Rank drove the actual path. At decisions 9, 32, 33, 64, 65, 128, 129 and 224 we froze every choice, evaluated the union of commands in private simulator copies and checked that the original physical outcome reproduced. All 2,112 underlying visits match the mean, early and late rewards and failure counts of the independent Rank driver.",
        "## On the same histories",
        "The first two changes compare the best and selected rewards with Rank on 10,752 main decisions. Transfer is the selected change on 6,144 additional decisions. Intervals and wins use the 12 fitted blocks. Extra is the fraction of choices outside the shared probes. Limit counts coordinates at or above 99% of maximum absolute strength in the additional proposals. Distinct counts unique commands per menu. Repetitions still consume forecasts.",
        table(["Method", "Best", "Picked", "95% interval", "Wins", "Transfer", "Extra", "Limit", "Distinct"], rows),
        "For Rank, both deltas are zero by definition. Direct alone retains only zero. The static hybrid still reads probe forecasts that depend on the predictor’s history. Drop-history training changes the generator, leaving Rank intact.",
        "## Which bodies explain the gap?",
        table(["Body", "Direct best", "Picked", "Refine best", "Picked", "Hybrid best", "Picked"], by_body),
        "## What happened when we added commands?",
        "The comparison below starts with Rank’s winner from the first nine probes. We compare that same command with the actual winner after scoring the final menu. Rank gain is a difference of **relative ranking scores** on the final menu. It need not equal a calibrated reward change. Measured gain is the true 160 ms reward difference. Extra only averages that difference when an added command won. Power is the selected command’s mean squared coordinate. Failure counts the fraction of selected two-interval branches with a reset.",
        table(["Method", "Rank gain", "Measured gain", "Extra only", "Power", "Failure"], anchors),
        "Direct alone has a different starting set and is excluded from that calculation. The high-power controls show that forcing all commands to the limits can expand the best available reward and still hurt the chosen command. Independent steering in [the driving test](driving.md) measures the consequences of repeating the choice.",
        "[Decision arrays](data/paired.npz) · [Selection follow-up](selection.md) · [Generation experiments](nominations.md)",
    )


def driving(study):
    rec = study["records"]
    tests = []
    for k in fit.CASES:
        v = rec[k]
        stats = v["test"]
        tests.append(
            [
                LABELS[k],
                value(v["means"]["both"]),
                *result(v["difference"]["both"]),
                f"{stats['p']:.4f}" if stats else "—",
                f"{stats['adjusted']:.4f}" if stats else "—",
            ]
        )

    def contrast(x):
        return [
            f"{LABELS[x['case']]} vs {LABELS[x['reference']]}",
            *result(x["both"]),
            signed(x["transfer_both"]["gain"]),
        ]

    def bodies(metric):
        return table(
            ["Measure", "Rank", *[LABELS[k] for k in fit.PRIMARY]],
            [
                [
                    NAMES.get(key, key),
                    value(rec["baseline"]["means"][name]),
                    *[signed(rec[k]["difference"][name]["gain"]) for k in fit.PRIMARY],
                ]
                for key, name in metric
            ],
        )

    failures = []
    for k in fit.CASES:
        row = rec[k]
        failures.append(
            [LABELS[k], *[row["failures"][m] for m in COUNTED], *[row["failures"]["delayed_" + m] for m in COUNTED]]
        )
    checks = []
    for k in fit.PRIMARY:
        g = rec[k]["guards"]
        checks.append(
            [
                LABELS[k],
                "Pass" if g["main"] else "Fail",
                "Pass" if g["delayed"] else "Fail",
                ", ".join(NAMES[m] for m in g["losses"]) or "None",
                ", ".join(BODIES[m] for m in g["increased"]) or "None",
            ]
        )
    return page(
        "Twenty seconds of autonomous control",
        "**No nominated method passed.** The closest was numerical refinement. Its small average gain was inconsistent between fits, and it increased ordinary failures on every counted body. Keep the existing live default. Rank here means the fitted Round 10 ranking rule, a research baseline distinct from the installed Fit 460.",
        "## Primary endpoint",
        "Each model receives 5,000 forecasts over 250 decisions. The endpoint averages reward over seven main bodies and two equally weighted delays, 0 and 40 ms. Within a method each fit gets eight starts per body and delay. The 12 training blocks carry equal weight and are the resampling units for 20,000 paired bootstrap draws. Higher is better. Wins count positive block differences. The one-sided sign test drops ties. Holm covers only the three nominated methods.",
        table(["Method", "Score", "Change", "95% interval", "Wins", "p", "Holm"], tests),
        "## What changed when the motors fell behind?",
        "Rank is the absolute mean. The other columns are differences from Rank. The hidden delay starts ten seconds in. Its score covers the final ten seconds and its cost subtracts the matching final half of the ordinary run. Transfer averages the four additional bodies at 0 and 40 ms.",
        bodies([(k, k) for k in ("main", "delayed", "long", "change", "effect", "transfer_both")]),
        "## By body, averaging the two main timings",
        bodies([(k, "both_" + k) for k in spec.BODIES]),
        "## Changed goals and wiring",
        bodies(
            [
                (k, k)
                for k in ("tanks_after", "ring", "feedback", "reversal", "moving", "moving_benefit", "early", "late")
            ]
        ),
        "Two secondary comparisons illustrate the trade-off. Refinement improved after the target reversed in 11 of 12 fits. When the motors acquired a hidden delay of 60 ms it lost in 10 of 12 fits over the last ten seconds. Hybrid averaged higher on the four transfer bodies in 10 of 12 fits, with the largest benefit on the tilting tray. Its score after a goal reversal fell in 10 of 12 fits.",
        "The feedback effects compare each controller’s own reports with reports from another goal or trajectory. Positive benefits alone cannot establish fast recovery after every change.",
        "## Crashes and falls",
        "These are sums over 96 starts for each body and timing. A body can restart many times during a visit. Only increases in the three ordinary counts enter the failure guard.",
        table(["Method", "Drone", "Pole", "Quad", "Drone +40", "Pole +40", "Quad +40"], failures),
        "## Decision checks",
        "Pass at each timing requires a positive mean and at least ten paired improvements. A protected loss requires a negative mean and at least ten paired losses on a protected measure. Improving on Rank would still require an independent test against Fit 460.",
        table(["Method", "0 ms", "40 ms", "Consistent losses", "More ordinary failures"], checks),
        "## Could a simpler change do the same thing?",
        "These comparisons are exploratory. Each row is the first method minus the second. The interval and wins refer to the main score.",
        table(["Pair", "Change", "95% interval", "Wins", "Transfer change"], map(contrast, study["contrasts"])),
        "## Removing each main body in turn",
        "The table recomputes the 0 and 40 ms comparison from the remaining six bodies. This check is descriptive. All seven stay in the primary endpoint.",
        table(
            ["Omitted", *[LABELS[k] for k in fit.PRIMARY]],
            [[BODIES[b], *[signed(study["omit"][k][b]["gain"]) for k in fit.PRIMARY]] for b in spec.MAIN],
        ),
        "[Per-visit evidence](data/visits.json.gz) · [Statistics](data/analysis.json) · [Timing](timing.md) · [Follow-up on longer targets](horizon.md)",
    )


def cable_result(values):
    actual = {k: x[..., 1] for k, x in values.items()}
    ref = actual["baseline"]
    rows = []
    for k, x in actual.items():
        rows.append(
            [
                LABELS[k],
                value(x.mean()),
                *result(paired_score(x, ref)),
                signed((x - ref)[..., 0, :].mean()),
                signed((x - ref)[..., 1, :].mean()),
                value(values[k][..., 4].mean()),
            ]
        )

    def changes(indices, labels):
        # The margin is always measured against the corresponding Rank start.
        return table(
            ["Method", *labels],
            [
                [LABELS[k], *[signed((x - ref)[index].mean()) for index in indices]]
                for k, x in actual.items()
                if k != "baseline"
            ],
        )

    fits = []
    for j, m in enumerate(cable.WIDTHS):
        for k in fit.PRIMARY:
            effect = paired_score(actual[k][:, j], ref[:, j])
            fits.append([m, LABELS[k], value(ref[:, j].mean()), *result(effect)])
    feedback = []
    for i, channel in enumerate(cable.CHANNELS):
        for k in (*fit.PRIMARY, "prior", "noisy", "hybrid-noisy"):
            effect = paired_score(actual[k][..., i], ref[..., i])
            feedback.append([channel, LABELS[k], *result(effect)])
    recovery = []
    for j, label in enumerate(("Fixed", "Reversed")):
        for k in ("baseline", *fit.PRIMARY, "noisy", "hybrid-noisy"):
            v = values[k][:, :, :, j]
            recovery.append([label, LABELS[k], *[value(v[..., i].mean()) for i in (0, 2, 3)]])
    probes = []
    for k, control in (
        ("direct-select", "direct-static"),
        ("hybrid-utility", "hybrid-static"),
        ("hybrid-noisy", "hybrid-utility"),
        ("noisy", "baseline"),
    ):
        probes.append([LABELS[k] + " vs " + LABELS[control], *result(paired_score(actual[k], actual[control]))])
    prior = paired_score(actual["prior"][..., 3], actual["noisy"][..., 3])
    return page(
        "How well do the proposals transfer to a cable?",
        "**The hybrid performed better with its history, yet it remained below the original sampler.** Refinement approximately tied Rank overall. Noisy Rank helped most when reports stayed unreliable. Its average on consistently clean reports was lower than Rank, with an interval spanning zero.",
        "[Protocol](cable-plan.md) · [Independent axes](axes.md) · [Measurements](data/cable.npz) · [All paired comparisons](data/cable.csv)",
        "We ran 110,592 autonomous visits on the held-out cable, including 12 models or controls and eight goal and report conditions per start. For each of 12 fits there were 24 physical starts per motor count. Each visit covered 96 choices. The first 32 preceded a possible goal or reporting change. True reward is measured at each 80 ms endpoint. Intervals use fitted blocks, preserving all the copies of a start together.",
        "## True mean reward over the next 64 commands",
        "Fixed and reversed give the changes from Rank with the goal held or reversed. Power is the mean squared motor coordinate after the change.",
        table(["Method", "Score", "Change", "95% interval", "Wins", "Fixed", "Reversed", "Power"], rows),
        "## Directly matched alternatives",
        "The history controls omit the generator’s completed action and feedback record. The static hybrid still sees current probes and their forecasts. The Noisy variants replace the scoring weights, leaving proposal weights fixed.",
        table(["Pair", "Change", "95% interval", "Wins"], probes),
        "## By motor count",
        "The tables highlight selected comparisons. The [full CSV](data/cable.csv) lists every method against Rank for each motor count, delay, goal and report schedule. It includes all 96 combinations and separate margins. Each line gives the absolute scores, paired change, 95% interval and counts of positive and negative training blocks. These exploratory intervals are unadjusted.",
        "Each additional port still drives a combination of two physical directions. The cable tests redundancy. The [slider study](axes.md) varies actual physical dimensions.",
        table(["Motors", "Method", "Rank", "Change", "95% interval", "Wins"], fits),
        "## By delay",
        changes(
            [
                (slice(None), slice(None), slice(j * cable.COUNT, (j + 1) * cable.COUNT))
                for j in range(len(cable.DELAYS))
            ],
            [f"{i} ms" for i in cable.DELAYS],
        ),
        "## By reliability of the feedback channel",
        "An unreliable channel substitutes an independent random value on half the reports in expectation. Scoring always uses the uncorrupted reward. The initial reward estimate, Prior, cannot react to corrupted reports. It still adapts its motion estimates.",
        table(["Report schedule", "Method", "Change", "95% interval", "Wins"], feedback),
        f"On consistently unreliable feedback, ignoring reports in the reward calculation (Prior) still beat Noisy Rank by {signed(prior['gain'])} on average, with a paired interval of {bounds(prior)} and {prior['positive']}/12 positive blocks. Prior performed poorly on reliable feedback. The system has yet to learn which conditions warrant each behavior.",
        "## Does the loss persist?",
        "These are absolute rewards averaged over all report schedules, delays and motor counts. Before uses 32 commands, early uses the first 8 commands after the event and late uses the final 16. The two goal groups must have the same pre-event score.",
        table(["Goal", "Method", "Before", "Early", "Late"], recovery),
        "Post-change performance combines the position reached by the time of the change and the response afterward. A lower average after a reversal alone cannot identify how quickly a controller understood the new goal. The separate [coasting comparison](axes.md) tests that distinction on independent sliders.",
    )


def select_result(groups):
    x = groups["main"]
    original = x[0, :, 0]
    gap = (x[0, :, 6] - original).mean()
    blend = (x[0, :, 5] - original).mean()

    def resampled(v):
        return v.mean((0, 2, 3, 4, 5))[analysis.DRAWS].mean(1)

    low, high = np.quantile(resampled(x[0, :, 6] - x[0, :, 5]) / resampled(x[0, :, 6] - original), [0.025, 0.975])
    unreachable = (x[0, :, 6] > x[0, :, 5]).mean()
    scores = []
    for j, k in enumerate(selection.SOURCES):
        scores.append(
            [LABELS[k], value(original[j].mean()), *[signed((x[0, j, t] - original[j]).mean()) for t in range(1, 7)]]
        )
    tests = []
    sources = []
    for b, label in enumerate(("Full", "11")):
        for j, k in enumerate(selection.SOURCES):
            sources.append(
                [
                    label,
                    LABELS[k],
                    *result(paired_score(x[b, j, 2], x[b, j, 1])),
                    *result(paired_score(x[b, j, 4], x[b, j, 3])),
                ]
            )
        for title, first, second in (
            ("Mixed vs ordinary · blend", 2, 1),
            ("Mixed vs ordinary · residual", 4, 3),
            ("Residual vs blend · ordinary", 3, 1),
            ("Residual vs Rank · ordinary", 3, 0),
        ):
            left = x[b, :, first].mean(0)
            right = x[b, :, second].mean(0)
            tests.append([label, title, *result(paired_score(left, right))])
    short = []
    for j, k in enumerate(selection.SOURCES):
        y = x[1, j, 0]
        short.append(
            [
                LABELS[k],
                value(y.mean()),
                signed((y - original[j]).mean()),
                signed((y - x[1, 0, 0]).mean()),
                *result(paired_score(y, original[0])),
            ]
        )
    per_body = []
    for g, body_keys in zip(groups.values(), (spec.MAIN, spec.EXTRA), strict=True):
        for j, k in enumerate(body_keys):
            rank = g[0, :, 0, :, j]
            attainable = (g[0, :, 5, :, j] - rank).mean()
            best = (g[0, :, 6, :, j] - rank).mean()
            per_body.append(
                [
                    BODIES[k],
                    value(best),
                    value(attainable),
                    value(best - attainable),
                    signed((g[0, :, 3, :, j] - rank).mean()),
                ]
            )
    return page(
        "Can the same ranker learn to use the new commands?",
        "**Mixing generated and ordinary menus during training did not yield a clear improvement.** The most promising scorer was the existing residual version, trained only on ordinary menus. It can correct the score even when its two forecasts agree.",
        "[Selection plan](selection-plan.md) · [Fixed-state records](data/selection.npz) · [Autonomous follow-up](horizon.md)",
        "## What would perfect blending buy?",
        f"The mean gap between Rank and the best option was {value(gap)} across the four main-set menus. An ideal controller allowed to set an independent blend for each option could recover at most {value(blend)}, or {blend / gap:.1%}. Even that generous model would leave **{1 - blend / gap:.1%} of the gap**. Resampling the paired fits gives a 95% interval of {low:.1%} to {high:.1%} for that share of missed reward. In {unreachable:.1%} of individual menus the best return was unreachable. The calculation applies only to these two forecasts and this blend.",
        "Each command has two mean forecasts after subtracting their respective menu averages. Put the candidate at its higher endpoint and all other actions at their lower endpoint. If the candidate still cannot reach the largest lower endpoint, no blend can select it. Among all potentially winning actions we take the best measured reward, allowing ties in its favor. The live rule has no future labels and must infer its blend from shared parameters.",
        "## Exactly the same final menus",
        "Each new fit used 32,768 shared records, one 19- or 21-command menu per record, 655,360 labels and 1,024 optimizer updates. The mixture draws a quarter of its records from each proposal family including Rank. All four models were retrained from the same initial shared weights within each fit. Blend has 801 weights and Residual has 817. The original model comes from Round 10 and differs in its training data.",
        "The 12 fitted blocks each contribute two new starts, 11 bodies, two delays and eight checkpoints. This gives 4,224 physical states and 16,896 full menus. The main seven bodies supply 2,688 of those states. The original Rank driver determines the history, the original probe scores determine the proposals and only final scoring varies. Values after Rank show differences from its choice on the same menu.",
        table(
            [
                "Menu",
                "Rank",
                "Blend ordinary",
                "Blend mixed",
                "Residual ordinary",
                "Residual mixed",
                "Ideal blend",
                "Best offered",
            ],
            scores,
        ),
        "## Matched contrasts across the four sources",
        table(["Budget", "Scoring contrast", "Change", "95% interval", "Wins"], tests),
        "Averaging menu sources first keeps each fit as one unit. All intervals are exploratory. The ordinary residual result prompted a new test with one shared residual ranker making both probe and final decisions in the [closed loop](horizon.md).",
        "## Does the effect of mixed training vary with the source?",
        "Within each score rule, compare mixed training minus ordinary training on the same offered commands. Positive means that changing the menu distribution during training improved the chosen reward.",
        table(["Budget", "Menu", "Blend", "95% interval", "Wins", "Residual", "95% interval", "Wins"], sources),
        "## How much is lost with only eleven options?",
        "The remaining nine probes and two extra commands form a subset of the full menu. The 11-command Rank keeps the first five symmetric pairs plus zero. Original Rank scores all menus in this table. Own compares against the same source with its full allowance. Rank 11 uses the smaller baseline. The final interval and wins refer to the normal Rank budget.",
        table(["Source", "Score", "vs own full", "vs Rank 11", "vs Rank full", "95% interval", "Wins"], short),
        "The selected command can improve while the best option degrades. See [autonomous budget tests](budgets.md) for what happens after the next observation.",
        "## How much can blending recover by body?",
        "Each row averages over all four full menus. Gap is best offered minus Rank. Recoverable is the ideal blend minus Rank. Outside is the reward difference unreachable with these forecasts. Residual shows the actual change from using the ordinary residual rule.",
        table(["Body", "Gap", "Recoverable", "Outside", "Residual"], per_body),
    )


def costs(values, study, times):
    effects = []
    impact = []
    for k, item in values.items():
        score = item["rank"]["both"]
        effects.append(
            [
                LABELS[k],
                budget.calls(k),
                value(score["mean"]),
                *result(score),
                signed(item["rank"]["transfer_both"]["gain"]),
                f"{times['repeat'][k]['controller']['p50']:.3f}",
            ]
        )
        if k in budget.SMALL:
            impact.append([LABELS[k], *result(item["matched"]["both"]), *result(item["full"]["both"])])
    original = study["records"]["baseline"]
    rows = [["Rank · 20", "—", "—", *[original["failures"][b] for b in COUNTED]]]
    for key in budget.CASES:
        failure = values[key]["failures"]
        x = values[key]["rank"]
        rows.append(
            [LABELS[key], signed(x["main"]["gain"]), signed(x["delayed"]["gain"]), *[failure[b] for b in COUNTED]]
        )
    short = values["eleven-refine-slope"]["matched"]["both"]
    wide = values["wide40"]
    no_rover = wide["omit"]["rover"]
    time = times["repeat"]
    sensitivity = [[BODIES[b], *[signed(values[k]["omit"][b]["gain"]) for k in budget.CASES]] for b in spec.MAIN]
    return page(
        "Do fewer forecasts still work?",
        "[Budget plan](budget-plan.md) · [Raw visits](data/budgets.npz) · [CPU timing](timing.md)",
        f"**At eleven forecasts, refinement improved over Rank by {signed(short['gain'])} on average and won {short['positive']} of 12 blocks.** Its score still fell short of full Rank. The median time was {time['eleven-refine-slope']['controller']['p50']:.3f} ms for eleven forecasts in two passes and {time['baseline']['controller']['p50']:.3f} ms for full Rank in one pass.",
        f"Rank scored {value(original['means']['both'])} with the normal 5,000 forecasts per 20-second visit. Every method replans 250 times. The reduced methods use 2,750 forecasts (45% fewer). The wider controls use 10,000 or 32,000. The table shows changes from full Rank on the same starts. Controller time is the median in milliseconds from the second timing pass. The tests reuse the main starts and the intervals are exploratory.",
        table(
            ["Method", "Forecasts", "Score", "Change", "95% interval", "Wins", "Transfer", "CPU ms"],
            [
                [
                    "Rank · 20",
                    5000,
                    value(original["means"]["both"]),
                    "—",
                    "—",
                    "—",
                    "—",
                    f"{time['baseline']['controller']['p50']:.3f}",
                ],
                *effects,
            ],
        ),
        "Doubling the standard budget gave the best mean here. It also increased ordinary drone and quadcopter crashes. At 128 forecasts the average improvement almost disappeared. The two wider searches both scored lower on the four transfer bodies. More search alone offered no reliable route to better control across bodies.",
        "## Which methods use eleven forecasts best?",
        "The first comparison is against Rank with the same 11-command allowance. The second compares each method to its own full version. All estimates use 12 paired training blocks.",
        table(["Method", "vs Rank 11", "95% interval", "Wins", "vs own full", "95% interval", "Wins"], impact),
        "## Delay and ordinary failures",
        "Changes are relative to Rank with the standard menu. Counts are ordinary crashes and falls over 96 starts for each body.",
        table(["Method", "0 ms", "40 ms", "Drone", "Pole", "Quad"], rows),
        "## Body-level changes from full Rank",
        table(
            ["Body", *[LABELS[k] for k in budget.CASES]],
            [[BODIES[b], *[signed(values[k]["rank"]["both_" + b]["gain"]) for k in budget.CASES]] for b in spec.BODIES],
        ),
        "## How much depends on a single body?",
        f"At 40 forecasts, the main gain was {signed(wide['rank']['both']['gain'])}. Removing the rover reduced it to {signed(no_rover['gain'])} with a 95% interval of {bounds(no_rover)}. We checked this after seeing the results. Each row leaves out the named body and averages the other six with equal weight. The four transfer bodies remain separate.",
        table(["Omitted body", *[LABELS[k] for k in budget.CASES]], sensitivity),
        "Budget counts refer to two-step forecasts. The smaller methods still generate the full set of possible directions before forecasting the retained subset. The two wider searches use one larger batch and the unchanged original ranking model. This measures the cost of the deployed implementation, including its batching choices.",
    )


def later(values):
    rows = []
    usage = []
    guards = []
    delay = []
    without_arm = []
    for k, row in values.items():
        base = row["base"]
        a = row["rank"]["both"]
        b = row["matched"]["both"]
        rows.append(
            [
                LABELS[k],
                value(a["mean"]),
                *result(a),
                signed(b["gain"]) if k != base else "—",
                bounds(b) if k != base else "—",
                f"{b['positive']}/12" if k != base else "—",
            ]
        )
        m = row["motor"]
        usage.append(
            [
                LABELS[k],
                f"{m['saturated']:.1%}",
                f"{m['additional']:.1%}",
                f"{m['power']:.4f}",
                signed(row["rank"]["main"]["gain"]),
                signed(row["rank"]["delayed"]["gain"]),
                signed(row["rank"]["transfer_both"]["gain"]),
            ]
        )
        guards.append([LABELS[k], *[row["failures"][m] for m in COUNTED]])
        if k != base:
            delay.append([LABELS[k], *result(row["matched"]["main"]), *result(row["matched"]["delayed"])])
            without_arm.append([LABELS[k], *result(row["omit"]["polar"]), *result(row["omit"]["arm"])])
    body_rows = []
    for b in spec.BODIES:
        body_rows.append(
            [
                BODIES[b],
                *[signed(v["matched"]["both_" + b]["gain"]) for k, v in values.items() if k not in followup.PRIMARY],
            ]
        )
    return page(
        "Do longer consequences or more flexible scores help in driving?",
        "[Follow-up plan](horizon-plan.md) · [Selector test](selection.md) · [Raw measurements](data/followup.npz)",
        "**Measuring what happens after a command ends gave the strongest improvement.** Release beat the original training target in 11 of 12 blocks for Direct and all 12 for Hybrid. The largest gains came with delayed motors. Both methods remained behind Rank on average. The residual scorer gave no reliable gain over any original method.",
        "Holding the same command for the whole training measurement also helped. Direct improved in ten blocks and Hybrid in nine against their original short targets. Both used near-limit proposals less often than Release yet scored lower on average. The results leave room for a mechanism beyond simply reducing motor strength.",
        "This exploratory test uses the same frozen backbones with 96 new starts per body (230000–230095). Each of the 12 policies drives independently for 20 seconds on all 11 bodies under 0 and 40 ms delay. These are separate runs from the primary study. A win here cannot change the original test.",
        "## What changed in training?",
        "Hold and Release train the same generators on 640 ms outcomes. The first 160 ms, all commands, feedback histories and label values for those first two intervals were verified against all 25,559,040 original alternatives. Hold repeats the command for six more intervals. Release applies zero over those six. The residual variant uses a single 817-weight scorer in place of the ordinary 801-weight blend, trained on regular menus. For refinement and hybrid this also changes the initial probe scores.",
        "## Driving for 20 seconds",
        "The first comparison uses Rank on the same new starts. The second compares the modification with the corresponding original method on those starts. All intervals are paired across 12 fits. The many comparisons are exploratory.",
        table(
            ["Method", "Score", "vs Rank", "95% interval", "Wins", "vs original method", "95% interval", "Wins"], rows
        ),
        "## Did the same change help at both delays?",
        "These differences compare each new version with its corresponding short-target method using the original Rank scorer. Training Direct on repeated commands reduced average reward with ordinary motors. The gain at 40 ms was large enough to lift its combined score.",
        table(["Method", "0 ms", "95% interval", "Wins", "40 ms", "95% interval", "Wins"], delay),
        "## Do proposed and issued commands change?",
        "Limit is the share of additional coordinates within 1% of the motor limit. Extra counts winners outside the nine initial probes. Power is the mean square of the issued coordinates. These average the main bodies and both timings. The last three columns are changes from Rank.",
        table(["Method", "Limit", "Extra", "Power", "0 ms", "40 ms", "Transfer"], usage),
        "## Ordinary failures over 96 starts",
        table(["Method", "Drone", "Pole", "Quad"], guards),
        "## Changes from each method’s original version",
        "Column order within residual is Rank, Direct, Refinement and Hybrid. Each longer-target pair is Direct then Hybrid. Changes average both delays.",
        table(
            [
                "Body",
                "Residual R",
                "Residual D",
                "Residual F",
                "Residual H",
                "Hold D",
                "Hold H",
                "Release D",
                "Release H",
            ],
            body_rows,
        ),
        "## How much did the two arms matter?",
        "We checked this after seeing the large changes on the telescoping arm. Each column removes one arm and compares the modified method with its original version on the remaining six main bodies. Removing the telescoping arm erases the average gain for Direct with Hold. Both Release variants retain positive average changes after removing either arm.",
        table(
            [
                "Method",
                "Without telescoping arm",
                "95% interval",
                "Wins",
                "Without reaching arm",
                "95% interval",
                "Wins",
            ],
            without_arm,
        ),
        "All controllers still estimate two-step consequences and act again after 80 ms. A longer label does not give the model a longer live planning horizon. Changes in motor usage and return are measured together. This does not isolate a causal effect of motor strength. [Watch the four longer targets against their short versions](live.md).",
    )


def timings(stats):
    records = model_latency.read(timing.OUTPUT)
    host = records[0]
    busy, repeat = (stats[key] for key in timing.LABELS)
    misses = sum(r["controller"]["misses"] for r in busy.values())
    largest = busy["wide128"]["controller"]["misses"]
    quiet = sum(r["controller"]["misses"] for r in repeat.values())
    limit = max(r["controller"]["worst"] for r in repeat.values())
    sections = []
    for label, record in zip(timing.LABELS, records, strict=True):
        load = np.array([v["load1"] for v in record["runs"]])
        rows = []
        for k, r in stats[label].items():
            c = r["controller"]
            rows.append(
                [
                    LABELS[k],
                    *[f"{c[key]:.3f}" for key in ("p50", "p95", "p99", "worst")],
                    c["misses"],
                    f"{r['warm']['p99']:.3f}",
                    r["warm"]["misses"],
                    r["loop"]["misses"],
                ]
            )
        sections.extend(
            [
                "## " + ("Other experiments running" if label == "busy" else "Second pass after the experiments"),
                f"The one-minute host load ranged from {load.min():.1f} to {load.max():.1f} across blocks. This is system load averaged over the preceding minute, so it can include recently completed jobs.",
                table(
                    ["Method", "Median", "95th", "99th", "Max", "Misses", "Warm 99th", "Warm misses", "Loop misses"],
                    rows,
                ),
            ]
        )
    return page(
        "Will a decision fit inside 80 ms?",
        "[Cost protocol](budget-plan.md) · [Raw nanosecond samples](data/timing.json.gz) · [Reward at each budget](budgets.md)",
        f"**After the other experiments stopped, {quiet} of 48,000 controller decisions exceeded 80 ms.** The slowest took {limit:.2f} ms. During concurrent experiments we counted {misses} misses, including {largest} from the 128-forecast search. These are elapsed times on the same machine.",
        f"Two passes on {host['cpu']}, logical CPU {host['affinity'][0]}, Python {host['python']}, NumPy {host['numpy']}, one BLAS thread. Layouts rotate over rover, arm, quadcopter and wheel. Each pass covers 16 policies, 12 blocks each, and 250 decisions per block. For each policy that yields 3,000 controller samples and 2,400 after removing the first 50 decisions per block.",
        "All durations are milliseconds. Controller time includes proposal draws, model inference, selection and the update from the real observation. A miss exceeds 80 ms. Loop misses also include four physics ticks. We exclude file loading, network transport, browser rendering and the optional command inspection. Host scheduling can interrupt a controller even when its median is small.",
        *sections,
        "The two-batch Rank control retains the original commands, makes a nine-probe pass and a second pass for the remainder, and restores the original tie order. This isolates the cost of splitting prediction. A lower command count need not yield proportionately lower latency. Observed timings are machine-specific and provide no hard real-time guarantee.",
    )


def cable_table(values):
    """Report each margin and the full interaction. Keep the 12 fitted blocks paired."""
    buffer = io.StringIO()
    out = csv.writer(buffer, lineterminator="\n")
    out.writerow(
        (
            "case",
            "motors",
            "delay_ms",
            "goal",
            "reports",
            "rank_mean",
            "mean",
            "change",
            "low",
            "high",
            "positive",
            "negative",
        )
    )
    factors = (cable.WIDTHS, cable.DELAYS, ("fixed", "reversed"), cable.CHANNELS)
    keys = [(None,) * 4]
    for j, factor in enumerate(factors):
        keys.extend((None,) * j + (entry,) + (None,) * (3 - j) for entry in factor)
    keys.extend(product(*factors))

    def field(key):
        return values[key][..., 1].reshape(len(spec.FITS), len(cable.WIDTHS), len(cable.DELAYS), cable.COUNT, 2, 4)

    reference = field("baseline")
    for k in cable.CASES[1:]:
        scores = field(k)
        for group in keys:
            i, j, h, c = (f.index(v) if v is not None else slice(None) for f, v in zip(factors, group, strict=True))
            a = scores[:, i, j, :, h, c]
            b = reference[:, i, j, :, h, c]
            x = paired_score(a, b)
            out.writerow(
                [
                    k,
                    *("all" if v is None else v for v in group),
                    b.mean(),
                    a.mean(),
                    *[x[p] for p in ("gain", "low", "high", "positive", "negative")],
                ]
            )
    return buffer.getvalue()


ABOUT = {
    "baseline": "Rank scores the ordinary symmetric draws, including zero.",
    "direct-select": "The generator proposes motor settings from the last 16 commands and their outcomes.",
    "refine-slope": "The planner estimates a direction of improvement from the scores of nine probes, then searches along it.",
    "hybrid-utility": "A shared network uses the probes’ forecasts and recent outcomes to generate new commands.",
    "uniform": "Keep the probes and replace the rest with independent uniform draws.",
    "corners": "The extra commands use full strength on every motor. Several commands can be identical.",
    "solo": "The generator proposes every command except zero. It receives no probe forecasts.",
    "direct-static": "The direct generator was retrained without its recent history. It can still use random noise.",
    "hybrid-static": "The hybrid was retrained without its recent history. Its probes still carry information from the predictor.",
}
NOTES = (
    "README",
    "driving",
    "decisions",
    "headroom",
    "research",
    "direct",
    "direct-scale",
    "refine",
    "hybrid",
    "hybrid-scale",
    "live",
    "cable",
    "axes",
    "selection",
    "budgets",
    "timing",
    "horizon",
    "audit",
    "protocol",
    "nominations",
    "cable-plan",
    "selection-plan",
    "budget-plan",
    "horizon-plan",
    "reproduce",
)


def dashboard(study, times, feedback, short, extended):
    models = {}
    for k, r in study["records"].items():
        fixed = study["fixed"]["main"][k]
        x = feedback[k][..., 1]
        models[k] = {
            "label": LABELS[k],
            "about": ABOUT[k],
            "primary": k in fit.PRIMARY,
            "live": ("r11-" + k) in live_files.SPECS,
            "score": r["means"]["both"],
            "main": r["difference"]["both"],
            "test": r["test"],
            "measurements": {key: r["means"][key] for key in ("main", "delayed", "long", "change", "transfer_both")},
            "failures": {body: r["failures"][body] for body in COUNTED},
            "guards": r["guards"],
            "eligible": r["eligible"],
            "body": {b: r["difference"]["both_" + b]["gain"] for b in spec.BODIES},
            "best": fixed["means"]["best"],
            "picked": fixed["means"]["selected"],
            "saturated": fixed["means"]["saturated"],
            "added": fixed["means"]["additional"],
            "cable": float(x.mean()),
            "timing": times["repeat"][k]["controller"],
            "busy": times["busy"][k]["controller"],
        }
    limits = {
        k: {
            "score": r["rank"]["both"],
            "matched": r["matched"]["both"],
            "cost": budget.calls(k),
            "label": LABELS[k],
            "cpu": times["repeat"][k]["controller"]["p50"],
        }
        for k, r in short.items()
    }
    new = {
        k: {"score": r["rank"]["both"], "matched": r["matched"]["both"], "motors": r["motor"], "label": LABELS[k]}
        for k, r in extended.items()
    }
    return {
        "fits": len(spec.FITS),
        "starts": len(spec.FITS) * visits.P.LIVES,
        "decisions": int(np.prod(paired.SHAPE[:1] + (len(spec.MAIN),) + paired.SHAPE[2:5])),
        "transfer": int(np.prod(paired.SHAPE[:1] + (len(spec.EXTRA),) + paired.SHAPE[2:5])),
        "primary": list(fit.PRIMARY),
        "methods": models,
        "bodies": BODIES,
        "headroom": study["headroom"]["Main"],
        "budgets": limits,
        "followup": new,
        "notes": [f"round-11/{name}.md" for name in NOTES],
    }


def render():
    study = analysis.study()
    switched = analysis.switching()
    selectors = analysis.selectors()
    short = analysis.cheaper()
    extended = analysis.extended()
    times = analysis.latency()
    tiles = dashboard(study, times, switched, short, extended)

    def encode(data):
        return json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"

    return {
        "headroom.md": room(),
        "decisions.md": decisions(study),
        "driving.md": driving(study),
        "cable.md": cable_result(switched),
        "data/cable.csv": cable_table(switched),
        "selection.md": select_result(selectors),
        "timing.md": timings(times),
        "budgets.md": costs(short, study, times),
        "horizon.md": later(extended),
        "data/dashboard.json": encode(tiles),
        "data/analysis.json": encode(dict(**study, budgets=short, followup=extended, timing=times)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    for filename, text in render().items():
        path = spec.ROOT / filename
        if args.check:
            if path.read_text() != text:
                raise ValueError(f"Stale {path}")
        else:
            path.write_text(text)
        print("Verified" if args.check else "Wrote", filename, flush=True)
