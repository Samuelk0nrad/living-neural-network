"""Rebuild Round 10 measurements from the two verified archives. No training required."""

import argparse
from statistics import median

import numpy as np

from . import (
    analysis,
    archive,
    choices,
    distribution,
    diversity,
    replication,
    scoring,
    spec,
    stress,
    visits,
)

LABEL = {
    **analysis.LABELS,
    "rank": "Rank",
    "menu": "Menu",
    "average": "Average",
    "average-menu": "Average menu",
    "noisy": "Noisy",
}
KEY = "relative-regret"
FIRST = ("original", "prior", "fit-cross", *visits.NOMINATED, "sequence-margin-pool", "relative-residual")
MAIN = ("switch-value", "sequence-value", "relative-regret")


def table(head, rows, left=1):
    def line(cells):
        if len(cells) != len(head):
            raise ValueError("Unexpected number of columns")
        return "| " + " | ".join(str(x) for x in cells) + " |"

    return "\n".join([line(head), line(["---"] * left + ["---:"] * (len(head) - left)), *(line(row) for row in rows)])


def page(*parts):
    return "\n\n".join(parts) + "\n"


def n(value):
    return "—" if value is None else f"{value:.6f}" if value else "0.000000"


def d(value):
    if value is None:
        return "—"
    if not value:
        return "0.000000"
    return f"{value:+.8f}" if abs(value) < 0.0000005 else f"{value:+.6f}"


def bound(metric):
    return f"{d(metric['low'])} to {d(metric['high'])}"


def effect(change):
    return f"{d(change['delta'])} ({change['lower']}/12)"


def choice_table(data, cases):
    main, transfer = data["main"], data["transfer"]
    return table(
        ["Controller", "Main", "Shuffled", "Wins vs Original", "Wins vs shuffle", "Extra bodies"],
        [
            (
                LABEL[k],
                n(main[k]["mean"]),
                n(main[k]["shuffle"]),
                main[k]["contrasts"].get("original", {}).get("lower", "—"),
                main[k]["contrasts"]["shuffle"]["lower"],
                n(transfer[k]["mean"]),
            )
            for k in cases
        ],
    )


def decisions(data):
    short = data["decisions"]
    rows = short["main"]
    pair_rows = []
    for case, refs in choices.PAIRS.items():
        for ref in refs:
            item = rows[case]["contrasts"][ref]
            pair_rows.append((LABEL[case], LABEL[ref], d(item["delta"]), bound(item), item["lower"]))
    controllers = [k for k in choices.ALL if "assignment" in rows[k]]
    return page(
        "# Decisions on identical histories",
        "[Round 10](README.md) · [Test plan](confirmation.md) · [Full visits](driving.md) · [Replication](replication.md)",
        "How much could the controller have gained by choosing another available command? Lower is better. "
        "At each checkpoint, the simulator holds every command for 160 ms in private copies. Subtract the chosen "
        "command’s mean reward from the best measured one. This includes ties and failures. The model sees only "
        "its earlier reports and the current forecasts. Only Original drives the shared history.",
        "There are 10,752 decisions on seven main bodies and 6,144 on four extra bodies. "
        "The starts, bodies, delays and checkpoints are matched. The independent units are the 12 fitted networks "
        "and their assigned starts. Uncertainty intervals use 20,000 paired resamples of these units.",
        "## Three primary comparisons",
        "Changes are candidate minus Original. The intervals are ordinary paired 95% bootstrap intervals. "
        "The one-sided sign test excludes ties and uses Holm adjustment across these three tests. "
        "Passing here concerns only immediate decisions.",
        table(
            ["Controller", "Change", "95% interval", "Wins", "Adjusted p", "Pass"],
            [
                (LABEL[k], d(m["delta"]), bound(m), m["lower"], n(rows[k]["holm"]), "Yes" if rows[k]["pass"] else "No")
                for k in MAIN
                for m in [rows[k]["contrasts"]["original"]]
            ],
        ),
        "## Was the right history useful?",
        "For each current menu, give the scorer each of the eight histories at the same fit, body, delay and "
        "checkpoint once, including its own. This is the exact expected cost of uniform reassignment. "
        "The menu already contains the ordinary reward correction and therefore its own memory. "
        "This test isolates the **additional** evidence consumed by the new scorer. "
        "A value of zero wins can also mean the controller ignores this input entirely.",
        choice_table(short, choices.ALL),
        "Relative ranking vs shuffled evidence changed cost by "
        + d(rows[KEY]["contrasts"]["shuffle"]["delta"])
        + " with interval "
        + bound(rows[KEY]["contrasts"]["shuffle"])
        + ". A positive change favors shuffling. "
        "For a separate test that removes this input during training too, see the [new fits](replication.md).",
        "## Does the order of the same observations help?",
        "This exploratory check permutes completed records **within** a history. Keep each reward with its "
        "original forecasts and errors, and leave all padding in place. Use eight independently seeded orders "
        "per menu with the same permutations for every method. The second test keeps the latest record last. "
        "Changed is the fraction of choices affected on the main bodies. Differences are chronological minus "
        "permuted cost, with negative values favoring chronological evidence. Parentheses count lower-cost fits.",
        table(
            ["Method", "Changed", "All records", "95% interval", "Keep latest", "Extra, all"],
            [
                (
                    LABEL[k],
                    f"{100 * r['change_full']:.2f}%",
                    effect(r["full"]),
                    bound(r["full"]),
                    effect(r["older"]),
                    effect(data["chronology"]["transfer"][k]["full"]),
                )
                for k, r in data["chronology"]["main"].items()
            ],
        ),
        "A model built from means, spreads and the last record can use the latest observation but has no "
        "explicit representation of the order among older records. Changing a decision alone does not "
        "demonstrate a gain. The [smooth weighting control](share.md) also uses error order.",
        "## What changed in the commands?",
        "All counts refer to the 10,752 main choices. Third means neither the prior winner nor the corrected winner. "
        "Saved and lost are sums of reward differences compared with Original, before division by the decision count.",
        table(
            ["Controller", "Same", "Third", "Helped", "Hurt", "Saved", "Lost", "Best or tied"],
            [
                (LABEL[k], r["same"], r["third"], r["helped"], r["hurt"], n(r["saved"]), n(r["lost"]), r["zero"])
                for k in choices.ALL
                for r in [rows[k]]
            ],
        ),
        "## Reassign choices instead of evidence",
        "For controllers limited to the two proposed winners, reassign their binary decisions among disagreements "
        "in the same block. Each disagreement gets exactly the block frequency of picking Live. Keep agreements "
        "fixed. This control asks whether timing helped beyond how often the controller switched.",
        table(
            ["Controller", "Actual", "Reassigned", "Change", "95% interval", "Wins"],
            [
                (LABEL[k], n(rows[k]["mean"]), n(rows[k]["assignment"]), d(m["delta"]), bound(m), m["lower"])
                for k in controllers
                for m in [rows[k]["contrasts"]["assignment"]]
            ],
        ),
        "## Body contributions",
        "Each entry is the change in mean cost from Original for that body. The last column recomputes "
        "the relative ranking difference over the rest of the same group after leaving that body out.",
        table(
            ["Body", "Original cost", "Prior", "Switch", "Sequence", "Ranking", "Without body"],
            [
                (
                    body,
                    n(r["original"]["body"][body]),
                    *(d(r[k]["body"][body] - r["original"]["body"][body]) for k in ("prior", *MAIN)),
                    d(r[KEY]["omitting"][body]),
                )
                for r in short.values()
                for body in r["original"]["body"]
            ],
        ),
        "## Motor delay and transfer",
        "Actual costs for both delays. The extra mechanisms are the tray, crane, connected tanks and telescoping wheel.",
        table(
            ["Controller", "Main 0 ms", "Main 40 ms", "Extra 0 ms", "Extra 40 ms"],
            [
                (LABEL[k], *(n(r[k]["timing"][delay]) for r in short.values() for delay in ("0", "40")))
                for k in choices.ALL
            ],
        ),
        "## Direct comparisons between variants",
        "Negative changes favor the first named method. These are exploratory checks for the loss, history, "
        "scoring freedom and replanning horizon. Selecting the most favorable entry would need a new test.",
        table(["Method", "Compared with", "Change", "95% interval", "Wins"], pair_rows, left=2),
    )


def drive_table(drive, cases):
    rows = []
    for k in cases:
        m = drive["scores"][k]
        change = drive["contrasts"].get(k)

        def fmt(key, m=m, change=change):
            return f"{n(m[key])} ({change[key]['positive']})" if change else n(m[key])

        rows.append((LABEL[k], fmt("main"), fmt("delayed"), fmt("reversal"), n(m["ring"]), n(m["moving"])))
    return table(["Controller", "Ordinary", "40 ms", "Reversal", "Ring", "Moving"], rows)


def guard_table(drive, cases):
    def names(group):
        return ", ".join(x.replace("_", " ") for x in group) or "—"

    rows = []
    for k in cases:
        r = drive["failures"][k]
        guard = drive["checks"].get(k, {})
        rows.append(
            (
                LABEL[k],
                *(r[body] for body in ("raw_drone", "cartpole", "quad")),
                names(guard.get("losses", ())),
                "Yes" if guard.get("promote") else "No" if guard else "Reference",
            )
        )
    return table(["Controller", "Drone", "Pole", "Quad", "Consistent losses", "Pass"], rows)


def driving(data):
    full = data["driving"]
    scores = full["scores"]
    return page(
        "# Full visits and changes in goals",
        "[Round 10](README.md) · [Decision cost](decisions.md) · [Paired surprises](stress.md) · [Replication](replication.md)",
        "Each method drives its own body. Higher mean reward is better. Repeated starts share the initial state "
        "and sequence of offered commands. Actual observations depend on previous actions. Each controller receives "
        "the same 96 starts for each body and timing, in 12 matched blocks. Each visit takes 20 simulated seconds, "
        "with 250 decisions and 5,000 proposals. Numbers in parentheses count positive blocks out of 12.",
        "## Reward",
        "Ordinary and 40 ms use the seven main mechanisms. Reversal is the final 10 seconds after the hidden "
        "objective flips halfway through a 20-second visit. Ring and moving targets test other goals. "
        "The goal tests are distinct from the ordinary seven bodies.",
        drive_table(full, choices.ALL),
        "## Paired differences for the three primary methods",
        "The difference is candidate minus Original. Each interval comes from 20,000 paired bootstrap resamples "
        "of whole training fits. A pooled positive effect can still fail one or both timing checks.",
        table(
            ["Method", "Measure", "Change", "95% interval", "Positive", "Negative"],
            [
                (LABEL[k], metric, d(x["gain"]), bound(x), x["positive"], x["negative"])
                for k in MAIN
                for metric in analysis.SCORE_FIELDS
                for x in [full["contrasts"][k][metric]]
            ],
            left=2,
        ),
        "## Reliability",
        "The three counts are ordinary drone crashes, pole falls and quad crashes over 96 visits apiece. "
        "Each visit can include multiple resets. The decision requires a positive mean and at least ten paired wins "
        "at both ordinary timing and 40 ms. A consistent loss on a protected measure or any increase in these "
        "three counts vetoes it. A pass would still require a direct test against the installed default.",
        guard_table(full, choices.ALL),
        "## All bodies",
        "Each cell shows ordinary reward followed by reward at 40 ms. See the [complete compressed results](data/results.json.gz) "
        "for all variants and the individual fit differences.",
        table(
            ["Body", *(LABEL[k] for k in FIRST[:6])],
            [(b, *(n(scores[k][b]) + " / " + n(scores[k]["delayed_" + b]) for k in FIRST[:6])) for b in choices.BODIES],
        ),
        "## Additional delays and recovery",
        "Long delay is 60 ms from the beginning. New delay is mean reward over the second half after adding "
        "60 ms at ten seconds. Early and late are intervention windows in the motor-switch tests. "
        "Tanks after measures the connected tanks after their goal changes.",
        table(
            ["Method", "Long delay", "New delay", "Early", "Late", "Tanks after"],
            [
                (LABEL[k], *(n(scores[k][field]) for field in ("long", "change", "early", "late", "tanks_after")))
                for k in choices.ALL
            ],
        ),
        "## Failures under delays",
        "Counts are drone, pole and quad in that order. Each cell covers the same 96 starts per mechanism. "
        "Only ordinary counts enter the predefined failure veto.",
        table(
            ["Method", "40 ms", "60 ms", "New 60 ms"],
            [
                (
                    LABEL[k],
                    *(
                        " / ".join(str(full["failures"][k][prefix + b]) for b in ("raw_drone", "cartpole", "quad"))
                        for prefix in ("delayed_", "long_", "change_")
                    ),
                )
                for k in choices.ALL
            ],
        ),
    )


def stress_table(cable, cases):
    return table(
        ["Controller", "True", "Reported", "Clean", "Gain vs Original", "Wins", "Adjusted for clean"],
        [
            (
                LABEL[k],
                n(r["post"]),
                n(r["post_reported"]),
                n(r["post_clean"]),
                d(r.get("comparison", {}).get("delta")),
                r.get("comparison", {}).get("higher", "—"),
                d(r.get("effect", {}).get("delta")),
            )
            for k in cases
            for r in [cable["all"][k]]
        ],
    )


def stress_note(data):
    cable = data["cable"]
    by = cable["by_kind"]
    checks = cable["checks"]
    return page(
        "# Cable tests with matched surprises",
        "[Round 10](README.md) · [Design, timing and definitions](stress-design.md) · [Independent repeat](replication.md)",
        "The same controller runs in two copies of a cable mechanism. One copy experiences the scheduled change. "
        "The other stays clean. No controller sees an event flag, true objective or unused outcome. "
        "Each method had 3,072 scheduled visits and 3,072 clean copies, 128 decisions each. Layouts and motor delays "
        "were held out. The schedule includes two unchanged tasks to check the controls.",
        f"Across 22 methods, {checks['twin_checks']:,} checks on indistinguishable histories and "
        f"{checks['clean_checks']:,} checks against clean prefixes passed. They include the first identical "
        "surprise before an agent can tell a one-off error from a lasting change.",
        "## Absolute reward and sensitivity",
        "Scores average 64 commands after each event, excluding the command that produced the surprise. "
        "Higher true reward is better. Reported reward can be corrupted. Clean uses each method’s own undisturbed "
        "trajectory. The final column compares the change from clean with Original’s change from clean. "
        "A positive result means a smaller loss or a larger benefit. This distinction matters because a controller "
        "that already drives better can stay ahead after reacting worse.",
        stress_table(cable, choices.ALL),
        "## Does relative ranking help on each surprise?",
        "The first two scores compare realized rewards directly. The adjusted gain subtracts the clean difference. "
        "Intervals are descriptive paired 95% bootstrap ranges across the twelve fits.",
        table(
            ["Change", "Visits", "Original", "Ranking", "Gain", "Adjusted gain", "Adjusted interval"],
            [
                (
                    kind,
                    m["n"],
                    n(by[kind]["original"]["post"]),
                    n(m["post"]),
                    d(m["comparison"]["delta"]),
                    d(m["effect"]["delta"]),
                    bound(m["effect"]),
                )
                for kind in stress.NAMES
                for m in [by[kind][KEY]]
            ],
        ),
        "## Initial reaction",
        "Changed is the fraction of commands in the first eight after the event that differ from that method’s "
        "clean copy. Cost is clean minus true mean reward in that window. Lower cost is better. "
        "For a false report the true objective is identical. A goal reversal changes what counts as success, "
        "so its cost includes the difficulty of the new task.",
        table(
            ["Change", "Changed, Original", "Changed, rank", "Cost, Original", "Cost, rank", "Late gain"],
            [
                (kind, n(a["change8"]), n(m["change8"]), n(a["cost8"]), n(m["cost8"]), d(m["late"] - a["late"]))
                for kind in stress.NAMES
                for a, m in [(by[kind]["original"], by[kind][KEY])]
            ],
        ),
        "## Recovery once evidence differs",
        "Early uses eight actions beginning at the first distinguishing observation, late uses commands 32–63 "
        "after the event. Include only visits with complete early windows in both members of this change. "
        "A change from early to late can include ordinary learning and differences in task difficulty. "
        "The clean copy indicates how much the score would have changed anyway.",
        table(
            ["Change", "Eligible", "Early", "Late paired", "Recovery", "Clean recovery"],
            [
                (kind, m["early_n"], n(m["early"]), n(m["late_paired"]), d(m["recovery"]), d(m["recovery_clean"]))
                for kind in stress.NAMES
                for m in [by[kind][KEY]]
            ],
        ),
        "## Layouts and actuator delay",
        "Each cell is true reward for the 64-command window. Summaries give each fit equal weight. "
        "Three sensors and four motors form one layout, seven sensors and three motors the other.",
        table(
            ["Controller", "3 × 4", "7 × 3", "20 ms", "60 ms"],
            [
                (
                    LABEL[k],
                    *(
                        n(cable[group][level][k]["post"])
                        for group, levels in (("by_layout", ("0", "1")), ("by_delay", ("20", "60")))
                        for level in levels
                    ),
                )
                for k in choices.ALL
            ],
        ),
    )


def training_note():
    _, weights, doc, _ = archive.inputs()
    joined = [r for r in doc["base"] if r["role"] == "original"]
    env = joined[0]["time"]
    timing = []
    for case in choices.ALL:
        extra = weights.get((1000, case), {})
        post = [r for r in doc["post"] if r["case"] == case]
        timing.append(
            (
                LABEL[case],
                case,
                sum(a.size for k, a in extra.items() if k not in archive.NORMALIZATION),
                sum(a.size for a in extra.values()),
                post[0]["updates"] if post else 0,
                f"{median(r['seconds'] for r in post):.2f}" if post else "—",
            )
        )
    return page(
        "# What was trained and what it cost",
        "[Round 10](README.md) · [Methods](protocol.md) · [Decisions](decisions.md) · [CPU timing](timing.md)",
        "The common network learns motion and reward together. In this experiment we freeze it and train how its "
        "predictions are used for decisions. During a visit it updates its motion history and fits a temporary reward "
        "correction. The trained weights stay fixed. Restarting a visit clears this temporary experience.",
        "## Two stages in this study",
        "1. Refit the 4,073-parameter Original on each seed with the existing joint objective. Also train the "
        "4,649-parameter Fit cross on the same examples and minibatch order. Fit cross lets sensor features "
        "interact in the temporary reward fit. The earlier reference describes [what changes](../round-9/README.md).\n"
        "2. Collect new data with Original frozen. Train 16 scoring variants per fit, including both replanning "
        "horizons. Two more variants search a grid on separate tuning data. Original, prior, recent error and Fit "
        "cross need no post-training here. Each additional scorer is a competing method. The system never runs "
        "all 16 together or uses a body-specific switch.",
        f"The first study used {len(doc['base'])} base networks, 192 learned scoring fits and 24 constant searches. "
        "The [replication](replication.md) trained 12 more base networks and 60 learned scoring fits. "
        "The [report quality study](reliability.md) trained 12 additional controls with noisy reports and no "
        "extra record. These counts exclude exploratory pilots. The command menus use only 19 or 21 options, "
        "even on higher dimensional bodies.",
        "## Cost of fitting a single model",
        f"Device {env['device']}, PyTorch {env['torch']}, CUDA {env['cuda']}. The recorded times are wall seconds "
        "under concurrent load. Timing excludes pretraining data generation, setup, post-training example generation "
        "and full evaluation. Midpoints are medians over the 12 seeds. Minibatch size was 256.",
        table(
            ["Base", "Parameters", "Updates", "Median train seconds", "Peak allocated MiB"],
            [
                (
                    LABEL[k],
                    r[0]["parameters"],
                    r[0]["updates"],
                    f"{median(v['time']['train_s'] for v in r):.2f}",
                    f"{max(v['time']['peak_bytes'] for v in r) / 2**20:.1f}",
                )
                for k in spec.SOURCES
                for r in [[x for x in doc["base"] if x["role"] == k]]
            ],
        ),
        "Active numbers count the new fitted scalars, including a single tuned constant where applicable. "
        "Stored numbers also count frozen normalization statistics. The last column is median post-training or "
        "grid-search time in seconds. Some methods allocate weights on features that remain zero by design.",
        table(["Controller", "Code", "Active", "Stored", "Updates", "Seconds"], timing, left=2),
        "## Training examples and tuning",
        "Each base generated 65,536 menus for training and 16,384 separate menus for tuning. Eight checkpoints "
        "share each 32-step visit. The learning schedule makes eight passes over the training set. The stored "
        "fingerprints cover training arrays, weights, complete epoch permutations and both replanning targets.",
        table(
            ["Fit", "Post seconds", "Tuning data seconds", "Replan seconds", "Fixed", "Extended"],
            [
                (
                    i,
                    *(f"{r['seconds']:.2f}" for r in doc["streams"] if r["settings"]["init"] == i),
                    f"{doc['replanned'][j]['seconds']:.2f}",
                    *(f"{float(weights[i, k]['weight']):.2f}" for k in scoring.CONSTANTS),
                )
                for j, i in enumerate(spec.FITS)
            ],
        ),
        "The fixed blend searches from 0 to 1 in steps of 0.01. The extended control searches from −1 to 2. "
        "A weight of 0 always uses the prior and 1 always takes the ordinary correction. Higher weights amplify "
        "the correction. Neither search sees benchmark outcomes.",
    )


def diversity_note():
    tapes, _, meta, _ = archive.inputs()
    pilots = meta["pilots"]
    study = distribution.summarize(meta["streams"], tapes)
    rows = []
    for method in diversity.METHODS:
        for mode in diversity.TRAIN:
            values = [pilot["methods"][mode][method]["scores"] for pilot in pilots]
            rows.append(
                (
                    LABEL[method],
                    mode,
                    *(
                        n(np.mean([r[key][metric] for r in values]))
                        for key in diversity.TEST
                        for metric in ("cost", "shuffle")
                    ),
                )
            )
    items = [(k, v["total"]) for k, v in study.items()] + list(study["post"]["by_kind"].items())
    for name in ("main", "transfer"):
        items.extend(study[name]["body"].items())
    return page(
        "# Does a more varied simulator help?",
        "[Round 10](README.md) · [Design](diversity-plan.md) · [Balancing examples](balance-pilot.md) · [Replication](replication.md)",
        "The generated examples give a strong incentive to trust the latest feedback. On the main evaluation "
        "bodies that incentive reverses. This observation motivated two follow-ups. First, change how often helpful "
        "and harmful examples appear. Second, expose the network to more kinds of tasks and reporting errors.",
        "## Why ordinary training often chooses Live",
        "Compare the measured reward of the corrected winner with the prior winner at the exact same state. "
        "A gain of 0.2 and a loss of 0.1 produce a ratio of 2. The ratio sums reward differences, so many "
        "small wins can be outweighed by a few large losses. Equal outcomes count toward the total. "
        "A ratio below 1 means prior wins on average in this fixed-history test. This does not predict the "
        "best controller over a whole visit.",
        table(
            ["Sample", "Menus", "Disagree", "Helped", "Hurt", "Gain / loss", "Prior cost", "Live cost"],
            [
                (
                    name,
                    r["n"],
                    r["disagree"],
                    r["helped"],
                    r["hurt"],
                    f"{r['ratio']:.2f}",
                    n(r["cost_prior"]),
                    n(r["cost_live"]),
                )
                for name, r in items
            ],
        ),
        "The main history also has larger endpoint motion errors. Mean per-observation root mean square error "
        f"was {n(study['post']['total']['mean_motion_rmse'])} on post-training records and "
        f"{n(study['main']['total']['mean_motion_rmse'])} on the main histories. Measures use the body’s own "
        "sensor units. They can differ simply because a sensor has a different scale or because the driver "
        "visited different states. They cannot establish why transfer changed.",
        "## Factorial pilot on fits 984 and 985",
        "Reuse exactly the same base weights and training algorithm within each fit. Original keeps the generator "
        "unchanged. Teacher mixes the frozen model’s response at the physical endpoint with the original goal "
        "using a per-world beta draw with shape 0.35 on both sides. Noise adds a reporting error with persistent "
        "correlation between 0 and 0.97, standard deviation up to 0.45, and a 25% chance of no added noise. "
        "Both combines the treatments. The learner sees the reported value. Only the simulator knows the true score.",
        "The independent target uses a Gaussian function of mean squared distance across all sensors. The half-height "
        "radius ranges from 0.15 to 1.2 on a logarithmic scale. Uncertain adds reporting noise to that target. "
        "The independent and uncertain test sets share bodies, mixtures and proposals, with cleanly separated "
        "training and test streams. The original generator’s own interventions remain active in all cells.",
        "Costs below average 8,192 new menus per fit. The second number in each pair uses another history from "
        "the same fit, family, layout and checkpoint, rotating by 32 of 64 rows. This single permutation is "
        "a pilot diagnostic. The main test averages every possible history for a given menu.",
        table(
            ["Model", "Training", "Original", "Shuffle", "Independent", "Shuffle", "Uncertain", "Shuffle"], rows, left=2
        ),
        "### Reference costs by fit",
        table(
            ["Fit", "Test", "Prior", "Live", "Gain / loss"],
            [
                (x["init"], test, n(a["cost_prior"]), n(a["cost_live"]), f"{a['ratio']:.2f}")
                for x in pilots
                for test in diversity.TEST
                for a in [distribution.pool([x["streams"]["dev-" + test]["impact"]])]
            ],
            left=2,
        ),
        "### Relative ranking on each fit",
        table(
            ["Fit", "Training", "Original", "Independent", "Uncertain"],
            [
                (x["init"], mode, *(n(x["methods"][mode][KEY]["scores"][test]["cost"]) for test in diversity.TEST))
                for x in pilots
                for mode in diversity.TRAIN
            ],
            left=2,
        ),
        "Noisy training helped relative ranking on the uncertain test for both seeds and cost reward on the "
        "original test in both. The teacher changes which objectives the learner encounters. Its performance "
        "on tasks deliberately defined by its own predictions would have been circular evidence. These two "
        "exploratory seeds cannot select the live controller. We carried the noise-only treatment into "
        "the independent repeat.",
    )


def replication_note(data):
    short, full, stress_data = data["decisions"], data["driving"], data["cable"]
    tests = data["tests"]
    labels = {
        "choices": "Main missed reward",
        "reversal": "Reversal vs Original",
        "reversal_history": "Reversal vs Menu",
    }
    diagnostic = []
    for case, refs in replication.PAIRS.items():
        for ref in refs:
            for item in ("main", "delayed", "reversal", "moving"):
                measure = data["controls"][case][ref][item]
                diagnostic.append(
                    (LABEL[case], LABEL[ref], item, d(measure["delta"]), bound(measure), measure["higher"])
                )
    return page(
        "# Does ranking help on 12 fresh fits?",
        "[Round 10](README.md) · [Replication plan](replication-plan.md) · [Timing intervention](integrated.md)",
        "Seeds 1020–1031 and starts 180000–180095 were kept separate from the first study. The base network "
        "was trained again. Rank repeats the winning primary short-choice method. Menu removes the extra "
        "16-row record in both training and use. **Both retain the ordinary correction in the forecasts.** "
        "Comparing them measures the value of the added record beyond that shared information.",
        "Average uses mean reward across four simulator ticks when generating labels and feedback. Average menu "
        "also removes the extra record. Noisy uses endpoint reward with randomly corrupted reports. These "
        "changes can alter the training trajectories as well as the labels. Every controller drives using "
        "ordinary unmodified test feedback.",
        "## Three formal replication tests",
        "All changes in this table use loss units. Negative favors Rank. For reversal the entry is the "
        "comparison controller’s reward minus Rank’s, over the second half of a 20-second visit. "
        "Tests use the same direction, win count, paired interval and Holm rules as the first group.",
        table(
            ["Test", "Change", "95% interval", "Wins", "Adjusted p", "Pass"],
            [
                (labels[k], d(m["delta"]), bound(m), m["lower"], n(m["holm"]), "Yes" if m["pass"] else "No")
                for k, m in tests.items()
            ],
        ),
        "## Fixed-history decision costs",
        "Lower is better. The matched shuffle preserves each current menu. Menu and Average menu are "
        "unchanged by the operation, since the extra input is blanked. Prior only is included as a "
        "fixed-history diagnostic and did not drive a full repetition.",
        choice_table(short, ("original", "prior", *replication.CASES[1:])),
        table(
            ["Method", "Cost vs Menu control", "Cost vs shuffled"],
            [
                (LABEL[k], effect(short["main"][k]["contrasts"][ref]), effect(short["main"][k]["contrasts"]["shuffle"]))
                for k, ref in (("rank", "menu"), ("average", "average-menu"))
            ],
        ),
        "Values in parentheses on these differences count fits with **lower** cost. Use the paired full-visit trials "
        "below to check whether a short-choice effect transfers to control.",
        "## Whole-visit reward and failures",
        "Higher reward is better. Parentheses here count **higher** scores than Original. The failure counts "
        "are ordinary-timing resets across 96 visits per mechanism, exactly as in the [first driving test](driving.md).",
        drive_table(full, replication.CASES),
        guard_table(full, replication.CASES),
        "## What changed when we removed the history or changed the feedback?",
        "For this table positive means the first method earned more reward. Intervals are descriptive. "
        "Repeated measurements within a fit stay together in the bootstrap.",
        table(["Method", "Against", "Metric", "Reward change", "95% interval", "Wins"], diagnostic, left=3),
        "## Matched cable visits",
        "True, reported and clean refer to the 64-command post-event window in the [cable study](stress.md). "
        "The last column removes the difference between the clean copies, so baseline performance alone "
        "cannot explain the gain.",
        stress_table(stress_data, replication.CASES),
        "### False reports, reversals and noise",
        "Eight-command cost is clean minus perturbed reward. Smaller is better. The 64-command score "
        "uses the actual goal and keeps all visits.",
        table(
            ["Controller", "Event", "8-command cost", "64-command true", "Clean", "Adjusted change"],
            [
                (LABEL[k], kind, n(r["cost8"]), n(r["post"]), n(r["post_clean"]), d(r.get("effect", {}).get("delta")))
                for kind in ("outlier", "reversal", "noise")
                for k in replication.CASES
                for r in [stress_data["by_kind"][kind][k]]
            ],
            left=2,
        ),
    )


def save(name, value, check=False):
    path = spec.FOLDER / (name + ".md")
    if check:
        if path.read_text() != value:
            raise ValueError(f"Stale study table {path}")
    else:
        path.write_text(value)


def build(check=False, *, group="both"):
    if group != "repeat":
        data = analysis.results_for()
        for name, fn in (("decisions", decisions), ("driving", driving), ("stress", stress_note)):
            save(name, fn(data), check)
        save("training", training_note(), check)
        save("diversity", diversity_note(), check)
    if group != "first":
        save("replication", replication_note(analysis.results_for("repeat-")), check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--group", choices=("first", "repeat", "both"), default="both")
    args = parser.parse_args()
    build(args.check, group=args.group)
