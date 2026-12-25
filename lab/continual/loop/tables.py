"""Readable, deterministic tables derived from the portable measurements."""

from . import archive, cohort, scale, streaming, utility

LABELS = {
    "learned": "AQ requests",
    "twice": "AQ every packet",
    "previous-matched": "Earlier weights on AQ schedule",
    "previous-full": "Earlier every packet",
    "previous-requests": "Earlier requests",
    "rank": "Rank",
    "rank40": "Rank at 40 ms",
    "idle": "No commands",
    "fit460": "Fit 460",
    "single": "Single pass",
    "long-mixed": "Long Mixed",
    "long-changing": "Long Changing",
    "full": "Stream every packet",
    "stream": "Stream requests",
    "once": "Once per cycle",
    "erased": "Erase state",
    "shuffled": "Shuffled",
    "even": "Even",
    "stale": "Stale packet",
    "repeat": "Repeat input",
    "direct": "Direct",
    "physics": "Physics first",
    "longer": "Physics + equal goal practice",
    "matched": "Physics at equal total updates",
    "adaptive": "Physics with requests",
    "physics-direct": "Physics − Direct",
    "direct-learned": "Direct with requests",
    "cohort": "Stream requests",
    "cohort-full": "Stream every packet",
    "direct-full": "Direct every packet",
    "physics-full": "Physics every packet",
}
BODIES = {"raw_drone": "Raw drone", "cartpole": "Cartpole", "quad": "Quad", "tanks": "Tanks"}


def label(key):
    if key in LABELS:
        return LABELS[key]
    return BODIES.get(key, key.replace("-", " ").replace("_", " ").capitalize())


def number(x, precision=4):
    return "—" if x is None else f"{x:.{precision}f}"


def estimate(row, p=4):
    return f"{number(row['gain'], p)} [{number(row['low'], p)}, {number(row['high'], p)}]"


def table(columns, rows):
    def line(items):
        return "| " + " | ".join(str(a) for a in items) + " |"

    header = columns.split("|")
    result = [line(header), line(["---"] + ["---:"] * (len(header) - 1))]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Unexpected columns for {columns}")
        result.append(line(row))
    return "\n".join(result)


def effect_rows(tests, reference):
    return table(
        "Difference|Gain [95% interval]|Improved runs|Adjusted p|Cleared criteria",
        (
            (
                label(key) + ("" if key == "physics-direct" else f" − {reference}")
                if reference
                else "Requests − " + label(key),
                estimate(row),
                f"{row['positive']}/{len(cohort.FITS)}",
                number(row["adjusted"], 5),
                "yes" if row["passed"] else "no",
            )
            for key, row in tests.items()
        ),
    )


def performance(rows, keys, *, name=label):
    return table(
        "Policy|Mean|0 ms|40 ms|First ≈5 s|Last 10 s|Four more bodies|Calls per 80 ms",
        (
            (
                name(k),
                *(number(v) for v in (a["mean"], *a["margins"], a["early"], a["late"], a["transfer"], a.get("calls"))),
            )
            for k in keys
            for a in [rows[k]]
        ),
    )


def bodies(rows, keys, *, name=label):
    return table(
        "Body|" + "|".join(name(k) for k in keys),
        ((label(b), *(number(rows[k]["bodies"][b]) for k in keys)) for b in archive.BODIES),
    )


def failures(rows, keys, *, name=label):
    counted = tuple(sorted(rows[keys[0]]["ordinary"]))
    return table(
        "Policy|" + "|".join(label(k) + " 0 / 40 ms" for k in counted),
        ((name(k), *(f"{rows[k]['ordinary'][b]} / {rows[k]['delayed_failures'][b]}" for b in counted)) for k in keys),
    )


def guard_checks(study, keys):
    out = []
    for k in keys:
        v = study["guards"][k]["decision"]
        names = lambda a: ", ".join(label(s) for s in a) or "none"
        out.append((label(k), "yes" if v["against_rank"] else "no", names(v["increased"]), names(v["losses"])))
    return table("Policy|Passed against Rank|Higher failure counts at 0 ms|Consistent losses", out)


def controlled(study, keys):
    metrics = {
        "early": "Motor reversal, first 2 s",
        "late": "Motor reversal, last 10 s",
        "steady_late": "Unchanged motors, last 10 s",
        "long": "60 ms delay",
        "change": "Delay added at 10 s, second half",
        "center": "Center",
        "ring": "Ring",
        "feedback": "Benefit of ring feedback",
        "reversal": "Hidden goal reversal",
        "moving": "Moving goal",
        "moving_benefit": "Benefit of truthful moving feedback",
    }

    def row(k, title):
        v = study["guards"][keys[0]]
        rank = v["means"][k] - v["changes"][k]["gain"]
        return title, number(rank), *(number(study["guards"][m]["means"][k]) for m in keys)

    return table("Intervention|Rank|" + "|".join(label(k) for k in keys), (row(k, t) for k, t in metrics.items()))


def by_fit(study, keys, fits=None, *, name=label):
    fits = cohort.FITS if fits is None else fits
    return table(
        "Seed|" + "|".join(name(k) for k in keys),
        ((n, *(number(study["records"][k]["blocks"][i]) for k in keys)) for i, n in enumerate(fits)),
    )


def study_text(name, study):
    stage = name == "stages"
    if stage:
        keys = ("direct", "matched", "longer")
        shown = keys
    elif name == "primary":
        keys = ("rank", "rank40", "fit460", "idle", "single", "stream", "full")
        shown = (*keys, "once", "shuffled", "even", "stale", "repeat", "erased")
    else:
        keys = ("rank", "direct", "physics", "adaptive")
        shown = (
            *keys,
            "physics-once",
            "physics-shuffled",
            "physics-even",
            "physics-stale",
            "direct-learned",
            "direct-once",
            "direct-shuffled",
            "direct-even",
            "direct-stale",
        )
    rows = study["records"]
    parts = [performance(rows, shown), effect_rows(study["tests"], "Direct" if stage else "Rank")]
    if not stage:
        selected = keys[-3:]
        parts += [
            "### Does the timing of requests help?",
            "The learned schedule must beat both controls using the same number of calls per life. Higher raw reward is better. The tests below form their own family.",
            effect_rows(study["timing"], None),
        ]
    parts += ["### By body", "Rows after the first seven are the separate transfer set.", bodies(rows, keys)]
    if not stage:
        parts += [
            "### Failure events",
            "Total simulator events across all starts. Multiple events within one life count separately. Each cell gives ordinary motors followed by delayed motors.",
            failures(rows, keys),
            guard_checks(study, selected),
            "### Changes in mechanics and goals",
            "The motor switch changes how commands affect movement. The hidden goal switch changes the preferred position while leaving the sensors alone. Both occur ten seconds into a visit. Feedback benefits compare truthful against mismatched feedback on the same task and can exceed one.",
            controlled(study, selected),
        ]
    else:
        parts += ["### Failure events", failures(rows, keys)]
    return "\n\n".join([*parts, "### Each training block", by_fit(study, keys)])


def checks(r):
    parts = [
        "# Paired results",
        "[Overview](README.md) · [Study design](confirmation.md) · [Reproduction](reproduce.md)",
        "The unit of replication is one trained network and its paired reference. We use 12 blocks, eight new starts per block, two motor delays and 20 seconds per visit. Higher mean simulator reward is better. Each of seven primary bodies has equal weight. The four additional bodies are reported separately. An empty call count means this field was outside that comparison.",
        "We resample whole paired blocks 20,000 times for percentile intervals. Each planned family uses one-sided sign tests with Holm correction. A positive conclusion requires a positive mean and lower interval limit, ten or more positive blocks, and adjusted p below 0.05. Diagnostic intervals elsewhere have no multiplicity correction. A reward advantage alone cannot replace the installed controller.",
        "## 1. Direct control and additional readings",
        "[Protocol](confirmation.md). Stream requests an additional reading halfway through each 80 ms interval. Stream every packet uses the very same weights with a fixed 40 ms cadence. Single pass was trained separately. Once per cycle disables the second call on Stream.",
        study_text("primary", r["primary"]),
        "## 2. Physics pretraining",
        "[Protocol](pretraining-design.md). Direct has 6,144 goal updates. The two physics snapshots have 2,048 prediction updates followed by 4,096 and 6,144 goal updates respectively. Equal update count still allows different amounts of computation.",
        study_text("stages", r["stages"]),
        "## 3. Physics followed by online practice",
        "[Protocol](online-design.md). Both networks receive 6,144 goal updates plus 3,072 online practice updates. Physics first also has 2,048 initial prediction updates. Direct and Physics first use every packet. Physics with requests uses the same weights as Physics first. The replay controls marked Physics use its request counts.",
        study_text("post", r["post"]),
        "## What varies across bodies?",
        "The average gain against Rank after physics and online practice is reported again with each primary body omitted in turn. These descriptive differences help identify a result dominated by a single body.",
        table(
            "Body|Gain on body|Gain without this body",
            (
                (
                    label(b),
                    estimate(r["post"]["records"]["physics"]["body_effects"][b]),
                    estimate(r["post"]["records"]["physics"]["leave_out"][b]),
                )
                for b in streaming.MAIN
            ),
        ),
    ]
    parts.extend(allocator(r["allocation"], r["exchange"]))
    if "requests" in r:
        parts.extend(requests(r["requests"]))
    if "utility" in r:
        parts.extend(preferences(r["utility"]))
    return "\n\n".join(parts) + "\n"


def requests(study):
    models = {"benefit": "Estimate call benefit", "trajectory": "Train through trajectory"}
    tests = {"fresh": "Measurement", "private": "No measurement"}
    calibration = study["benefit"]["estimate"]
    return [
        "### Is a request useful at this particular instant?",
        "For each original decision history we compare a grant with a denial, with or without a fresh measurement. Only the current request changes. Later calls can get fresh measurements again. The [individual request test](request-design.md) uses 22 instants, oversampling early decisions. Scores here are sums over four 80 ms cycles, including a fee of 0.005 per optional call.",
        table(
            "Training|Granted call|Mean net value|Positive fraction|Weighted order|Within instant [95% interval]|Removing life and time averages",
            (
                (
                    label,
                    kind,
                    number(v["net"], 6),
                    number(v["better"]),
                    number(v["order"]),
                    estimate(v["time_matched"], 6),
                    estimate(v["within_life"], 6),
                )
                for name, label in models.items()
                for key, kind in tests.items()
                for v in [study[name][key]]
            ),
        ),
        "Within each block, body, delay and instant, compare the actual request probabilities with permuting those probabilities over lives. A positive advantage means allocating calls to these particular histories helps on average at that decision. The last column also removes each life’s average deviation. All intervals resample paired training blocks. These overlapping interventions cannot be added to predict a whole visit.",
        "The same number of calls can be better placed but still cost more than they earn. Compare the expected benefit of sampling the network’s request with denying or granting that one call outright. Later decisions remain free in every case.",
        table(
            "Training|Granted call|Requests − deny [95% interval]|Requests − grant [95% interval]",
            (
                (label, kind, estimate(study[name][key]["over_none"], 6), estimate(study[name][key]["over_all"], 6))
                for name, label in models.items()
                for key, kind in tests.items()
            ),
        ),
        table(
            "Training|Granted call|0 ms advantage|40 ms advantage",
            (
                (label, kind, *(estimate(study[name][key]["delays"][str(d)], 6) for d in archive.DELAYS))
                for name, label in models.items()
                for key, kind in tests.items()
            ),
        ),
        "Only the benefit objective predicts a gain in reward units. Its mean prediction was "
        + number(calibration["predicted"], 6)
        + ". Compare absolute error with predicting zero or the fee alone. The 80% mixture changes the current grant only.",
        table(
            "First grant|Measured net gain|Bias|Absolute error|Always zero|Fee only",
            (
                (kind, *(number(calibration[key][f], 6) for f in ("mean", "bias", "mae", "zero", "fee")))
                for key, kind in {**tests, "mixture": "80% fresh"}.items()
            ),
        ),
        "Training used squared error. It gives more weight to occasional large consequences. A useful ordering of requests can still come with inaccurate estimates of their size.",
        table(
            "First grant|Mean squared error|Always zero|Fee only",
            (
                (kind, *(number(calibration[key][f], 7) for f in ("mse", "mse_zero", "mse_fee")))
                for key, kind in {**tests, "mixture": "80% fresh"}.items()
            ),
        ),
    ]


def preferences(u):
    rows = u["records"]

    def timeline(name, keys):
        return table(
            "Policy|Before|Next 2 s|With old feedback|Final 10 s|With old feedback|Benefit over 10 s",
            (
                (
                    label(k),
                    number(row["true"]["before"]),
                    *(number(row[t][w]) for w in ("first_two", "last_ten") for t in ("true", "previous")),
                    number(row["difference"]["last_ten"]),
                )
                for k in keys
                for row in [u[name][k]]
            ),
        )

    return [
        "## 5. Learning from a hidden goal",
        "[Protocol](utility-design.md). Twelve entirely new training blocks, seeds 201260–201271. Parent follows the physics-first online schedule. Four equal continuations change only the distribution of rewarded goals. Visible always has zero hidden displacement. Fixed and Changing give 60% of lives a hidden displacement. Changing replaces it once. Mixed uses the same replacement with 20% exposure. All five use every 40 ms packet. Rank uses 80 ms.",
        "### Hidden reversal in four families",
        "A new preference appears at ten seconds. Both arms are scored on it. Old feedback continues to describe how well the controller would have done with its previous goal.",
        timeline("reversal", utility.CASES),
        "### Independent continuous redraw on cables",
        "Each block uses 256 new cables with five sensors and three motors. The new preference is independent of the old one.",
        timeline("cable", utility.LEARNED),
        "### Planned comparisons",
        "All six use the final ten seconds. Advantage means the benefit of truthful over stale feedback in the reversal test. Each interval resamples training runs, preserving the physical starts and all worlds.",
        table(
            "Measure|Comparison|Gain [95% interval]|Improved runs|Adjusted p|Cleared criteria",
            (
                (
                    label(m),
                    label(a) + " − " + label(b),
                    estimate(r),
                    r["positive"],
                    number(r["adjusted"], 6),
                    "yes" if r["passed"] else "no",
                )
                for key, (m, a, b) in utility.TESTS.items()
                for r in [u["tests"][key]]
            ),
        ),
        "### Native control and failures",
        performance(rows, utility.CASES),
        "Differences below are descriptive. All include the two motor lags and all seven primary bodies.",
        table(
            "Policy|Difference from Parent|Difference from Visible|Difference from Rank",
            (
                (
                    label(k),
                    estimate(u["parent"][k]),
                    estimate(u["visible"][k]) if k in u["visible"] else "—",
                    estimate(rows[k]["all"]),
                )
                for k in utility.TREATMENTS
            ),
        ),
        failures(rows, utility.CASES),
        "### Historical controller checks",
        "As a retrospective check, compare ordinary control against Rank across all five learned policies, including the parent. Adjust these five comparisons together. The six planned comparisons above remain a separate family. A reward gain also has to survive the protected outcomes below and the [fixed-file comparison](installed.md).",
        effect_rows(u["ordinary"], "Rank"),
        guard_checks(u, utility.LEARNED),
        controlled(u, utility.LEARNED),
        bodies(rows, utility.CASES),
        by_fit(u, utility.CASES, utility.FITS),
    ]


def allocator(a, exchange):
    rows = a["records"]
    keys = ("learned", "shuffled", "even", "twice", "previous-requests", "previous-full", "previous-matched")
    shown = ("learned", "shuffled", "even", "once", "twice", "stale", "repeat", "erased", *keys[-3:])
    return [
        "## 4. Learning the value of the next reading",
        "[Protocol](allocation-design.md). Sixteen new starts per block. AQ uses the same network and physics pretraining. It learns the value of requesting another reading from paired training outcomes. The earlier physics continuation supplies the three comparison rows marked Earlier. The imposed schedule has access to offline information unavailable during deployment.",
        performance(rows, shown),
        effect_rows(a["tests"], None),
        table(
            "Motor lag|Requests − shuffled|Requests − even",
            ((lag, estimate(z["shuffled"]), estimate(z["even"])) for lag, z in zip(archive.DELAYS, a["by_delay"])),
        ),
        bodies(rows, keys),
        failures(rows, keys),
        by_fit(a, keys),
        "### Preserving the population schedule",
        "Could a preference for spending calls early explain a gain? In this additional diagnostic we keep both each life's total and the number of calls at each instant across the 16 matched starts. The three random tapes move "
        + number(exchange["changed"] * 100, 2)
        + "% of decisions. Their average score is "
        + number(exchange["mean"])
        + ". The original schedule minus the reassigned schedules is "
        + estimate(exchange["effect"])
        + ". Differences can reflect clustering within a life as well as situational awareness.",
        table(
            "Cycles after reset|Fraction of optional calls used",
            ((f"{z['first'] + 1}–{z['last'] + 1}", number(z["frequency"], 4)) for z in exchange["periods"]),
        ),
    ]


def diagnostics(r, times):
    checks = [
        ({"direct": "direct-learned", "physics": "adaptive"}.get(name, name), row)
        for name, rows in r["calibration"].items()
        for row in rows
    ]
    phases = r["retention"]["prediction"]
    tests = [(k, z) for k, rows in r["retention"]["control"].items() for z in rows]
    parts = [
        "# Self-estimation, memory and elapsed time",
        "[Overview](README.md) · [Paired reward results](results.md) · [Reproduction](reproduce.md)",
        "## Can it tell when a command is good?",
        "Before reading any outcome, each controller estimates the chance that its first command beats an independent uniform command over the next 40 ms. We measure six alternatives from the same state at eight decisions. The network never sees the alternatives. Ties count as half a win. With 40 ms motor lag, the first 40 ms are completely determined by the past. The correct answer is exactly 0.5 even when the new action matters later.",
        "A smaller Brier score means the forecast is closer to the observed win labels. Rate is a constant estimated from the other eleven fits at that delay. Body also uses the body identity, unavailable to the model. The last column is the expected increase in error from reassigning predictions across starts within the same fit, body, delay and decision. A positive value shows that individual situations carry useful information. A positive value alone does not establish calibration.",
        table(
            "Policy|Lag|Predicted|Observed|Ties|Brier|Rate|Body|Reassignment cost",
            (
                (
                    label(k),
                    x["delay"],
                    *(
                        number(x["all"][v], 5)
                        for v in ("p", "wins", "ties", "brier", "rate_brier", "body_brier", "shuffle_cost")
                    ),
                )
                for k, x in checks
            ),
        ),
        "The following intervals resample paired training blocks. Models sharing a baseline estimated from other fits are statistically dependent. These are descriptive diagnostics. Reward error compares the forecast for a supplied action against carrying forward the last reward. The uncertainty estimate predicts the size of that forecast error. Its benefit is the reduction in mean squared error over a constant based on the other fits.",
        table(
            "Policy|Lag|First predicted / actual|Later predicted / actual|Body Brier − model|Reward error / prior|Uncertainty benefit",
            (
                (
                    label(k),
                    x["delay"],
                    *(" / ".join(number(x[t][v]) for v in ("p", "wins")) for t in ("first", "later")),
                    estimate(x["effects"]["body"], 5),
                    " / ".join(number(x["all"][v]) for v in ("miss", "previous_miss")),
                    estimate(x["effects"]["miss"], 5),
                )
                for k, x in checks
            ),
        ),
        "## Does the network retain its physics predictions?",
        "At each snapshot the same held-out cable worlds receive the same sequence of random actions, one every 80 ms. Each training seed contributes 128 worlds. The table averages steps 9–48. Motion error is the absolute error of the predicted reading change. Stationary predicts no change. Repeat predicts the preceding change. Prior carries the latest reward forward.",
        table(
            "Updates|Motion error|Stationary|Repeat|Reward error|Prior|Predicted absolute error",
            (
                (
                    x["step"],
                    *(
                        number(x["late"][v])
                        for v in ("motion", "stationary", "velocity", "miss", "previous", "absolute")
                    ),
                )
                for x in phases
            ),
        ),
        "## Can an intention survive an interruption?",
        "The first test shows opposite cues to otherwise identical copies. We force the same commands and a disturbance while the goal is obscured. On release the latest reading, its change, last action, feedback and random draws match. The paired advantage of using the correct recurrent state over its twin measures retained information. This test gives each model one call per 80 ms. The gap counts blank intervals following the cue, including the first one whose change can still reveal it. Release follows one additional cue interval.",
        "A separate free movement test lets the controller steer during a disturbance. Online checkpoints use their requested updates. The replay condition applies the commands from an undisturbed twin to a disturbed body. Free minus replay measures the benefit of reacting to the new situation. Recovery is the absolute score over the next 960 ms with the goal visible. These tasks test a short memory and recovery. No explicit plan is decoded.",
        table(
            "Checkpoint|Blank intervals|Correct − swapped state|Free|Free − opposite cue|Free − replay|Recovery",
            (
                (
                    label(k),
                    x["gap"],
                    estimate(x["cue"]),
                    number(x["active"]),
                    estimate(x["effects"]["opposite"]),
                    estimate(x["effects"]["replay"]),
                    number(x["recovery"]),
                )
                for k, x in tests
            ),
        ),
        "## How long does a command take?",
        "These single-thread CPU measurements use four body layouts, three starts each and 250 intervals per visit. The first call issues the initial command. Budget p99 charges each private update to the preceding command. Synchronous p99 charges it to the next packet, when the sequential simulator actually executes it. All times are milliseconds. Simulation, browser rendering and network transport are excluded from controller timing. The last column includes the local simulation itself.",
        table(
            "Case|Budget|First p50|First p99|Budget p99|Synchronous p99|Worst synchronous|Over budget / samples|With simulation p99",
            (
                (
                    label(k),
                    v["packets"]["deadline"],
                    number(v["first"]["median"], 3),
                    number(v["first"]["p99"], 3),
                    number(v["packets"]["p99"], 3),
                    number(v["synchronous_packets"]["p99"], 3),
                    number(v["synchronous_packets"]["worst"], 3),
                    f"{v['synchronous_packets']['misses']} / {v['synchronous_packets']['n']}",
                    number(v["complete_packets"]["p99"], 3),
                )
                for k, v in times.items()
            ),
        ),
        "A skipped update still has a packet slot. Joint and Budget share the first physics-plus-practice fit. Ongoing and No extra share the AG development weights. A fast sequential replay cannot establish hardware scheduling, safe preemption or a hard real-time guarantee.",
    ]
    return "\n\n".join(parts) + "\n"


def score(rows, keys):
    return [number(rows[k]["mean"]) if k in rows else "—" for k in keys]


def pilots(x, metadata):
    m = x["methods"]
    models = metadata["pilots"]

    def key_order(k):
        n = "".join(x for x in k if x.isalpha())
        return len(n), n, int(k[len(n) :] or 0)

    def details():
        for key in sorted(models, key=key_order):
            row = models[key]
            q = row["recipe"]
            yield (
                key.upper(),
                (row["source"] or "—").upper(),
                f"{row['parameters']:,}",
                q["clock"],
                q["variety"],
                f"{q['batch']} × {q['steps']}",
                q["pretrain"],
                q["updates"],
                q["stream"],
            )

    parts = [
        "# Development measurements",
        "[Overview](README.md) · [Experiment decisions](development.md) · [Independent results](results.md) · [Reproduction](reproduce.md)",
        "These are development comparisons. We inspected many designs and intermediate snapshots. Except for the separate width curves these models have one training seed, 1200. Differences across simulation starts cannot establish reliability across training seeds. All signed scores use the native reward, higher is better. A dash means the condition was outside that test.",
        "## Development controls and direct policies",
        "Each row covers the same 32 starts beginning at 300100 on the seven main bodies, both delays. The digits in each pilot name identify the saved optimizer step including any prediction stage in that run. Predecessors have their own counters.",
        table(
            "Checkpoint|Mean|0 ms|40 ms|First ≈5 s|Last 10 s",
            (
                (k.upper(), *(number(y) for y in (v["mean"], *v["margins"], v["early"], v["late"])))
                for k, v in x["direct"].items()
            ),
        ),
        "## Model size and diversity",
        "Three training seeds per row. The same 16 starts per block. Repeat uses the medium network and cycles through 128 generated batches. Different actions can still produce different trajectories. The other rows draw fresh worlds.",
        table(
            "Run|Width|" + "|".join(f"{n:,} updates" for n in scale.POINTS),
            ((label(k), scale.WIDTH[k], *map(number, x["scale"][k])) for k in scale.CASES),
        ),
        "## Training world diagnosis",
        "Each row holds the policy fixed and changes one aspect of the simulated input or physics. This test uses 512 generated lives per setting. It does not change the main evaluation bodies.",
        table(
            "Checkpoint|Reference|Show velocity|Fixed heading|Instant score|Full actuation",
            (
                (
                    k.upper(),
                    *(
                        number(v[s])
                        for s in ("reference", "show-velocity", "fixed-heading", "instant-score", "full-actuation")
                    ),
                )
                for k, v in x["shift"].items()
            ),
        ),
        "## Forecast rehearsal",
        "Random commands on a held-out cable, measured after the first eight steps. Lower absolute error is better.",
        table(
            "Checkpoint|Motion|No motion|Repeat change|Feedback|No feedback change",
            (
                (k.upper(), *(number(row[s]) for s in ("motion", "stationary", "velocity", "miss", "previous")))
                for k, row in x["forecast"].items()
            ),
        ),
        "## Memory of a brief goal",
        "Correct minus swapped state under identical motor history for 1, 2, 4, 8 and 16 blank intervals. The last three columns use separate episodes where the policy steers through an eight-interval gap.",
        table(
            "Checkpoint|1|2|4|8|16|Free|Opposite cue|Replay",
            (
                (
                    k.upper(),
                    *map(number, row["cue"]),
                    *(number(row["moving"][1][j]) for j in ("free", "opposite", "replay")),
                )
                for k, row in x["recall"].items()
            ),
        ),
        "## Learning when to update",
        "The same weights use different clock schedules. Once acts at 80 ms. Every acts at 40 ms. A stale packet consumes a requested slot with the previous reading. The last column includes the mandatory call.",
        table(
            "Run|Requested|Shuffled|Even|Once|Every|Stale|Repeat|Erase|Calls per 80 ms",
            (
                (k.split("-")[0].upper(), *score(row, streaming.METHODS), number(row["learned"]["calls"]))
                for k, row in m.items()
                if k.endswith("-final") and "twice" in row
            ),
        ),
        "### Separating cost sensitivity from movement",
        "On fixed histories we change the price for one call and read the request probability. In separate closed-loop visits we measure the policy again at each price. Low and high split the paired outcomes by the initial request probability. They report the measured future benefit of a call including cost. The policy scores in this table exclude cost.",
        table(
            "Run|Price|Fixed probability|Used|Low benefit|High benefit|Requested|Shuffled|Even|Every",
            (
                (
                    k.upper(),
                    t["price"],
                    *(number(t[b], 6) for b in ("probability", "used", "low", "high")),
                    *(number(t["score"][b]) for b in ("learned", "shuffled", "even", "twice")),
                )
                for k, rows in x["timing"].items()
                for t in rows
            ),
        ),
        "Subtracting 0.02 times price per optional update gives these cost-adjusted per-cycle scores.",
        table(
            "Run|Price|Requested|Shuffled|Even|Once|Every",
            (
                (
                    k.upper(),
                    t["price"],
                    *(number(t["net"][b], 5) for b in ("learned", "shuffled", "even", "once", "twice")),
                )
                for k, rows in x["timing"].items()
                for t in rows
            ),
        ),
        "At price 0.25, compare value estimates with measured benefit at checks during the first 32 cycles and later. This time we split by request probability within each body, lag and exact check time. Only absolute benefit regression has a predicted value in reward units.",
        table(
            "Run|Time|Predicted|Measured|Low half|High half",
            (
                (k.upper(), period, *(number(z[field], 6) for field in ("predicted", "measured", "low", "high")))
                for k, rows in x["by_age"].items()
                for period, z in rows.items()
            ),
        ),
        "### Extra time before the command",
        "Static gives additional internal calls without a time penalty. Wait holds the previous command during those calls. Both use a single recurrent state. The confidence test separately compares the model with uniform alternatives.",
        table(
            "Run|Requested|Shuffled|Even|One|Two|Mean calls",
            (
                (
                    k,
                    *score(m[k], ("learned", "shuffled", "even", "fixed-1", "fixed-2")),
                    number(m[k]["learned"]["calls"]),
                )
                for k in ("l-static", "n-static", "n-wait")
            ),
        ),
        table(
            "Run|Predicted chance|Observed wins|Brier|Reward error|Previous reward error",
            (
                (k.upper(), *(number(y[s]) for s in ("p", "wins", "brier", "miss", "previous_miss")))
                for k, y in x["confidence"].items()
            ),
        ),
        "## Several paths sharing one set of weights",
        "X and Y use a path's own proposal as input for another pass. A charge means that each extra round keeps the previous command in effect for 20 ms. The second charged test uses fresh starts.",
        table(
            "Run|Learned|Shuffled|Even|One path × one call|Three × one|Three × three",
            (
                (k, *score(m[k], ("learned", "shuffled", "even", "1x1", "3x1", "3x3")))
                for k in ("x-final", "y-final", "x-charge", "x-charge-fresh")
            ),
        ),
        "## Predicted private observations",
        "Read the [forecast experiment designs](prediction-design.md) before comparing different rows. The first group and the depth group use different starts. Within each row, Flat supplies the last real input during a private step. Zero skips the private steps. Exact replaces predicted values with privileged measurements for diagnosis only. A blind run withholds the next real packet during the correction.",
        table(
            "Run|Learned|Shuffled|Rotated budgets|Flat|Zero|Exact|Concentrated|Distributed",
            (
                (
                    k,
                    *score(
                        v, ("learned", "shuffled", "rotated", "flat", "extra-0", "exact", "concentrated", "distributed")
                    ),
                )
                for k, v in m.items()
                if k.endswith(("-isolated", "-depth", "-truth", "-isolated-blind")) or k == "av-fresh"
            ),
        ),
        "### Does the network reach an informative future?",
        "At least two paths must advance until distinct commands can affect their outcomes. The share of windows reaching that point is measured from the natural schedule. Accuracy uses an independent full-depth audit, weighted by the absolute difference in true reward. Depth counts projected 40 ms transitions. A common first command makes the earliest informative transition the second, or the third with motor delay.",
        table(
            "Run|Lag|Depth|Reached / windows|Share|Mean true spread|Mean predicted spread|Weighted accuracy",
            (
                (
                    k,
                    x["delay"],
                    x["depth"],
                    f"{x['used']} / {x['windows']}",
                    number(x["compared"], 5),
                    number(x["mean_range"], 6),
                    number(x["predicted_range"], 6),
                    number(x["weighted_accuracy"]),
                )
                for k, v in x["comparison"].items()
                for x in v
            ),
        ),
        "### Is the direction of a forecast useful?",
        "At an ordinary motor timing we perturb the second predicted feedback, leaving earlier evidence and compute allocations unchanged. Truth and crossed are evaluated against the real simulator. These are private diagnostics. The final column includes ties and cases where the intervention does nothing.",
        table(
            "Run|Budget|At least two paths|Different winners|Total|Truth − crossed",
            (
                (k, mode, row["usable"], row["different"], row["total"], number(row["all"]["advantage"], 9))
                for k, v in x["interventions"].items()
                for mode, row in v.items()
            ),
        ),
        "### One changed command over a longer horizon",
        "Hold all subsequent commands identical. AF starts its evaluation at the first possible effect. The later studies start at command issue. Weighted accuracy compares ordering by the model with the real ordering. No value is defined if all pairs tie.",
        table(
            "Run|Motor delay|Intervals|Mean true range|Pairs with different outcomes|Weighted accuracy",
            (
                (
                    k.upper(),
                    v["delay"],
                    v["steps"],
                    number(v["mean_range"], 6),
                    v["pairs"],
                    number(v["weighted_accuracy"]),
                )
                for k, rows in x["suffix"].items()
                for v in rows
            ),
        ),
        "### Returning to a goal while the body keeps moving",
        "The hidden-state swap has a controlled command history. Free and replay involve new physical feedback. Projections are private steps before or after a fresh correction.",
        table(
            "Run|Gap|Cue advantage|Free|Free − replay|Recovery|Before|After",
            (
                (
                    a["method"],
                    a["gap"],
                    *(number(a[k]) for k in ("cue", "free", "free_replay", "recovery", "before", "after")),
                )
                for a in x["rejoin"]
            ),
        ),
        "For AG with projections enabled minus disabled, conditional on one checkpoint, the intervals resample paired batches of simulated lives.",
        table(
            "Measure|Change|95% interval|Positive batches",
            (
                (label(k), number(a["mean"], 5), " to ".join(number(y, 5) for y in a["interval"]), a["wins"])
                for k, a in x["impact"].items()
            ),
        ),
        "## New readings arriving at irregular times",
        "The irregular clock varies the time between packets from 20 to 80 ms. The regular clock uses 40 ms. Each visit spans 20 seconds. Within each row Shuffled reassigns the same private work among equal gaps. Stale and Cleared interfere with evidence and memory respectively.",
        table(
            "Run|Clock|Requested|Shuffled|None|All|Flat|Stale|Cleared|Private steps",
            (
                (
                    k.upper(),
                    clock,
                    *(
                        number(q[n]["score"])
                        for n in ("learned", "shuffled", "none", "all", "flat", "stale", "cleared")
                    ),
                    number(q["learned"]["private_steps"]),
                )
                for k, row in x["events"].items()
                for clock, q in row.items()
            ),
        ),
    ]
    if x.get("arrival_repeats"):
        parts += [
            "### New arrival sequences and fresh starts",
            "Four new groups of twelve starts. Each group uses a different irregular tape. The regular clock stays fixed. Wins count groups where requested steps outscored the indicated intervention. These groups reuse one set of weights per model.",
            table(
                "Run|Clock|Requested|Shuffled|No steps|Flat|All|Stale|Cleared|Wins vs shuffled|Wins vs none",
                (
                    (
                        k.upper(),
                        c,
                        *(
                            number(v["scores"][m]["score"])
                            for m in ("learned", "shuffled", "none", "flat", "all", "stale", "cleared")
                        ),
                        v["wins"]["shuffled"],
                        v["wins"]["none"],
                    )
                    for k, methods in x["arrival_repeats"].items()
                    for c, v in methods.items()
                ),
            ),
            table(
                "Run|Clock|Lag|Requested|Shuffled|No steps|Flat",
                (
                    (
                        k.upper(),
                        c,
                        str(d) + " ms",
                        *(number(v["timings"][m][j]) for m in ("learned", "shuffled", "none", "flat")),
                    )
                    for k, methods in x["arrival_repeats"].items()
                    for c, v in methods.items()
                    for j, d in enumerate(archive.DELAYS)
                ),
            ),
        ]
    if x.get("preference"):
        hidden = x["preference"]
        parts += [
            "## Hidden preferences",
            "[Design and matched controls](preference-design.md). The first test changes the goal by sign reversal. The cable test redraws the preferred position independently. Both interventions occur after the first ten seconds.",
            table(
                "Run|Center|Ring|Center scored on ring|Reversal",
                (
                    (k.upper(), *(number(row[n]) for n in ("center", "ring", "cross", "reversal")))
                    for k, row in hidden["generated"].items()
                ),
            ),
            "On the original four families, use the old preference for reporting feedback after reversal and always score the new one.",
            table(
                "Run|Before|Next 2 s|With old feedback|Final 10 s|With old feedback|Benefit over 10 s",
                (
                    (
                        k.upper(),
                        number(v["true"]["before"]),
                        *(number(v[t][n]) for n in ("first_two", "last_ten") for t in ("true", "previous")),
                        number(v["difference"]["last_ten"]),
                    )
                    for k, v in hidden["reversal"].items()
                ),
            ),
            "On the held-out cable, replace the target with an independent continuous draw.",
            table(
                "Run|Before|Next 2 s|With old feedback|Final 10 s|With old feedback|Benefit over 10 s",
                (
                    (
                        k.upper(),
                        number(v["true"]["before"]),
                        *(number(v[t][n]) for n in ("first_two", "last_ten") for t in ("true", "previous")),
                        number(v["difference"]["last_ten"]),
                    )
                    for k, v in hidden["cable"].items()
                ),
            ),
        ]
    if x.get("effects"):
        study = x["effects"]
        parts += [
            "## What the chosen action changes",
            "[Study design](effect-design.md). Sixteen new starts on seven bodies, two motor lags, eight checks per life and six independent alternative commands per check. After the first action each branch acts on its own observations. All use fresh packets. Each model produces its own histories.",
            table(
                "Run|Training target|Reference|Reward|0 ms|40 ms|Failures by body, 0 / 40 ms",
                (
                    (
                        k.upper(),
                        str(v["horizon"]) + " ms",
                        "Alternatives" if v["centered"] else "Previous feedback",
                        number(v["control"]),
                        *map(number, v["timings"]),
                        ", ".join(
                            f"{label(b)} {counts[0]} / {counts[1]}"
                            for b, counts in v["failures"].items()
                            if any(counts)
                        )
                        or "None",
                    )
                    for k, v in study.items()
                ),
            ),
            "The horizon is elapsed physical time from issuing the command. A row outside the training horizon is a transfer test. The body baseline uses the other starts with the same body and lag. Lower Brier is better. Positive shuffle cost means the particular estimate helps compared with reassigning estimates between starts of the same age and body. A delayed command always ties at 40 ms.",
        ]
        parts += [
            "### What happens if a forecast replaces one measurement?",
            "Keep feedback at its previous value for one packet. Deliver predicted, unchanged or actual sensor readings. Score the next 160 ms from the command that prompted the forecast. In the matched comparison W acts throughout and only the forecast source differs. Gains are relative to unchanged readings. Error is mean absolute error per reading.",
            table(
                "Run|Lag|Error|No motion error|Predicted|Unchanged|Actual|Gain|Matched error|Matched gain",
                (
                    (
                        k.upper(),
                        d,
                        *(number(z[field], 6) for field in ("error", "stationary", "estimated", "unchanged", "actual")),
                        number(z["estimated"] - z["unchanged"], 6),
                        number(fixed["error"], 6),
                        number(fixed["estimated"] - study["w3072"]["sensor"][j]["unchanged"], 6),
                    )
                    for k, v in study.items()
                    for j, d in enumerate(archive.DELAYS)
                    for z, fixed in [(v["sensor"][j], v["common_sensor"][j])]
                ),
            ),
            "BU and BV weight sensory errors by the sensitivity of subsequent rewards. BW receives another body's weights. They have the same direct control architecture as BN and BO. These isolated substitutions are diagnostic interventions. The direct controller itself has no mechanism to insert a sensor forecast during ordinary steering.",
        ]
        for duration in ("40", "80", "120", "160"):
            pairs = [(key.upper(), lag, v["tests"][lag][duration]) for lag in ("0", "40") for key, v in study.items()]
            parts += [
                f"### Score over {duration} ms",
                table(
                    "Run|Lag|Predicted win|Actual|Ties|Brier|Body baseline|Shuffle cost",
                    (
                        (k, d, *(number(row[f], 6) for f in ("p", "win", "ties", "brier", "body_brier", "shuffle")))
                        for k, d, row in pairs
                    ),
                ),
                "Order counts all unequal outcome pairs across seven actions. Alternatives excludes the controller's own action. A predicted tie earns half credit. Small counts unequal pairs with gaps below 0.00001. Weighted uses the absolute reward gap. Effect compares the chosen return with the mean of the six alternatives. The last column gives the error of predicting no effect.",
                table(
                    "Run|Lag|Pairs|Small|Order|Weighted|Alternatives|Effect|Estimate|MAE|Zero MAE",
                    (
                        (
                            k,
                            d,
                            row["ordering"]["count"],
                            row["ordering"]["small"],
                            number(row["ordering"]["accuracy"]),
                            number(row["ordering"]["weighted"]),
                            number(row["alternatives"]["accuracy"]),
                            *(number(row[f], 6) for f in ("effect", "estimate", "mae", "without")),
                        )
                        for k, d, row in pairs
                    ),
                ),
                "Matched comparison on W's histories. Only W acts and continues after each intervention. All readers see the same packets, commands, reward and alternatives. This changes the continuation policy for every other reader.",
                table(
                    "Run|Lag|Order|Weighted|Alternatives|Effect MAE",
                    (
                        (
                            k,
                            d,
                            number(z["ordering"]["accuracy"]),
                            number(z["ordering"]["weighted"]),
                            number(z["alternatives"]["accuracy"]),
                            number(z["mae"], 6),
                        )
                        for k, d, row in pairs
                        for z in [row["common"]]
                    ),
                ),
                "On each policy's own visits, compare its estimated absolute error with its actual error when queried on the chosen command. Each model uses its own training reference. The centered models use three independent random comparisons. The direct readout predicts the same target without the query.",
                table(
                    "Run|Lag|Estimated error|Query MAE|Direct MAE",
                    (
                        (k, d, *(number(row[f], 6) for f in ("predicted_mae", "queried_mae", "direct_mae")))
                        for k, d, row in pairs
                    ),
                ),
            ]
    if x.get("private"):
        from .reconsider import CASES

        parts += [
            "## Thinking without a new reading",
            "All seven [training schedules](private-design.md) use the same parent. In these tests the second call has no new evidence. Scores below subtract 0.005 per extra call, averaged over cycles. Read each model against its own controls. The percentage is the probability of receiving a reading in training.",
            table(
                "Run|Training|Calls|Requested|Shuffled|Even|Exchanged|No extra|Every time",
                (
                    (
                        k.upper(),
                        f"{CASES[k][1]:.0%}",
                        number(rows["requested"]["calls"], 3),
                        *(
                            number(rows[m]["net"], 5)
                            for m in ("requested", "shuffled", "even", "exchange", "none", "all")
                        ),
                    )
                    for k, rows in x["private"].items()
                ),
            ),
            "Raw reward split by motor lag. At the requested times, retain both effects of the call, retain only the recurrent update, send only the new command or remove both effects. The last must give the same physical trajectory as skipping all extra work. Fresh admits a real midpoint reading on the same schedule.",
            table(
                "Run|Lag|Both|State only|Command only|Neither|Fresh|Stale|Shuffled|Exchanged|Every time",
                (
                    (
                        k.upper(),
                        d,
                        *(
                            number(rows[m]["lags"][j], 5)
                            for m in (
                                "requested",
                                "state",
                                "command",
                                "neither",
                                "fresh",
                                "stale",
                                "shuffled",
                                "exchange",
                                "all",
                            )
                        ),
                    )
                    for k, rows in x["private"].items()
                    for j, d in enumerate(archive.DELAYS)
                ),
            ),
        ]
        diag = x["opportunity"]
        parts += [
            "### Is the value estimate useful even if the schedule is weak?",
            "From one identical history, grant and deny the update, then follow each continuation for four cycles. High and low refer to equal halves of the request probabilities within body, motor lag and decision time. Order compares starts in those same groups. Weighted order gives more importance to larger outcome differences. No delayed action can change the first cycle's physical return.",
            table(
                "Run|Lag|Checks|Request|First cycle|Net|Low|High|Order|Weighted|Estimate|Training target|MAE",
                (
                    (
                        k.upper(),
                        d,
                        z["n"],
                        *(
                            number(z[field], 6)
                            for field in (
                                "probability",
                                "first_cycle",
                                "net",
                                "low",
                                "high",
                                "accuracy",
                                "weighted",
                                "predicted",
                                "target",
                                "mae",
                            )
                        ),
                    )
                    for k, v in diag["probes"].items()
                    for d, z in zip(archive.DELAYS, v["lags"], strict=True)
                ),
            ),
            "The estimate converts the logit to reward units only when trained to regress gain. BS was trained without a fee. The descriptive net column charges all schedules equally. Stale and Fresh in the preceding table have matching clock and feedback windows. Repeating without a reading changes these windows too.",
            "Diagnostic change to the request probability of BQ only. Sharpen the logit fivefold and separately match that run's new budget. All forced one- and two-call controls must reproduce identical physical results.",
            table(
                "Run|Calls|Net|Shuffled|Even|Exchanged|No extra|Every time",
                (
                    (
                        label,
                        number(v["requested"]["calls"]),
                        *(number(v[m]["net"], 6) for m in ("requested", "shuffled", "even", "exchange", "none", "all")),
                    )
                    for label, v in (("BQ", x["private"]["bq"]), ("BQ ×5", diag["sharp"]))
                ),
            ),
        ]
    parts += [
        "## How each checkpoint was trained",
        "A checkpoint label gives the pilot and saved step. Goal updates is the planned optimizer schedule even for an intermediate checkpoint. The stream controls world draws. The source checkpoint supplies initial weights, never a live teacher. Exact schedules and identities are in the development index.",
        table(
            "Checkpoint|Source|Parameters|Clock|Data variant|Batch × steps|Prediction updates|Goal updates|Stream",
            details(),
        ),
    ]
    return "\n\n".join(parts) + "\n"


def capacity_label(key):
    return {
        "baseline": "Baseline",
        "longer": "Longer · 4× training",
        "wider": "Wider · 256",
        "retain": "Keep forecasting",
        "expanded": "Wider + longer",
    }[key]


def capacity_results(results):
    """The eight paired scaling blocks have a separate decision rule."""
    keys = tuple(results["records"])
    parts = [
        "# What do more data and more parameters buy?",
        "[Overview](README.md) · [Design](capacity-design.md) · [Reproduction](reproduce.md)",
        "Eight paired training runs with fresh starts. Baseline uses the original physics-first files. Longer repeats the same recipe with four times as many updates in all three stages. Wider changes the recurrent width from 128 to 256. Retain keeps practicing predictions during the goal stage. Each method uses one recurrent controller and receives every available 40 ms packet in the main comparison.",
        "## Primary comparison after online practice",
        table(
            "Change from baseline|Mean gain [95% interval]|Improved runs|Adjusted p|Cleared criteria",
            (
                (
                    capacity_label(k),
                    estimate(v),
                    f"{v['positive']}/{len(results['fits'])}",
                    number(v["adjusted"], 5),
                    "Yes" if v["passed"] else "No",
                )
                for k, v in results["tests"].items()
            ),
        ),
        "Intervals resample the eight paired training blocks. The adjusted one-sided sign test accounts for these three comparisons. This experiment is too small to qualify a replacement for the installed model.",
        "## Does the wider network benefit more from training?",
        "We added Wider + longer after seeing Baseline, Longer and Wider on the first training block. This exploratory family has its own correction. It uses the same eight blocks. The last row subtracts the benefit of longer training at width 128 from that benefit at width 256, within each block.",
        table(
            "Comparison|Mean gain [95% interval]|Improved runs|Adjusted p",
            (
                (title, estimate(v), f"{v['positive']}/{len(results['fits'])}", number(v["adjusted"], 5))
                for key, title in (
                    ("experience", "More training at width 256"),
                    ("width", "More parameters with 4× training"),
                    ("interaction", "Difference in training gains"),
                )
                for v in [results["interactions"][key]]
            ),
        ),
    ]
    for stage, title in (("records", "After online practice · 40 ms"), ("goals", "Before online practice · 80 ms")):
        rows = results[stage]
        parts += [
            "## " + title,
            performance(rows, keys, name=capacity_label),
            bodies(rows, keys, name=capacity_label),
            failures(rows, keys, name=capacity_label),
            by_fit({"records": rows}, keys, results["fits"], name=capacity_label),
        ]
    parts += [
        "## Does the motion forecast still work after goal training?",
        "Mean absolute change prediction error under the same random commands on unseen spring cables. Smaller is better. The two references reuse the previous measurement or extrapolate at constant velocity. Baseline and Keep forecasting share the exact starting weights after physics. A larger error can reflect a stale output or different hidden states. It cannot establish that the internal representation of motion is gone.",
        table(
            "Run|Parameters|After physics|After goals|Unchanged|Velocity",
            (
                (
                    capacity_label(k),
                    results["parameters"][k],
                    number(v["physics"]["motion"], 6),
                    *(number(v["goals"][field], 6) for field in ("motion", "stationary", "velocity")),
                )
                for k, v in results["prediction"].items()
            ),
        ),
        "## Can it distinguish different commands?",
        "After online practice, compare seven alternatives including the issued command, with the controller reacting to the new observations in each trial. The order statistic weights each nonzero pair by the absolute difference in reward. Fixed history means all readers saw exactly the observations and commands of Baseline. An em dash means every outcome tied. At 160 ms we are testing beyond the trained horizon.",
        table(
            "Run|Lag|Horizon|Weighted order|Fixed history|Gap MAE|Zero gap MAE|Fixed gap MAE|Sensor MAE|Fixed sensor MAE",
            (
                (
                    capacity_label(k),
                    lag,
                    ms,
                    number(z["ordering"]["weighted"]),
                    number(z["common"]["ordering"]["weighted"]),
                    number(z["mae"], 6),
                    number(z["without"], 6),
                    number(z["common"]["mae"], 6),
                    number(v["sensor"]["error"], 6),
                    number(v["common_sensor"]["error"], 6),
                )
                for k, t in results["interventions"].items()
                for lag, v in t.items()
                for ms, z in v["tests"].items()
            ),
        ),
        "Gap MAE is the absolute error of the predicted advantage over the mean of six alternatives. Zero gap MAE shows the error of always predicting equality. Sensor MAE measures the first 40 ms reading even in the longer return test.",
    ]
    return "\n\n".join(parts) + "\n"


def action_results(study):
    """Compare local forecasts on identical histories with autonomous visits."""
    parts = [
        "# What would a small change in force do?",
        "[Overview](README.md) · [Learning objectives](slope-design.md) · [Measurements](direction-design.md) · [Gradient check](interference.md)",
        "These are development results from one common training parent, W. Each controller visited 16 new starts beginning at 328000 on each of eleven bodies and two motor timings. The action probes use the seven main bodies, with eight checks in each visit. All visits use fresh 40 ms observations and direct motor outputs. No alternative outcomes enter the controllers.",
        "## Actual steering",
        table(
            "Run|Main mean|0 ms|40 ms|Four more bodies|Failures by body, 0 / 40 ms",
            (
                (
                    k.upper(),
                    number(v["control"]),
                    *map(number, v["timings"]),
                    number(v["transfer"]),
                    ", ".join(
                        f"{label(b)} {counts[0]} / {counts[1]}" for b, counts in v["failures"].items() if any(counts)
                    )
                    or "None",
                )
                for k, v in study.items()
            ),
        ),
        "## Small changes on a fixed trajectory",
        "W sends all real commands. We record forecasts for the actual command and two opposite small changes. Then we fork the simulator and let W react to each consequence. Each measurement is the mean reward over the indicated horizon. Weighted order gives larger gaps more weight. A tie in the prediction splits credit. A tie in the true outcome contributes no ordering information.",
        "Gain over random compares choosing the predicted better sign with a coin flip. Gain over W compares that same choice with keeping the original command. Best over W uses the better of the two measured outcomes. Neither counts the fraction of cases where neither change improves W. These comparisons quantify what a forecast could offer. The real controller has no rule for substituting a command.",
    ]
    parts += [
        "### How distinct were the changes?",
        "The probe clips command coordinates to the legal interval. Separation is the average distance between opposite changes per motor. The last two columns count exactly tied forecast gaps and true 160 ms gaps.",
        table(
            "Pilot|Lag|Clipped|Separation|Forecast ties|Real ties",
            (
                (
                    k.upper(),
                    lag,
                    number(z["clipped"]),
                    number(z["separation"]),
                    z["order"]["forecast_ties"],
                    z["order"]["ties"],
                )
                for k, v in study.items()
                for lag in ("0", "40")
                for z in [v["nudges"][lag]["160"]]
            ),
        ),
    ]
    for ms in ("40", "80", "120", "160"):
        parts += [
            f"### {ms} ms",
            table(
                "Run|Lag|Unequal|Order|Weighted order|Gap MAE|Predict zero|Gain over random|Gain over W|Best over W|Neither",
                (
                    (
                        k.upper(),
                        lag,
                        z["order"]["count"],
                        number(z["order"]["accuracy"]),
                        number(z["order"]["weighted"]),
                        number(z["order"]["mae"], 7),
                        number(z["order"]["zero_mae"], 7),
                        number(z["gain_random"], 7),
                        number(z["gain_w"], 7),
                        number(z["best_w"], 7),
                        number(z["neither"]),
                    )
                    for lag in ("0", "40")
                    for k, v in study.items()
                    for z in [v["nudges"][lag][ms]]
                ),
            ),
        ]
    parts += [
        "## Larger alternatives, fresh starts",
        "The 160 ms test with six uniform alternatives per command. Own visits use each controller's trajectories. Fixed visits use the same commands, history and future controller throughout. All ordering columns are weighted by the absolute outcome difference. Ties in true return carry zero weight. The Brier baseline estimates the win frequency from the remaining starts for each body and motor lag.",
        table(
            "Run|Lag|Own order|Fixed order|Fixed alternatives only|Own Brier|Body baseline|Sensor MAE|Gain from a forecast",
            (
                (
                    k.upper(),
                    lag,
                    number(row["ordering"]["weighted"]),
                    number(row["common"]["ordering"]["weighted"]),
                    number(row["common"]["alternatives"]["weighted"]),
                    number(row["brier"], 6),
                    number(row["body_brier"], 6),
                    number(v["common_sensor"][j]["error"], 6),
                    number(v["common_sensor"][j]["estimated"] - study["w3072"]["sensor"][j]["unchanged"], 7),
                )
                for j, lag in enumerate(("0", "40"))
                for k, v in study.items()
                for row in [v["tests"][lag]["160"]]
            ),
        ),
        "Fixed alternatives only excludes W's own command. The last two columns replace the first new sensor readings on W's history and withhold the first feedback in every copy. Gain from a forecast measures 160 ms reward compared with repeating the previous readings. The controller receives genuine observations again at later times.",
    ]
    return "\n\n".join(parts) + "\n"


def interaction_results(study):
    """Report relationships, fixed-actor interventions, actual control and possible confounds separately."""
    parts = [
        "# What did a second exchange between motors change?",
        "[Overview](README.md) · [Training conditions](coupling-design.md) · [Four corners](interaction-design.md) · [One-motor changes](direction-design.md)",
        "Each of these experiments started from the same development parent. W acts on the common histories. The remaining networks give forecasts without affecting the trajectory. The separate steering visits use the motor outputs of each network on their own. All measurements include 16 fresh starts at each lag. No deployment claim follows from a single training parent.",
        "## Direct steering",
        "BX, BY and BZ are the single-call baselines. CD, CF and CH prepare without seeing the command. CE, CG and CI see it on both calls. CJ, CK and CL see it twice but withhold the other motors’ new values on the second call. The extra computation trains and measures forecasts. It never picks an action during a steering visit.",
        table(
            "Pilot|Main seven|0 ms|40 ms|Four more|Failures by body, 0 / 40 ms",
            (
                (
                    k.upper(),
                    number(v["control"]),
                    *map(number, v["timings"]),
                    number(v["transfer"]),
                    ", ".join(
                        f"{label(b)} {counts[0]} / {counts[1]}" for b, counts in v["failures"].items() if any(counts)
                    )
                    or "None",
                )
                for k, v in study.items()
            ),
        ),
        "## Does the sign of one motor’s effect depend on another?",
        "For each pair of motors, measure four outcomes at the corners of a rectangle. Mixed error is the absolute error of the predicted interaction. Zero is the error from always predicting no interaction. Lower error is better. A robust flip requires opposite preferences with both reward gaps greater than 0.00001 in magnitude.",
        "Real flips counts motor comparisons. Predicted flips uses the same threshold. Both edges is the mean credit for correctly predicting both preferences when a real flip occurred, with half credit per predicted tie. Robust requires both signs to be right and both predicted gaps to exceed the threshold. No flips makes the last two measures undefined. Order weights all four edges by their absolute reward gaps.",
    ]
    for kind, title in (("wide", "Wide changes · ±0.7"), ("local", "Small changes · ±0.1 about the original")):
        for ms in ("40", "160"):
            parts += [
                f"### {title} · {ms} ms",
                table(
                    "Pilot|Lag|Mixed error|Zero|Largest predicted|Real flips|Predicted flips|Both edges|Robust|Order",
                    (
                        (
                            k.upper(),
                            lag,
                            number(z["mae"], 7),
                            number(z["zero_mae"], 7),
                            number(z["max_abs_prediction"], 8),
                            z["flip_count"],
                            z["predicted_flips"],
                            number(z["flip_both"]),
                            number(z["robust_both"]),
                            number(z["order"]["weighted"]),
                        )
                        for lag in ("0", "40")
                        for k, v in study.items()
                        for z in [v["corner"][lag][kind][ms]]
                    ),
                ),
            ]
    parts += [
        "### Withhold the other motors’ new information from trained Joint weights",
        "Only the private query changes. The model weights, candidate, past and actual movement stay fixed. A degradation could reflect the change from its training distribution. Compare it with the separately trained Local controls above.",
        table(
            "Pilot|Lag|Range|Joint error|Masked error|Joint order|Masked order|Robust joint|Robust masked",
            (
                (
                    k.upper(),
                    lag,
                    kind,
                    number(a["mae"], 6),
                    number(b["mae"], 6),
                    number(a["order"]["weighted"]),
                    number(b["order"]["weighted"]),
                    number(a["robust_both"]),
                    number(b["robust_both"]),
                )
                for k, v in study.items()
                if v["masked"]
                for lag in ("0", "40")
                for kind in ("wide", "local")
                for a, b in [(v["corner"][lag][kind]["160"], v["masked"][lag][kind]["160"])]
            ),
        ),
        "## Would small changes help this model’s own command?",
        "The common test centers perturbations on W's issued command. The own test centers them on each model’s actual command and lets that same model react. It uses 16 separate starts beginning at 329000. Weighted order gives larger gaps more weight. Gain compares the better predicted direction with leaving the command unchanged. The per-body range removes one primary body at a time from the common test.",
        table(
            "Pilot|Lag|Common order|Low|High|Own order|Own gain|Best gain|Ties|Clipped|Separation",
            (
                (
                    k.upper(),
                    lag,
                    number(v["nudges"][lag]["160"]["order"]["weighted"]),
                    number(min(z)),
                    number(max(z)),
                    number(q["order"]["weighted"]),
                    number(q["gain_w"], 7),
                    number(q["best_w"], 7),
                    q["order"]["forecast_ties"],
                    number(q["clipped"]),
                    number(q["separation"]),
                )
                for k, v in study.items()
                for lag in ("0", "40")
                for q in [v["own"][lag]["160"]]
                for z in [[w for w in v["sensitivity"][lag]["without"].values() if w is not None]]
            ),
        ),
        "The final three columns count predicted ties and report the fraction of clipped motor coordinates and the mean separation between the two changed commands. The maximum separation is 0.2 per coordinate.",
        "## Does the answer change after the training horizon?",
        "Early checks begin at cycles 0, 3, 8 and 16. Later checks begin at 32, 63, 125 and 224. Cycle 32 starts after a whole online training life. Each check measures 160 ms. Common order uses small changes about W. Own order uses all pairs over the seven commands in each controller's separate visit. The probability columns compare the model's own estimate with its measured win rate. Target horizons differ for W. The body baseline leaves out the current start.",
        table(
            "Pilot|Lag|Age|Common order|Own order|Forecast|Wins|Brier|Body baseline",
            (
                (
                    k.upper(),
                    lag,
                    age,
                    *(number(z[field], 5) for field in ("order", "own_order", "p", "win", "brier", "baseline")),
                )
                for k, v in study.items()
                for lag in ("0", "40")
                for age, z in v["sensitivity"][lag]["age"].items()
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"


def challenger_tables(values):
    """Same decision diagnostic for one pilot or for a mean over training blocks."""
    examples = list(values)
    return [
        "### Can the model recognize when its own action can be improved?",
        "Fifteen of the 21 possible pairs compare two random commands. These columns restrict the test to the six comparisons against the action actually sent. Each pair is weighted by the absolute difference in realized reward. Keep always predicts a win for the sent action. Upside is the share of the available improvement identified when the alternative really wins. Downside measures recognition of harm. A forecast tie gets half credit. One switch draws just one challenger uniformly and follows the forecast. All measures use each policy’s own histories at 160 ms.",
        table(
            "Method|Lag|Weighted|Keep|Upside|Downside|One switch gain|One switch possible",
            (
                (
                    key,
                    lag,
                    *(
                        number(row[k], 6)
                        for k in ("weighted", "keep", "upside", "downside", "single_gain", "single_possible")
                    ),
                )
                for key, lag, row, _ in examples
            ),
        ),
        "With six challengers, the gap to the best possible result has three parts. Overlooked counts improvement lost by nominating the wrong challenger. Declined counts improvements the prediction would reject even after nominating a good alternative. Harm measures the cost of replacing a better sent command. The first three columns sum to missed reward. Accepted minus harm gives the actual gain from following the top forecast. Ties split probability evenly.",
        table(
            "Method|Lag|Overlooked|Declined|Harm|Accepted",
            (
                (key, lag, *(number(v[k], 6) for k in ("overlooked", "declined", "harm", "accepted")))
                for key, lag, _, v in examples
            ),
        ),
    ]


def credit_results(x):
    """Keep the one-off forecast comparison separate from evidence of actual steering."""
    from . import joint

    study = x["credit"]
    parts = [
        "# Can the model learn to remember which actions matter?",
        "[Overview](README.md) · [Design](credit-design.md) · [Local action test](direction-design.md) · [Motor interaction](coupling-design.md)",
        "All training conditions start at W. These are development results. They use 16 starts on each body and motor timing. W, the common parent, never continued training. CM continued with only the motor objective. Its forecast rows can drift during further practice. See the [design](credit-design.md) for paired conditions.",
        "## Unassisted control",
        table(
            "Pilot|Training|Reward|0 ms|40 ms|Additional bodies|Failures, 0 / 40 ms",
            (
                (
                    k.upper(),
                    joint.MEMORY[k[:-4]].replace("_", " "),
                    number(v["control"]),
                    *map(number, v["timings"]),
                    number(v["transfer"]),
                    ", ".join(
                        f"{label(b)} {counts[0]} / {counts[1]}" for b, counts in v["failures"].items() if any(counts)
                    )
                    or "None",
                )
                for k, v in study.items()
            ),
        ),
        "## Which part of the history receives the learning signal?",
        "Subtract training from the latest write alone from the corresponding full-history training result. The gap-weighted ordering tests use large alternatives and small nudges about W on W’s histories. The own test changes a different controller’s own action in each condition. All measure 160 ms of return. Positive differences favor more history. Control uses whole visits.",
        table(
            "All writes − latest|Control|Transfer|Large 0 ms|Large 40 ms|Small 0 ms|Small 40 ms|Own 0 ms|Own 40 ms",
            (
                (
                    f"{a.upper()} − {b.upper()}",
                    *(
                        number(m(study[a + "3072"]) - m(study[b + "3072"]), 5)
                        for m in (
                            lambda z: z["control"],
                            lambda z: z["transfer"],
                            *(
                                lambda z, lag=d: z["tests"][lag]["160"]["common"]["ordering"]["weighted"]
                                for d in ("0", "40")
                            ),
                            *(
                                lambda z, lag=d, field=f: z[field][lag]["160"]["order"]["weighted"]
                                for f in ("nudges", "own")
                                for d in ("0", "40")
                            ),
                        )
                    ),
                )
                for a, b in (("cn", "bo"), ("cp", "co"), ("cq", "cg"), ("cr", "ci"), ("cs", "ct"))
            ),
        ),
        "## What would happen if we trusted the largest forecast?",
        "This question was added after the pilot designs and before comparing these new forecasts. For each of the eight checks per visit, we have the actual command, six uniformly random alternatives and the private outcomes for all seven. Keep each initial action for 40 ms and then let the same controller respond to its own fresh readings. A higher forecast for a different action may still lead to lower reward. Ties in forecast split the probability of choosing each maximum equally.",
        "Gain is measured over the command actually chosen. Possible is the gain from knowing the best measured alternative in advance, including the original command. Both are mean reward over 160 ms. Gain over uniform compares with a uniform draw among all seven candidates. Neither the highest forecast nor the best actual outcome is used by the controller. It only issues its direct motor output.",
    ]
    for key, name, starts in (
        ("effects", "Horizon, reference and sensor weighting", 322000),
        ("slopes", "Motor teaching", 328000),
        ("joint", "Motor interaction", 330000),
        ("credit", "Memory", 332000),
    ):
        parts += [
            f"### {name} · starts from {starts}",
            "Own follows each controller. Fixed gives all readers W’s history, candidates and continuation. Wins and losses are fractions of all questions where the highest forecast would improve or hurt the actual choice. The remaining questions leave reward unchanged.",
            table(
                "Pilot|Lag|Predicted gain|Own gain|Possible|Wins|Losses|Fixed gain|Fixed possible|Fixed over uniform",
                (
                    (
                        k.upper(),
                        d,
                        *(number(z[f], 6) for f in ("predicted_gain", "gain", "possible", "wins", "losses")),
                        *(number(m[f], 6) for f in ("gain", "possible", "over_uniform")),
                    )
                    for k, v in x[key].items()
                    for d in ("0", "40")
                    for t in (v["tests"][d]["160"],)
                    for z, m in ((t["choice"], t["common"]["choice"]),)
                ),
            ),
        ]
    parts += challenger_tables(
        (k.upper(), d, z["challengers"], z)
        for k, v in x["slopes"].items()
        for d in ("0", "40")
        for z in (v["tests"][d]["160"]["choice"],)
    )
    parts.append(
        "The two tables above use the motor teaching pilots at starts 328000–328015. This diagnosis followed the discovery that stronger pair ordering could still lose reward."
    )
    return "\n\n".join(parts) + "\n"


def volatility_results(v):
    from . import volatility

    measures = v["scores"]
    parts = [
        "# Can memory help when a goal changes again?",
        "[Overview](README.md) · [Study design](volatility-design.md) · [Earlier goal study](utility-design.md)",
        "The Single and Hazard curricula have the same expected number of hidden goal changes and the same marginal probability at each moment. Single guarantees one change in eligible lives. Hazard allows none or several. Neither controller sees a change flag. Each has the same twelve parent networks. Fixed, Changing and the original Parent are context.",
        "## Planned contrasts",
        "Hazard minus Single on the same starts. Reward covers four seconds from the assessment boundary with memory intact. Repeated changes the goal at 5 and 10 seconds. Stable holds it fixed. A failed superiority test cannot establish preservation.",
        table(
            "Scenario|Difference [95% interval]|Improved runs|Adjusted p|Cleared criteria",
            (
                (
                    k.capitalize(),
                    estimate(row),
                    f"{row['positive']}/{len(v['fits'])}",
                    number(row["adjusted"], 5),
                    "yes" if row["passed"] else "no",
                )
                for k, row in v["tests"].items()
            ),
        ),
        "## Hidden goals",
        "Early reverses the goal after 1.6 seconds. Other assessments start at 10 seconds. Redraw and Repeated end with the same change to the same new goal. Repeated has a prior change at 5 seconds and can reach a different state. Settled also changes at 5 seconds, then stays fixed.",
        table(
            "Practice|Early|Stable|Reversal|Redraw|Settled|Repeated",
            ((k.capitalize(), *(number(measures[k][s]["mean"]) for s in volatility.SCENARIOS)) for k in measures),
        ),
        "## Is it useful to remember?",
        "Erase only the recurrent tensor immediately before the first post-event feedback. The previous packet, issued command, body and random stream remain the same. Positive differences favor normal memory. Erasing can remove information about mechanics as well as an obsolete goal. There is no such reset during ordinary use.",
        table(
            "Practice|Scenario|First 2 s|Next 2 s|Whole 4 s|Erased|Intact − erased [95% interval]|0 ms difference|40 ms difference",
            (
                (
                    k.capitalize(),
                    s.capitalize(),
                    *(number(row[f]) for f in ("first", "next", "mean", "erased")),
                    estimate(row["memory"]),
                    *(number(row["memory_by_delay"][t]) for t in ("0", "40")),
                )
                for k, records in measures.items()
                for s, row in records.items()
            ),
        ),
        "## How sensitive are the differences to the physical family?",
        "Four-second reward with normal memory, Hazard minus Single. The final column is the held-out family.",
        table(
            "Scenario|Paired mean [95% interval]|" + "|".join(f.capitalize() for f in volatility.FAMILIES),
            (
                (
                    s.capitalize(),
                    estimate(v["comparisons"][s]),
                    *(
                        number(measures["hazard"][s]["by_family"][f] - measures["single"][s]["by_family"][f])
                        for f in volatility.FAMILIES
                    ),
                )
                for s in volatility.SCENARIOS
            ),
        ),
        "## Native control",
        "Each controller receives a fresh reading every 40 ms on every body. The last column lists ordinary and delayed failures separately. Native control is descriptive.",
        table(
            "Practice|Reward|0 ms|40 ms|Additional bodies|Failures, 0 / 40 ms",
            (
                (
                    k.capitalize(),
                    number(row["mean"]),
                    *map(number, row["margins"]),
                    number(row["transfer"]),
                    ", ".join(
                        f"{label(b)} {count} / {row['delayed_failures'][b]}" for b, count in row["ordinary"].items()
                    ),
                )
                for k, row in v["records"].items()
            ),
        ),
        f"The paired native difference was {estimate(v['native'])}. Intervals outside the two planned tests are descriptive.",
    ]
    return "\n\n".join(parts) + "\n"


def order_results(x):
    from . import joint

    main, practice = x["order"], x["practice"]
    parts = [
        "# What does a more accurate forecast buy?",
        "[Overview](README.md) · [Study design](order-design.md) · [Earlier forecasts](credit.md)",
        "These pilots use one common training parent. Changing a loss can improve predictions, change the commands the network makes directly, or do both. The ranking tests are offline. Each controller drives by issuing continuous motor outputs with no external selection step.",
        "## Actual control",
        "The native comparison uses 16 starts from 334000 per body and timing, 20 s each. The practice comparison uses new lives drawn from the action training distribution with a 2.56 s duration. Compare within each column. The rewards are on different tasks.",
        table(
            "Pilot|Training|Practice|Native|0 ms|40 ms|Additional bodies|Failures, 0 / 40 ms",
            (
                (
                    k.upper(),
                    joint.ORDER[k[:-4]].replace("_", " "),
                    number(practice[k]["own"]["reward"]),
                    number(v["control"]),
                    *map(number, v["timings"]),
                    number(v["transfer"]),
                    ", ".join(
                        f"{label(b)} {counts[0]} / {counts[1]}" for b, counts in v["failures"].items() if any(counts)
                    )
                    or "None",
                )
                for k, v in main.items()
            ),
        ),
        "## Does the action ordering transfer?",
        "Gap-weighted order at 160 ms for a common driver W, followed by each controller’s own broad and local alternatives. The local test uses separate starts from 335000 and small opposite changes about that controller’s own motion. A score of 0.5 corresponds to guessing. Each question about a candidate assumes the controller then responds to the actual new observations.",
        table(
            "Pilot|Fixed practice|Fixed native 0 ms|Fixed native 40 ms|Own practice|Own native 0 ms|Own native 40 ms|Local 0 ms|Local 40 ms",
            (
                (
                    k.upper(),
                    number(practice[k]["common"]["160"]["ordering"]["weighted"]),
                    *(number(v["tests"][lag]["160"]["common"]["ordering"]["weighted"]) for lag in ("0", "40")),
                    number(practice[k]["own"]["160"]["ordering"]["weighted"]),
                    *(number(v["tests"][lag]["160"]["ordering"]["weighted"]) for lag in ("0", "40")),
                    *(number(v["own"][lag]["160"]["order"]["weighted"]) for lag in ("0", "40")),
                )
                for k, v in main.items()
            ),
        ),
        "## The decision that was available",
        "Gain compares following the highest forecast with keeping the controller’s actual command for a single intervention. Possible uses the best real outcome in the same seven-command set. Both use the next 160 ms of mean reward. Ties split probability equally. A better forecast by this measure still has to improve ordinary control to count as a better controller.",
        table(
            "Pilot|Practice gain|Practice possible|0 ms gain|0 ms possible|40 ms gain|40 ms possible|0 ms error / equality|40 ms error / equality",
            (
                (
                    k.upper(),
                    *(number(practice[k]["own"]["160"]["choice"][f], 6) for f in ("gain", "possible")),
                    *(
                        number(v["tests"][lag]["160"]["choice"][f], 6)
                        for lag in ("0", "40")
                        for f in ("gain", "possible")
                    ),
                    *(
                        number(q["mae"] / q["without"] if q["without"] else None)
                        for q in (v["tests"][lag]["160"] for lag in ("0", "40"))
                    ),
                )
                for k, v in main.items()
            ),
        ),
        "The last columns divide absolute error of the predicted advantage over the mean of the six alternatives by the error of always predicting equality. Smaller than one improves on that reference.",
        "## Fresh practice worlds for every action pilot",
        "Each pilot answers 3,072 questions on the parent’s fixed history. The first question in each life precedes any experience with that motor mapping. Later questions follow at least eight physical events. The final four columns use 160 ms of reward. Sensor error is a mean absolute error for the next 40 ms reading. All methods use the same price draws and motor noise. This includes the first exploratory cases that motivated the later tests.",
        table(
            "Pilot|Next sensor error|Static error|40 ms|80 ms|120 ms|160 ms|First|Later|Gain over W|Gain over uniform",
            (
                (
                    k.upper(),
                    number(z["sensor"]),
                    number(z["stationary"]),
                    *(number(z[t]["ordering"]["weighted"]) for t in ("40", "80", "120", "160", "first", "later")),
                    number(z["160"]["choice"]["gain"], 6),
                    number(z["160"]["choice"]["over_uniform"], 6),
                )
                for k, row in practice.items()
                for z in [row["common"]]
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"


def consequence_results(series):
    from . import consequence, statistics

    parts = [
        "# Can the shared network use what it learns about different actions?",
        "[Overview](README.md) · [Decision criteria and recipes](consequence-design.md) · [Motor memory controls](wiring-design.md) · [Development results](order.md) · [More alternatives](breadth.md) · [The best two actions](shortlist.md) · [Evaluating confidence](assessment.md)",
        "Every row in a series uses the same twelve independently initialized parents. The controller acts directly in all native tests. Scores use the full 20 s visits, both motor timings and all seven primary bodies. Practice is a matched continuation with only the motor objective. Sensor, wiring and alternative-action tests never tell the controller what to do.",
        "Mean differences resample whole training blocks. Both tests in a pair use the same physical starts. Within a family, adjusted p accounts for the complete list of contrasts. A positive conclusion requires a positive mean and lower limit, at least ten paired improvements and adjusted p below 0.05. Other intervals are descriptive.",
    ]
    for name, result in series.items():
        rows = result["records"]
        spec = consequence.SERIES[name]
        title = {
            "first": "Learning the effects of commands",
            "combined": "Teaching action effects and hidden goals together",
            "scaled": "Four times as many updates",
        }.get(name, label(name))
        parts.extend(
            [
                f"## {title}",
                f"Starts from {spec.native}. Each new continuation uses {spec.updates:,} updates. Each condition costs the same number of real calls at inference. The cost of the private training queries can differ."
                + (
                    " Changes and Together reuse the exact 3,072-update files from the previous series."
                    if spec.short
                    else ""
                ),
                table(
                    "Method|Reward|0 ms|40 ms|Four additional|Practice order|Native order|Gain from top forecast [95% interval]",
                    (
                        (
                            label(k),
                            number(row["mean"]),
                            *map(number, row["margins"]),
                            number(row["transfer"]),
                            number(row["practice"]["order"]),
                            number(row["order"]),
                            estimate(row["own_gain_effect"], 6),
                        )
                        for k, row in rows.items()
                    ),
                ),
                "The two order columns measure gap-weighted accuracy of 160 ms forecasts on the same Parent histories within each distribution. The last column changes a single command on each network’s **own** histories. It gives the difference in mean reward over 160 ms between the command with the highest forecast and keeping the chosen command. Each method still drives unassisted for the reward column.",
                "### Does it adapt when the goal changes?",
                "The hidden goal reverses after ten seconds. Before and after cover ten seconds each. Early covers just the first two seconds after the switch. The old-feedback copy keeps receiving the old score. Both trajectories are evaluated on the changed goal. The interval measures the paired difference from that copy over the second half.",
                table(
                    "Method|Before|Early|After|Old feedback|Effect of current feedback [95% interval]",
                    (
                        (
                            label(k),
                            *(number(row["goal"][f]) for f in ("before", "early", "after", "old")),
                            estimate(row["feedback_effect"]),
                        )
                        for k, row in rows.items()
                    ),
                ),
            ]
        )
        for title, tests in (
            ("Control", result["tests"]),
            ("Ordering", result["ordering"]),
            ("Reward after reversal", result["recovery"]),
        ):
            if not tests:
                continue
            parts.extend(
                [
                    f"### {title} comparisons",
                    table(
                        "Method difference|Mean [95% interval]|Improved runs|Adjusted p|Cleared criteria",
                        (
                            (
                                " − ".join(label(k) for k in pair.split("-")),
                                estimate(v, 5),
                                f"{v['positive']}/{len(result['fits'])}",
                                number(v["adjusted"], 6),
                                "yes" if v["passed"] else "no",
                            )
                            for pair, v in tests.items()
                        ),
                    ),
                ]
            )
        parts.extend(
            [
                "### Visits by body",
                table(
                    "Body|" + "|".join(label(k) for k in rows),
                    ((label(b), *(number(row["bodies"][b]) for row in rows.values())) for b in archive.BODIES),
                ),
                table(
                    "Failures, 0 / 40 ms|" + "|".join(label(b) for b in statistics.FAILURES),
                    (
                        (label(k), *(f"{r['failures'][b][0]} / {r['failures'][b][1]}" for b in statistics.FAILURES))
                        for k, r in rows.items()
                    ),
                ),
                "### Is the forecast sensitive to what a command changes?",
                "The Parent drives the same history and all subsequent responses. Higher order means the network more often predicts which of two commands will do better. Each pair is weighted by its absolute outcome difference. An empty value indicates no unequal pair. Error is the mean absolute error in the original command's advantage over six random commands. Equality always predicts zero advantage.",
                table(
                    "Method|Lag|40 ms|80 ms|120 ms|160 ms|Alternatives only|Small nudges|Error|Equality",
                    (
                        (
                            label(k),
                            d,
                            *(
                                number(q[f], 6)
                                for f in (
                                    "order_40",
                                    "order_80",
                                    "order_120",
                                    "order_160",
                                    "alternatives",
                                    "nudge",
                                    "mae",
                                    "zero",
                                )
                            ),
                        )
                        for k, row in rows.items()
                        for d, q in row["lags"].items()
                    ),
                ),
                "### How often does it expect to beat another action?",
                "Compare each model’s probability estimate with the observed frequency of beating a random command over 160 ms on its own trajectories. Ties count as half a win. Lower Brier scores mean smaller squared probability errors. The body baseline estimates the win frequency from the other starts for that body, delay and training block. Parent and Early were taught a shorter horizon. Return-only practice adds no probability targets.",
                table(
                    "Method|Lag|Predicted|Observed|Brier|Body baseline",
                    (
                        (label(k), d, *(number(q[f], 5) for f in ("estimate", "actual", "brier", "body")))
                        for k, row in rows.items()
                        for d, q in row["lags"].items()
                    ),
                ),
                "### Does the prediction help a decision?",
                "Order here uses each model's own histories. Possible is the gain from knowing the best of seven outcomes before acting. The next columns compare the top forecast on the parent's history with the parent and with random choice. Substitution instead replaces the next unavailable sensor packet with a prediction. Its reference keeps the previous readings. Sensor and static report their respective mean absolute errors.",
                table(
                    "Method|Lag|Own order|Own gain|Possible|Over parent|Over random|Substitution|Sensor|Static",
                    (
                        (
                            label(k),
                            d,
                            *(
                                number(q[f], 6)
                                for f in (
                                    "own_order",
                                    "own_gain",
                                    "possible",
                                    "gain",
                                    "chance",
                                    "substitution",
                                    "sensor",
                                    "static",
                                )
                            ),
                        )
                        for k, row in rows.items()
                        for d, q in row["lags"].items()
                    ),
                ),
                *challenger_tables(
                    (
                        label(k),
                        d,
                        {
                            key.removeprefix("challenger_"): value
                            for key, value in q.items()
                            if key.startswith("challenger_")
                        },
                        q,
                    )
                    for k, row in rows.items()
                    for d, q in row["lags"].items()
                ),
                "### Did it use its motor history?",
                "The two physical histories match exactly under opposite wiring. A copy receives the other wiring's memory while keeping the current input. Memory is the advantage of matching memory over exchanging it. Coast follows the first command with zeros. Closed lets the network correct itself. In both tests the difference covers 160 ms. Neither the unprobed nor the all-zero history can convey a wiring advantage. The data checks enforce both.",
                table(
                    "Method|Memory with new readings [95% interval]|0 ms|40 ms|Coast 0 ms|Coast 40 ms|Order 0 ms|Order 40 ms|First 40 ms order, no lag",
                    (
                        (
                            label(k),
                            estimate(row["memory_effect"], 6),
                            *(
                                number(row["lags"][d][f], 6)
                                for f in ("memory", "memory_coast", "wire_order")
                                for d in ("0", "40")
                            ),
                            number(row["lags"]["0"]["wire_first_order"]),
                        )
                        for k, row in rows.items()
                    ),
                ),
                "The final three columns use the true order of opposite command pulses. The two 160 ms columns use the closed controller. The last uses the immediate physical outcome on an undelayed motor. Early and Parent train for that shorter horizon. The motor-only continuation has inherited forecast outputs without further supervision.",
                "### Which output knows the direction?",
                "Compare the explicit forecast with a proximity test. Which pulse is closer to the motor command that the controller chose? We measure this relationship afterward from the recorded pulses. It never determines a movement.",
                table(
                    "Method|Lag|Coast forecast|Coast proximity|Closed forecast|Closed equal weight|Closed proximity|Both signs right",
                    (
                        (
                            label(k),
                            d,
                            *(
                                number(q[f], 5)
                                for f in (
                                    "coast_order",
                                    "coast_alignment",
                                    "wire_order",
                                    "wire_accuracy",
                                    "motor_alignment",
                                    "wire_both",
                                )
                            ),
                        )
                        for k, row in rows.items()
                        for d, q in row["lags"].items()
                    ),
                ),
            ]
        )
        if spec.corners:
            parts.extend(
                [
                    "### How well do simultaneous commands interact?",
                    "Common histories use the broad four-corner changes. Zero is the error of predicting no interaction. Masked withholds the other motors’ proposed values within each candidate on the second private call. Own nudge uses fresh starts centered on the reader's own command.",
                    table(
                        "Method|Lag|Error|Zero|Masked|Both preferences correct|Own nudge order",
                        (
                            (
                                label(k),
                                d,
                                *(
                                    number(q.get(f), 6)
                                    for f in ("corner_error", "corner_zero", "masked_error", "flips", "own_nudge")
                                ),
                            )
                            for k, row in rows.items()
                            for d, q in row["lags"].items()
                        ),
                    ),
                    "### What if the model could choose a small correction?",
                    "On each controller’s own histories compare the sent command and the two nearby changes. Report the hypothetical gain from the highest prediction and from the best measured outcome. Upside and downside describe the share of the improvement and harm respectively that were recognized in each of the two comparisons to the original action.",
                    table(
                        "Method|Lag|Forecast gain|Possible|Upside|Downside",
                        (
                            (
                                label(k),
                                d,
                                *(
                                    number(q[f], 6)
                                    for f in (
                                        "local_own_gain",
                                        "local_own_possible",
                                        "local_own_upside",
                                        "local_own_downside",
                                    )
                                ),
                            )
                            for k, row in rows.items()
                            for d, q in row["lags"].items()
                        ),
                    ),
                ]
            )
    return "\n\n".join(parts) + "\n"


def wiring_results(study):
    return (
        "\n\n".join(
            [
                "# Was the motor mapping remembered?",
                "[Overview](README.md) · [Paired wiring design](wiring-design.md) · [Independent repeats](consequences.md)",
                "Pilot W and four continuations, 16 new starts beginning at 336000, seven primary bodies, two motor delays. Each pair visits exactly the same physical states. Only the sign of earlier motor commands differs. Both last commands are zero. Exchange only the hidden state when the controller first acts freely.",
                "Positive memory gain means the correct history improved the first decision. Score the next 160 ms with subsequent control active or coasting at zero motor output. Means over a single training parent cannot establish a learning effect.",
                table(
                    "Pilot|Lag|Initial|Silent|After pulses|Coast gain|Memory distance|Motor distance",
                    (
                        (
                            k.upper(),
                            d,
                            *(number(states[z]["closed"]["gain"], 6) for z in ("initial", "silent", "probed")),
                            number(m["coast"]["gain"], 6),
                            number(m["memory_gap"], 5),
                            number(m["command_gap"], 5),
                        )
                        for k, entry in study.items()
                        for d, states in entry.items()
                        for m in [states["probed"]]
                    ),
                ),
                "## What did the model know?",
                "For two new opposite pulses compare the forecast order with the order of the measured returns. Proximity asks whether the better pulse is closer to the model’s actual command. Score both against the same rewards. Equal counts every unequal pair equally. The other order and proximity columns weight larger realized differences more heavily. Without experience there is no way to tell the two wirings apart on the coasting task. A blank indicates that all physical outcomes tied.",
                table(
                    "Pilot|Lag|Test|Initial order|Silent order|After pulses|Equal|Proximity|Both signs right|Leave out one body",
                    (
                        (
                            k.upper(),
                            d,
                            test,
                            *(number(states[z][test]["order"]["weighted"]) for z in ("initial", "silent", "probed")),
                            number(probe["order"]["accuracy"]),
                            number(probe["alignment"]),
                            number(probe["both"]),
                            f"{min(left):.4f} to {max(left):.4f}" if left else "—",
                        )
                        for k, entry in study.items()
                        for d, states in entry.items()
                        for test in ("first", "coast", "closed")
                        for probe in [states["probed"][test]]
                        for left in [[v for v in probe["without"].values() if v is not None]]
                    ),
                ),
                "First measures the initial 40 ms. Coast keeps subsequent motors at zero. Closed restores the actual policy with real readings. Both signs right counts strict correct directions on both wirings at probes where the true preference reverses. The last column recomputes forecast order after dropping one complete body at a time.",
            ]
        )
        + "\n"
    )


def installed_results(study):
    """Report the fixed-file and independent-fit questions separately."""
    from . import installed as files

    rows = study["records"]
    status = lambda x: "yes" if x else "no"
    joined = lambda keys: ", ".join(label(k) for k in keys) or "—"
    sections = [
        "# The weights in the live viewer",
        "[Study and criteria](installed-design.md) · [Independent training runs](results.md) · [Watch a live example](live.md)",
        "Each row uses one file on the same 96 new physical starts, divided into twelve groups of eight. Variation here comes from the simulated situations. The independent training comparisons answer a separate question about how reliably we can produce a good model. All settings are frozen throughout each visit.",
        table(
            "Fixed file|Viewer key|Mean|0 ms|40 ms|Additional bodies|Goal reversed|Cleared both references",
            (
                (
                    label(k),
                    f"`{files.PRESETS[k]}`",
                    number(v["mean"]),
                    *map(number, v["margins"]),
                    number(v["transfer"]),
                    number(study["means"][k]["reversal"]),
                    status(study["both"][k]) if k in files.NEW else "reference",
                )
                for k, v in rows.items()
            ),
        ),
        "The first three scores use the seven main bodies. The next score uses all four additional bodies. Goal reversed is the mean over the final ten seconds of the separate hidden-goal test.",
        "## How often did the gain hold up?",
        "The interval resamples groups of starts. Adjusted p accounts for all twelve comparisons. Criteria include a positive lower bound, at least ten paired improvements and adjusted p below 0.05. Passing the mean comparison alone does not clear the guard tests.",
        table(
            "Difference|Mean [95% interval]|Improved groups|Adjusted p|Primary|0 ms|40 ms|Protected losses|More failures|Guards",
            (
                (
                    f"{label(case)} − {label(ref)}",
                    estimate(test, 5),
                    f"{test['positive']}/12",
                    number(test["adjusted"], 6),
                    status(test["passed"]),
                    status(d["main"]),
                    status(d["delayed"]),
                    joined(d["losses"]),
                    joined(d["increased"]),
                    status(d["passed"]),
                )
                for k, (case, ref) in files.TESTS.items()
                for test, d in ((study["tests"][k], study["guards"][k]["decision"]),)
            ),
        ),
        "## Counts of failures",
        "Entries give the total count over 96 starts with ordinary motors, then the total with 40 ms of lag. Any increase at ordinary speed on a counted body blocks the guard comparison.",
        table(
            "File|" + "|".join(label(k) for k in rows["rank"]["ordinary"]),
            (
                (
                    label(k),
                    *(f"{v['ordinary'][body]} / {v['delayed_failures'][body]}" for body in rows["rank"]["ordinary"]),
                )
                for k, v in rows.items()
            ),
        ),
        "## All protected outcomes",
        "For each outcome, the table gives the difference relative to each reference and the number of groups with a lower value. A negative mean with losses in ten or more groups is a protected loss.",
    ]
    for case in files.NEW:
        sections += [
            f"### {label(case)}",
            table(
                "Outcome|Mean|Versus Fit 460|Losses|Versus Rank|Losses",
                (
                    (
                        label(metric),
                        number(study["means"][case][metric]),
                        *(
                            item
                            for ref in files.CONTROLS
                            for z in (study["guards"][case + "-" + ref]["changes"][metric],)
                            for item in (number(z["gain"], 5), f"{z['negative']}/12")
                        ),
                    )
                    for metric in files.PROTECTED_OUTCOMES
                ),
            ),
        ]
    return "\n\n".join(sections) + "\n"


def corrections(study):
    from . import joint

    parts = [
        "# Teaching the model to improve a command",
        "[Design and gradient scale](correction-design.md) · [Earlier motor teaching](credit.md) · [Independent results](consequences.md)",
        "All pilots start from one development parent. W is the unchanged parent. CM gets extra practice with only the motor loss. BX and BY are the earlier amplified and derivative controls. All other rows vary the two trial actions, the pressure on predictions of their effect, and whether an improving action also teaches the motor output. No action menu is used during control.",
        table(
            "Pilot|Teaching|Seven bodies|Ordinary|Delayed|Additional bodies|Failures 0 ms|Failures 40 ms",
            (
                (
                    key.upper(),
                    joint.CORRECTION[key[:-4]].replace("_", " "),
                    number(v["control"]),
                    *map(number, v["timings"]),
                    number(v["transfer"]),
                    *(int(sum(z)) for z in zip(*v["failures"].values(), strict=True)),
                )
                for key, v in study.items()
            ),
        ),
        "## Would the best forecast improve this action?",
        "These differences measure the effect of replacing one command for 40 ms and following the same policy with fresh feedback. We score the first 160 ms from the command. Zero means no advantage over keeping the command. Possible is the best true gain available. The compared options always include keeping the command. A tied forecast splits the choice evenly.",
        "Wide compares with six uniform alternatives on starts 337000–337015. Nearby compares with two opposite perturbations on separate starts 338000–338015. These are each model’s own histories. Fixed nearby evaluates those same weights on W’s histories on the first set of starts. The forced column removes the original command, even when both changes hurt.",
        table(
            "Pilot|Lag|Wide|Possible|Nearby|Possible|Fixed nearby|Forced nearby|Nearby upside|Nearby downside",
            (
                (
                    key.upper(),
                    lag,
                    number(a["gain"], 6),
                    number(a["possible"], 6),
                    number(b["gain"], 6),
                    number(b["possible"], 6),
                    number(v["nudges"][lag]["160"]["choice"]["gain"], 6),
                    number(v["own"][lag]["160"]["gain_w"], 6),
                    number(b["challengers"]["upside"]),
                    number(b["challengers"]["downside"]),
                )
                for key, v in study.items()
                for lag in ("0", "40")
                for a, b in ((v["tests"][lag]["160"]["choice"], v["own"][lag]["160"]["choice"]),)
            ),
        ),
        *challenger_tables(
            (key.upper(), lag, z["challengers"], z)
            for key, v in study.items()
            for lag in ("0", "40")
            for z in (v["tests"][lag]["160"]["choice"],)
        ),
    ]
    return "\n\n".join(parts) + "\n"


def followthrough_results(series):
    titles = {
        "capacity": "Training duration and model size",
        "first": "Action effects",
        "combined": "Combined training",
        "scaled": "Longer practice",
    }
    blocks = [
        "# What does extra computation buy with the same weights?",
        "[Protocol](followthrough-design.md) · [Scaling](scaling.md) · [Action effects](consequences.md)",
        "The first call always sends a motor command. The simulator advances for 40 ms. Once holds the command for another 40 ms. Private lets the same network update its state and motor output using only the information it already had. Fresh grants the same additional computation and also delivers the latest sensor readings and reward. The three policies experience the same physical time. The trajectory can change after the first command.",
        "The first difference measures the extra update, including an opportunity to change the motor before another reading. The second isolates the value of a fresh packet at that update. A model trained with a packet on every call may handle withheld readings poorly. These measurements do not identify an internal planning algorithm.",
        "Intervals are descriptive paired bootstrap intervals over training runs. Repeated parents and physical starts are shared between sections. Do not pool them as independent measurements.",
    ]
    for name, result in series.items():
        rows = result["records"]
        method_label = capacity_label if name == "capacity" else label
        blocks.extend(
            [
                "## " + titles.get(name, label(name)),
                f"{len(result['fits'])} training runs per row. The same file is used for all three schedules within each row and run.",
                table(
                    "Method|Once|Private|Fresh|Private − once [95% interval]|Improved runs|Fresh − private [95% interval]",
                    (
                        (
                            method_label(k),
                            *(number(v[m]["mean"]) for m in ("once", "private", "fresh")),
                            estimate(v["extra"]),
                            v["extra"]["positive"],
                            estimate(v["information"]),
                        )
                        for k, v in rows.items()
                    ),
                ),
                "### Timing and failures",
                "Counts are total events at 0 and 40 ms motor delay respectively. A visit can contain several events. Power is the mean squared motor output.",
                table(
                    "Method|Calls|0 ms|40 ms|Power|Cart and pole|Quad|Raw drone",
                    (
                        (
                            method_label(k),
                            label(m),
                            *map(number, row["margins"]),
                            number(row["power"]),
                            *(
                                f"{row['ordinary'][b]} / {row['delayed_failures'][b]}"
                                for b in ("cartpole", "quad", "raw_drone")
                            ),
                        )
                        for k, v in rows.items()
                        for m in ("once", "private", "fresh")
                        for row in (v[m],)
                    ),
                ),
                "### Responding to an impulse",
                "In the separate cable worlds the controller gets a brief target cue, then loses the target and reward for 640 ms. Its other motion sensors remain available. A physical impulse starts the interruption. Replay drives a disturbed copy with the commands of the undisturbed twin during the gap. It regains control once visibility returns. The response difference measures the value of reacting to the disturbance. Recovery covers the 960 ms after visibility returns.",
                table(
                    "Method|Window|Free|Replay|Undisturbed|Power|Free − replay [95% interval]|Free − undisturbed [95% interval]",
                    (
                        (
                            method_label(k),
                            label(window),
                            *(number(x[a]) for a in ("free", "replay", "quiet", "power")),
                            estimate(x["response"]),
                            estimate(x["disturbance"]),
                        )
                        for k, v in rows.items()
                        for window in ("gap", "recovery")
                        for x in (v["cable"][window],)
                    ),
                ),
            ]
        )
    return "\n\n".join(blocks) + "\n"


def nominations(study):
    from . import joint

    picked = joint.nominations(study)
    driver, reader = picked["driver"], picked["reader"]
    labels = joint.SCREEN
    qualified = len(picked["adequate"])
    qualifier = (
        f"{qualified} eligible methods matched or beat CM’s reward. Only these were considered for Reader."
        if qualified
        else "No eligible method matched CM’s reward. The fallback allowed every eligible method for Reader. This selection misses the steering condition."
    )
    return (
        "\n\n".join(
            [
                "# Choosing what to repeat across twelve independent fits",
                "[Selection and follow-up protocol](consequence-design.md) · [Independent results](consequences.md) · [Small changes to commands](corrections.md)",
                "Thirty-two fresh starts at 339000–339031 compare a single development fit per candidate. All pilots descend from W. CM received the same amount of extra steering practice as the candidates without any forecast objective. W and CM are references. A high score here only nominates a method for an independent test.",
                f"**Steering** is {driver.upper()} ({labels[driver[:-4]].replace('_', ' ')}), which had the highest unassisted reward among eligible methods. **Reader** is {reader.upper()} ({labels[reader[:-4]].replace('_', ' ')}), selected for how much its forecast would help on W’s identical histories. {qualifier}",
                "The first three columns after the method describe unassisted 20 s control. Fixed gain compares the command with the highest private estimate among seven proposed actions to the action W issued, measured over 160 ms with W responding to new readings. Own gain uses each model’s actual actions, states and responses. A positive fixed gain can coexist with a negative own gain if W left more room for improvement. Neither changes the actual action during a visit.",
                table(
                    "Pilot|Method|Reward|0 ms|40 ms|Fixed gain|Own gain|Fixed order|Own order",
                    (
                        (
                            k.upper(),
                            labels[k[:-4]].replace("_", " "),
                            number(v["control"], 6),
                            *(number(x, 6) for x in v["timings"]),
                            *(number(sum(t["choice"]["gain"] for t in values) / 2, 7) for values in (common, own)),
                            *(
                                number(sum(t["ordering"]["weighted"] for t in values) / 2, 5)
                                for values in (common, own)
                            ),
                        )
                        for k, v in sorted(study.items(), key=lambda item: -item[1]["control"])
                        for own in ([v["tests"][lag]["160"] for lag in ("0", "40")],)
                        for common in ([z["common"] for z in own],)
                    ),
                ),
                "Both order columns are weighted by the absolute difference in reward. Fixed and own use the same history conventions as the gain columns. Ordering all pairs correctly is harder than recognizing just the best alternative. A high average can also hide costly mistakes on a small number of decisions.",
            ]
        )
        + "\n"
    )


def between_results(study):
    """Separate the effect of more work from sensitivity to training at a particular depth."""
    names = {
        "motor_only": "No writes · CM",
        "joint_amplify": "No writes + effects · CE",
        "vary": "Vary",
        "vary_effects": "Vary + effects",
        "hold": "Hold",
        "hold_effects": "Hold + effects",
    }
    methods = ("none", "one", "two", "four", "vary")

    def depth(key, row):
        reference = study["joint_amplify" if key.endswith("_effects") else "motor_only"]["rates"]["none"]
        a = row["rates"]
        return (
            names[key],
            *(number(a[m]["mean"]) for m in methods),
            number(a["two"]["mean"] - a["none"]["mean"]),
            number(a["two"]["mean"] - reference["mean"]),
        )

    parts = [
        "# More computation between real packets",
        "[Protocol](between-design.md) · [Revisions without a new measurement](private-design.md) · [Individual decisions](request-design.md)",
        "One development initialization. Every 40 ms a real reading produces a motor command. The columns vary the number of internal memory writes after sending the command. No extra motor movement or observation is allowed. Vary during training draws a new depth every interval. Hold draws once per life. Both use zero, one or two. Four tests extrapolation.",
        table(
            "Training|None|One|Two|Four|Vary|Two − none, same weights|Two − matched no-write training",
            (depth(k, study[k]) for k in names),
        ),
        "Two different comparisons matter. A gain over skipping private calls on a trained network can mean the network relies on them. The last column also compares with equal driving practice without silent updates, using the matching training objective.",
        table(
            "Training|Calls per 40 ms including the real packet|0 ms|40 ms|Late|Other bodies|Failures on main bodies",
            (
                (
                    names[k] + " · " + m,
                    number(v["calls"] / 2, 2),
                    *(number(x) for x in v["delays"]),
                    number(v["late"]),
                    number(v["transfer"]),
                    v["failures"],
                )
                for k in names
                for m in methods
                for v in [study[k]["rates"][m]]
            ),
        ),
        "## Does the record of the issued command matter?",
        "At each of eight decision points we perturb the issued action. During the next two private updates the network receives the actual command, its opposite perturbation, or no updates. All three send the actual command. The next real packet always reports it correctly. Results average the next 160 ms over the seven primary bodies and both directions. The motor difference is the mean absolute change in the following command.",
        table(
            "Training|True − crossed|Starts better|0 ms|40 ms|True − skipped|Starts better|Motor difference vs crossed|vs skipped",
            (
                (
                    names[k],
                    number(r["truth"]["gain"], 7),
                    r["truth"]["positive"],
                    *(number(v, 7) for v in r["truth"]["delays"]),
                    number(r["skip"]["gain"], 7),
                    r["skip"]["positive"],
                    number(r["motor"], 6),
                    number(r["short"], 6),
                )
                for k in names
                for r in [study[k]]
            ),
        ),
        "Positive starts count the 16 physical starts after averaging bodies, motor lags, times and directions. These starts share one training history. Reading the issued command accurately could help state estimation even if the network never simulates another course of action.",
        "## By body",
        table(
            "Training|Writes|" + "|".join(label(b) for b in archive.BODIES),
            (
                (names[k], m, *(number(study[k]["rates"][m]["bodies"][b]) for b in archive.BODIES))
                for k in names
                for m in methods
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"


def external_results(study):
    """Use the benchmark's positive native scores with equal weight on every domain."""
    main = {
        "idle": "Zero command",
        "random": "Random",
        "rank": "Rank",
        "rank40": "Rank every 40 ms",
        "direct": "Direct + practice",
        "physics": "Physics + practice",
        "parent": "Goal parent",
        "visible": "Visible",
        "fixed": "Fixed",
        "changing": "Changing",
        "mixed": "Mixed",
    }
    scaling = {k + "-eight": main[k] + " · eight" for k in ("idle", "rank", "physics")}
    scaling.update({k: capacity_label(k) for k in ("longer", "wider", "retain", "expanded")})
    rows = study["records"]
    actions = {k: " · ".join(label(v) for v in k.split("-")) for k in rows if k not in main and k not in scaling}
    domains = study["domains"]
    tasks = study["tasks"]
    parts = [
        "# Transfer to the DeepMind Control Suite",
        "[Independent physics protocol](external-design.md) · [Control Suite paper](https://arxiv.org/abs/1801.00690)",
        "MuJoCo "
        + study["versions"]["mujoco"]
        + ", dm-control "
        + study["versions"]["dm-control"]
        + ". The same controller sees unnamed native readings and the preceding reward. There is no retraining on these tasks. Each visit lasts eight seconds. Native rewards range from zero to one. Each domain has equal weight regardless of the number of tasks.",
        "A gain over Rank can coincide with a loss to doing nothing. Compare every result with the zero and random controls. The original task families contain similar mechanisms, including cartpole. This is a separate simulator test, with no evidence about physical hardware.",
        "## Seven paired contrasts",
        table(
            "Training difference|Mean [95% interval]|Improved blocks|Adjusted p|Cleared criteria",
            (
                (
                    " − ".join(main[k] for k in key.split("-")),
                    estimate(v, 6),
                    v["positive"],
                    number(v["adjusted"], 6),
                    "Yes" if v["passed"] else "No",
                )
                for key, v in study["tests"].items()
            ),
        ),
        "We tested these contrasts after seeing the results on our own simulator. The intervals resample paired training blocks. Overlapping comparisons reuse starts and checkpoints. The separate extensions below are descriptive.",
    ]
    for heading, names in (
        ("Main comparisons · 12 blocks", main),
        ("Scaling · eight blocks", scaling),
        ("Action studies · 12 blocks", actions),
    ):
        if not names:
            continue
        baseline = rows["idle-eight" if names is scaling else "idle"]["mean"]
        parts.extend(
            [
                "## " + heading,
                table(
                    "Policy|Score|Over zero command|0 ms|40 ms|Last four seconds|Mean squared command",
                    (
                        (
                            title,
                            number(r["mean"], 6),
                            number(r["mean"] - baseline, 6),
                            *(number(v, 6) for v in r["margins"]),
                            number(r["late"], 6),
                            number(r["effort"], 6),
                        )
                        for k, title in names.items()
                        for r in [rows[k]]
                    ),
                ),
                table(
                    "Policy|" + "|".join(label(k) for k in domains),
                    ((title, *(number(rows[k]["domains"][d], 5) for d in domains)) for k, title in names.items()),
                ),
            ]
        )
    parts.extend(
        [
            "## Scores on all fourteen tasks",
            "Each entry is the mean over the 96 starts and both motor lags. A domain with several tasks is averaged before combining domains.",
            table(
                "Controller|Equal domains|Equal tasks|First four seconds|Last four seconds|Without Reacher",
                (
                    (
                        main[k],
                        *(
                            number(v, 6)
                            for v in (
                                r["mean"],
                                r["equal_tasks"],
                                r["early"],
                                r["late"],
                                sum(x for d, x in r["domains"].items() if d != "reacher") / (len(domains) - 1),
                            )
                        ),
                    )
                    for k in main
                    for r in [rows[k]]
                ),
            ),
            "The original comparison gives the same weight to each domain. An independent review suggested also showing equal task weights and removing Reacher because that domain had an unusually large effect. The sensitivity checks reuse the same data.",
            table(
                "Task|" + "|".join(main.values()),
                (
                    (label(d) + " · " + label(task), *(number(rows[k]["tasks"][j], 5) for k in main))
                    for j, (d, task) in enumerate(tasks)
                ),
            ),
            "## Visits with any positive reward",
            "Fraction of visits in which at least one 40 ms average exceeded zero. On dense tasks, very small positive rewards count. This fraction does not measure success.",
            table(
                "Task|" + "|".join(main.values()),
                (
                    (label(d) + " · " + label(task), *(number(rows[k]["positive"][j], 4) for k in main))
                    for j, (d, task) in enumerate(tasks)
                ),
            ),
        ]
    )
    return "\n\n".join(parts) + "\n"


def response_results(study):
    parts = [
        "## Does the choice of feedback units affect control?",
        "[Follow-up protocol](response-design.md). Four new starts per block. Every score uses the original environment's reward. Only the signal reaching the controller changes. The external tasks normally use positive feedback. The project tasks normally use signed feedback.",
    ]
    for key, title in (("external", "Independent tasks"), ("project", "Project bodies")):
        d = study[key]
        parts.extend(
            [
                "### " + title,
                table(
                    "Method|Positive|Centered|Signed|Muted|Signed − positive [95% interval]|Native − muted",
                    (
                        (
                            label(k),
                            *(number(r["means"][z], 6) for z in ("positive", "centered", "signed", "muted")),
                            estimate(r["signed"], 6),
                            estimate(r["signal"], 6),
                        )
                        for k, r in d["methods"].items()
                    ),
                ),
                "Change in Physics minus Direct when switching from positive to signed feedback "
                + estimate(d["gaps"]["physics-direct"], 6)
                + ". Change in Changing minus Visible "
                + estimate(d["gaps"]["changing-visible"], 6)
                + ".",
            ]
        )
    parts.extend(
        [
            "### Finding the first reward and using it",
            "In the external suite a zero feedback message is identical to the native message until the first positive observation. We check that the very same visits get a positive reward under both conditions. A higher native score here measures the value of the information after that first contact. The two score columns average over every visit, including the ones with no reward.",
            table(
                "Method|Task|Visits with positive reward|Native score|Muted score|Difference",
                (
                    (
                        label(k),
                        x["task"],
                        f"{x['count']} / {x['total']}",
                        number(x["native"], 6),
                        number(x["muted"], 6),
                        number(x["native"] - x["muted"], 6),
                    )
                    for k, items in study["contact"].items()
                    for x in items
                ),
            ),
        ]
    )
    return "\n" + "\n\n".join(parts) + "\n"


def equal_results(study):
    records = study["records"]
    labels = {"equal": "Equal", "direct": "Direct", "physics": "Physics"}

    def omitted(row):
        x = row["blocks"]
        total = sum(x)
        means = [(total - value) / (len(x) - 1) for value in x]
        return number(min(means), 6) + " to " + number(max(means), 6)

    parts = [
        "## Same number of updates after online practice",
        "[Protocol and interpretation](equal-design.md) · [Evaluation in another simulator](external.md)",
        "Equal trades 2,048 goal updates for the same number of random-command prediction updates. Both it and Direct see 9,216 total updates. Physics sees 11,264. All three receive the same final online practice, and here they act every 40 ms.",
        table(
            "Training|Main seven|Extra four|0 ms|40 ms|Failures on main seven",
            (
                (
                    name,
                    number(v["mean"], 6),
                    number(v["transfer"], 6),
                    *(number(x, 6) for x in v["delays"]),
                    v["failures"],
                )
                for key, name in labels.items()
                for v in [records[key]]
            ),
        ),
        table(
            "Comparison|Mean [95% interval]|Improved blocks|Omit one block",
            (
                (
                    " − ".join(labels[x] for x in key.split("-")),
                    estimate(v, 6),
                    str(v["positive"]) + " / 12",
                    omitted(v),
                )
                for key, v in study["tests"].items()
            ),
        ),
        "Omit one block gives the range of paired mean gains when leaving out each training seed in turn. The next table gives the ordinary rewards by training seed.",
        by_fit(study, tuple(labels), name=labels.__getitem__),
        table(
            "Body|" + "|".join(labels.values()),
            ((label(b), *(number(records[k]["bodies"][b], 6) for k in labels)) for b in archive.BODIES),
        ),
        "These are the original matched 420000 visits. The 12 training blocks are the sampling units. Equal uses an early goal snapshot from a longer learning-rate schedule. Physics prediction takes more computation per step.",
    ]
    return "\n" + "\n\n".join(parts) + "\n"


def crossed_results(study):
    def describe(k):
        return " − ".join(label(v) for v in k.split("-"))

    def bounds(interval):
        return "[" + ", ".join(number(v, 6) for v in interval) + "]"

    rows = study["records"]
    tests = study["tests"]
    parts = [
        "## Matched starts across all trained models",
        "[Crossed design](crossed-design.md) · [Matched training budget](equal-design.md)",
        "All twelve training blocks face the same 48 new starts, both motor delays and 14 tasks. The untrained references only need a single run per start. The primary score weights each of seven domains equally. Weighting tasks equally gives four times the influence to Cartpole as to Pendulum.",
        table(
            "Controller|Domains equally|Tasks equally|First four seconds|Last four seconds|0 ms|40 ms",
            (
                (label(k), *(number(x, 6) for x in (v["mean"], v["equal_tasks"], v["early"], v["late"], *v["margins"])))
                for k, v in rows.items()
            ),
        ),
        table(
            "Difference|Mean|Training blocks alone|Starts alone|Both|Positive fits|Positive starts",
            (
                (
                    describe(k),
                    number(v["gain"], 6),
                    *(bounds(v[t + "_interval"]) for t in ("fit", "start", "both")),
                    f"{v['fits']} / 12",
                    f"{v['starts']} / 48",
                )
                for k, v in tests.items()
            ),
        ),
        "Each interval covers the middle 95% of 20,000 paired resamples. The three columns vary which rows and columns are drawn. The last three comparisons were added before this test following independent review. This estimates uncertainty for these particular tasks.",
        table(
            "Difference|All domains|Tasks equally|Lowest after omission|Highest after omission",
            (
                (
                    describe(k),
                    number(v["gain"], 6),
                    number(rows[a]["equal_tasks"] - rows[b]["equal_tasks"], 6),
                    *(
                        label(d) + " " + number(v["omit"][d], 6)
                        for d in (min(v["omit"], key=v["omit"].get), max(v["omit"], key=v["omit"].get))
                    ),
                )
                for k, v in tests.items()
                for a, b in [k.split("-")]
            ),
        ),
        "The final two columns identify which single domain was removed and the remaining six-domain mean difference.",
        table(
            "Controller|" + "|".join(label(d) for d in study["domains"]),
            ((label(k), *(number(v["domains"][d], 6) for d in study["domains"])) for k, v in rows.items()),
        ),
    ]
    return "\n" + "\n\n".join(parts) + "\n"


def spare_results(study):
    pilots = tuple(k for k in study if "learned" in study[k])
    names = {
        "motor_only": "Return only",
        "hold": "Fixed per life",
        "vary": "Variable",
        "available": "Available",
        "metered": "Metered",
        "interrupted": "Interrupted",
        "limited": "Limited",
        "marked": "Marked",
        "marked_limited": "Marked, limited",
        "damped": "Damped",
        "damped_limited": "Damped, limited",
    }
    rate_labels = {
        "learned": "Requested",
        "shuffled": "Shuffled",
        "even": "Even",
        "age": "Same age",
        "none": "Zero",
        "one": "One",
        "two": "Two",
        "free": "Zero price",
        "costly": "Full price",
        "cap1": "Up to one",
        "cap4": "Up to four",
        "cap8": "Up to eight",
        "without": "No flag",
        "matched": "No flag, original counts",
    }
    others = ("shuffled", "even", "age", "none", "one", "two")
    parts = [
        "# Let the network decide how many times to update its memory",
        "[Design and limits](spare-design.md) · [Matched lifetime and timing budgets](spare-exchange.md) · [Random depth controls](between.md)",
        "This pilot reuses one development parent. Every controller receives 500 measurements and sends 500 commands over 20 seconds. Private updates can change only the memory used for the next measurement. A request at the end of the visit can cost resources without helping the recorded score. The main tests permit up to two extra calls after each command.",
        "## Same weights, different assignment of computation",
        "The first two controls preserve the exact number of private calls in each life. The third preserves that number at every elapsed time across lives. The final three always use a fixed number of private updates. Each difference below is the learned schedule's score minus the alternative, on the same weights.",
        table(
            "Training|Requested|Calls per packet|Over shuffled|Over even|Over same age|Over zero|Over one|Over two",
            (
                (
                    names[k],
                    number(r["mean"], 5),
                    number(r["extra"], 4),
                    *(number(r["mean"] - study[k][s]["mean"], 5) for s in others),
                )
                for k in pilots
                for r in [study[k]["learned"]]
            ),
        ),
        "## Is it using the observation clock?",
        "Added after the first two pilots. Marked and Damped add a learnable coefficient for zero elapsed observation time. Damped initially writes less on those steps. The same call counts column removes that coefficient while preserving the original decisions about how much work to do. Unrestricted removal lets the controller choose again.",
        table(
            "Training|Main seven|Same call counts, flag off|Unrestricted removal|Extra bodies|Same call counts, flag off|Unrestricted removal",
            (
                (
                    names[k],
                    *(
                        number(study[k][schedule][field], 5)
                        for field in ("mean", "transfer")
                        for schedule in ("learned", "matched", "without")
                    ),
                )
                for k in pilots
                if "matched" in study[k]
            ),
        ),
        "## Full results on the seven main and four additional bodies",
        "The call column counts only private updates per 40 ms packet. All real packet updates are compulsory. Zero and several give the fractions of packets with zero or at least two private updates. The final four and eight opportunities exceed the range used for teaching. Costs influence the training objective only. The table shows actual reward before any charge.",
        table(
            "Training|Schedule|Main|Additional|0 ms|40 ms|Late|Failures|Calls|Zero|Several",
            (
                (
                    names[k],
                    rate_labels[name],
                    *(number(x, 5) for x in (r["mean"], r["transfer"], *r["delays"], r["late"])),
                    r["failures"],
                    *(number(r[z], 4) for z in ("extra", "none", "several")),
                )
                for k, rates in study.items()
                for name, r in rates.items()
            ),
        ),
        "## Per body",
        table(
            "Training|Schedule|" + "|".join(label(b) for b in archive.BODIES),
            (
                (names[k], rate_labels[name], *(number(r["bodies"][b], 4) for b in archive.BODIES))
                for k, rates in study.items()
                for name, r in rates.items()
                if name in ("learned", "age", "none", "one", "two")
            ),
        ),
        "Training with spare opportunities can change the quality of the weights even when no extra calls are taken. Compare each zero-call row with Return only. A win over denying spare time alone cannot establish that the schedule uses it well.",
    ]
    return "\n\n".join(parts) + "\n"


def message_results(study, units, unseen):
    rows = study["records"]
    tests = study["tests"]

    def mean(v):
        return number(sum(v) / len(v), 6)

    parts = [
        "# Learning from unfamiliar reward messages",
        "[Design and limits](feedback-design.md) · [Larger bodies](unseen.md) · [Intervention scores](external.md)",
        "We changed the training message without changing the optimization score. All four treatments used the same twelve starting networks as the [hidden goal study](utility-design.md). Mixed is the original baseline. The other three change only the range or availability of reward feedback. None changes the controller at evaluation.",
        "## Transfer to the six held-out tasks",
        "The following means average the four larger-body domains equally. The comparisons use identical starts, native rewards, motor lags and treatment seeds. Intervals describe paired differences over training blocks. Earlier scores had already informed the design of the interventions. We reserved these larger tasks until the design was fixed.",
        table(
            "Training|Score|Over Mixed [95% interval]|Improved blocks|Over idle|Over random",
            (
                (
                    label(k),
                    number(a["mean"], 6),
                    estimate(t, 6) if t else "—",
                    f"{t['positive']} / 12" if t else "—",
                    number(a["mean"] - unseen["records"]["idle"]["mean"], 6),
                    number(a["mean"] - unseen["records"]["random"]["mean"], 6),
                )
                for k in rows
                for a in [unseen["records"][k]]
                for t in [unseen["tests"].get(k + "-mixed")]
            ),
        ),
        "## Retaining project skills",
        table(
            "Training|Main seven|Other four|0 ms|40 ms|Failures on main seven|Before reversal|First two seconds|After reversal|Stale feedback|Feedback benefit",
            (
                (
                    label(k),
                    mean(r["main"]),
                    mean(r["transfer"]),
                    *(number(a, 6) for a in r["delays"]),
                    r["failures"],
                    *(mean(r[t]) for t in ("prior", "early", "after", "stale", "use")),
                )
                for k, r in rows.items()
            ),
        ),
        table(
            "Training minus Mixed|Main seven|Other four|After reversal|Feedback benefit",
            ((label(k), *(estimate(v[f], 6) for f in ("main", "transfer", "after", "use"))) for k, v in tests.items()),
        ),
        table(
            "Training|" + "|".join(label(b) for b in archive.BODIES),
            ((label(k), *(number(v["bodies"][b], 6) for b in archive.BODIES)) for k, v in rows.items()),
        ),
        "## Four reward messages on the original external suite",
        "These diagnostic draws differ from the original transfer comparison. We keep the original score and change only what reaches the actor. Positive and muted feedback have identical histories up to the first positive reward. A first hit is any positive reward, including very small ones. The hit fraction gives each task equal weight here. The other columns give each domain equal weight.",
        table(
            "Training|Any reward|Positive|Centered|Signed|Muted|Positive minus muted",
            (
                (
                    label(k),
                    f"{sum(t['count'] for t in v) / sum(t['total'] for t in v):.2%}",
                    *(number(x["means"][code], 6) for code in ("positive", "centered", "signed", "muted")),
                    estimate(x["signal"], 6),
                )
                for k in rows
                for v in [units["contact"][k]]
                for x in [units["external"]["methods"][k]]
            ),
        ),
        "The training objective still provided a dense gradient. This measures deployment under different feedback conditions. Learning when there is no dense objective even during training remains open.",
    ]
    return "\n\n".join(parts) + "\n"
