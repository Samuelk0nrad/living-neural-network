"""Paired adaptation tests and skill retention after changing synthetic practice."""

from itertools import product

import numpy as np

from .. import practice_results
from ..adaptation import results as adaptation
from . import (
    archive,
    cohort,
    coverage_results,
    flight,
    motor_memory,
    refinement_results,
    statistics,
)
from .coverage_eval import CHANGING as PLAN

HYPOTHESES = (
    ("rewire", "lag", "switched"),
    ("flips", "lag", "switched"),
    ("both_changes", "lag", "switched"),
    ("both_changes", "lag", "reversal"),
    ("new_offset", "fixed_offset", "reversal"),
    ("new_offset", "fixed_offset", "switched"),
    ("quiet", "lag", "old"),
    ("quiet", "lag", "reversal"),
)
ENDPOINTS = {"switched": "Tracker after reversal", "reversal": "After hidden goal change", "old": "Ten previous bodies"}
CONTINUATIONS = tuple(k for k in PLAN.learned if k != "parent")
PAIRS = tuple((k, "lag") for k in CONTINUATIONS if k != "lag") + (("new_offset", "fixed_offset"),)
GUARDS = (*practice_results.GUARDS, "long", "change", *adaptation.PROTECTED)
GUARD_LABELS = {
    "feedback": "Ring feedback benefit",
    "reversal": "Hidden goal reversal",
    "moving_benefit": "Moving goal feedback benefit",
    "early": "Reversed motors, first 2 s",
    "late": "Reversed motors, full 10 s",
    "long": "60 ms delay throughout",
    "change": "New 60 ms delay, second half",
    "tanks_after": "Tanks, second half",
}
MARGIN = -0.05
NATIVE = 8
EXPANDED = 32
SINGLES = ("motor_0", "motor_1", "average")


def primary(changes):
    """Only the eight registered endpoints enter the multiplicity correction."""
    tests = statistics.family({f"{a}-{b}-{m}": changes[f"{a}-{b}"][m] for a, b, m in HYPOTHESES})

    def flight_margin(pair):
        return all(pair[k]["low"] > MARGIN for k in ("now", "late"))

    for a, b, m in HYPOTHESES:
        test = tests[f"{a}-{b}-{m}"]
        lag = changes[f"{a}-lag"]
        test["starts"] = NATIVE if m == "old" else EXPANDED
        test["kept_flight"] = flight_margin(changes[f"{a}-{b}"])
        test["joint"] = test["passed"] and test["kept_flight"]
        test["lag_flight"] = flight_margin(lag)
        test["lag_steady"] = lag["steady"]["low"] > MARGIN
        test["lag_old"] = lag["old"]["low"] > MARGIN
        test["useful"] = test["joint"] and test["lag_flight"] and test["lag_steady"] and test["lag_old"]
    return tests


def _expanded(data, extra):
    """Verify every overlapping visit before reducing to one value per fit."""
    shape = (len(cohort.FITS), len(PLAN.learned), EXPANDED, 4)
    if (
        not isinstance(extra, dict)
        or set(extra) != {"tracker", "goals"}
        or any(
            not isinstance(extra[k], np.ndarray)
            or extra[k].shape != (*shape, width)
            or extra[k].dtype != np.float64
            or not np.isfinite(extra[k]).all()
            or (abs(extra[k]) > 1.0).any()
            for k, width in (("tracker", 2), ("goals", 3))
        )
    ):
        raise ValueError("Expected complete expanded tracker and goal rewards")
    # Rank is the sole native case without extra starts. The original columns
    # alternate early and full windows for switched, then steady, motors.
    tracker = data["switch"][:, 1:, :, motor_memory.BODIES.index("tracker")]
    goals = data["reversal"][:, 1:, :, :, 0]
    if (
        PLAN.cases != ("rank", *PLAN.learned)
        or not np.array_equal(extra["tracker"][:, :, :NATIVE, :2], tracker.reshape(*tracker.shape[:-1], 2, 2))
        or not np.array_equal(extra["goals"][:, :, :NATIVE], goals)
    ):
        raise ValueError("Expanded visits disagree with the original eight starts")
    return extra["tracker"].mean(2), extra["goals"].mean((2, 3))


def _nested(scores, a, b, m):
    """Report counts and means only. The first eight starts are a subset."""
    x, y = scores[a][m], scores[b][m]
    return {
        "candidate": float(x.mean()),
        "reference": float(y.mean()),
        "gain": float((x - y).mean()),
        "positive": int((x > y).sum()),
    }


def _isolated(tracker):
    """Compare single-motor reversals with Lag for each window, without a test."""
    lag = PLAN.learned.index("lag")
    result = {k: {} for k in PLAN.learned}
    for w, window in enumerate(motor_memory.WINDOWS):
        individual = tracker[:, :, 2:, w]
        fields = (individual[:, :, 0], individual[:, :, 1], individual.mean(2))
        for j, k in enumerate(PLAN.learned):
            report = result[k][window] = {}
            for name, values in zip(SINGLES, fields, strict=True):
                row = statistics.effect(values[:, j], values[:, lag])
                row.pop("p")
                report[name] = {"mean": float(values[:, j].mean()), **row}
    return result


def summarize(data, airborne, extra):
    rows, signals, goals = coverage_results.matched_rows(data, PLAN)
    tracker, expanded_goals = _expanded(data, extra)
    flights = refinement_results.flight_table(airborne, PLAN)
    scores = coverage_results.endpoints(rows, goals)
    memory = motor_memory.signals(data, PLAN)
    for k, metrics in scores.items():
        metrics.update(memory[k]["tracker_10-12"])
        # The ten-second goal reward is already the native reversal endpoint.
        metrics.update({m: v for m, v in memory[k]["boundaries"].items() if m != "goal_ten"})
        metrics["old"] = refinement_results.per_body(rows[k], refinement_results.OLD)
        metrics["rover"] = refinement_results.per_body(rows[k], ("rover",))
    sensitivity = {f"{a}-{b}-{m}": {"8": _nested(scores, a, b, m)} for a, b, m in HYPOTHESES}
    for j, k in enumerate(PLAN.learned):
        switched, steady = tracker[:, j, :2, 0].T
        before, first, after = expanded_goals[:, j].T
        scores[k].update(
            switched=switched,
            steady=steady,
            cost=steady - switched,
            goal_before=before,
            goal_two=first,
            reversal=after,
            goal_drop=before - after,
        )
    for a, b, m in HYPOTHESES:
        sensitivity[f"{a}-{b}-{m}"]["32"] = None if m == "old" else _nested(scores, a, b, m)
    changes = {f"{a}-{b}": {m: statistics.effect(v, scores[b][m]) for m, v in scores[a].items()} for a, b in PAIRS}
    # Subtract within a training block before resampling. All arms share a parent.
    interaction = {
        m: statistics.effect(scores["both_changes"][m] - scores["rewire"][m], scores["flips"][m] - scores["lag"][m])
        for m in scores["lag"]
    }
    protections = refinement_results.protections(rows, data["zero"], plan=PLAN)
    names = {
        "both_changes": "Both changes",
        "fixed_offset": "Fixed offset",
        "new_offset": "New offset",
        "hover": "Hover at launch",
    }
    return {
        "labels": {k: names.get(k, coverage_results.names(k)) for k in (*PLAN.cases, *PLAN.anchors, "hover")},
        "starts": {"fits": len(cohort.FITS), "native": NATIVE, "expanded": EXPANDED, "rank": NATIVE},
        "means": {k: {m: float(v.mean()) for m, v in metrics.items()} for k, metrics in scores.items()},
        "changes": changes,
        "tests": primary(changes),
        "sensitivity": sensitivity,
        "isolated": _isolated(tracker),
        "interaction": interaction,
        "below": {k: [b for b, v in g["old"].items() if v["low"] <= MARGIN] for k, g in protections.items()},
        "protections": protections,
        "guards": statistics.safety(rows, signals, PLAN.learned),
        "flight": flights,
    }


def summary():
    from . import change_starts

    if (
        change_starts.CASES != PLAN.learned
        or change_starts.MODES != ("switched", "steady", "motor_0", "motor_1")
        or change_starts.TRACKER_WINDOWS != ("first_two", "last_ten")
        or change_starts.WINDOWS != ("before", "first_two", "last_ten")
        or change_starts.N_STARTS != EXPANDED
    ):
        raise ValueError("Unexpected expanded measurement order")
    data, airborne = refinement_results.paired_visits(PLAN)
    blocks = [change_starts.read(i) for i in cohort.FITS]
    extra = {k: np.stack([block[k] for block in blocks]) for k in ("tracker", "goals")}
    return summarize(data, airborne, extra)


def results(study):
    from .tables import estimate, guard_checks, label, number, table

    names = study["labels"]
    trials = study["tests"]

    def mark(flag):
        return "Yes" if flag else "No"

    def comparison(a, b):
        return f"{names[a]} − {names[b]}"

    def test(a, b, m):
        r = trials[f"{a}-{b}-{m}"]
        signs = "".join("+" if v > 0 else "−" if v < 0 else "=" for v in r["blocks"])
        return (
            comparison(a, b),
            ENDPOINTS[m],
            r["starts"],
            estimate(r),
            f"{r['positive']}/12",
            signs,
            number(r["adjusted"], 6),
            *(mark(r[k]) for k in ("passed", "joint", "useful")),
        )

    def sensitivity(a, b, m):
        def display(row):
            if row is None:
                return "—", "—", "—"
            return (
                number(row["candidate"]) + " / " + number(row["reference"]),
                number(row["gain"]),
                f"{row['positive']}/12",
            )

        data = study["sensitivity"][f"{a}-{b}-{m}"]
        return (comparison(a, b), ENDPOINTS[m], *display(data["8"]), *display(data["32"]))

    def means(*fields, expanded=False):
        for k in PLAN.cases:
            title = names[k]
            if expanded:
                title += " (8 starts)" if k == "rank" else " (32 starts)"
            yield (title, *(number(study["means"][k][m]) for m in fields))

    def isolated(k, window):
        values = study["isolated"][k][window]
        return (
            names[k],
            window.replace("-", "–"),
            *(number(values[m]["mean"]) for m in SINGLES),
            *("—" if k == "lag" else estimate(values[m]) for m in SINGLES),
        )

    def paired(*fields):
        rows = [(comparison(a, b), *(estimate(study["changes"][f"{a}-{b}"][m]) for m in fields)) for a, b in PAIRS]
        return [*rows, ("Motor interaction", *(estimate(study["interaction"][m]) for m in fields))]

    def guard(k, field):
        v = study["guards"][k]["changes"][field]
        return f"{number(v['gain'])} ({v['positive']}/{v['negative']})"

    def air(k, d, w):
        v = study["flight"][k][f"{d}_{w}"]
        return (
            names[k],
            d,
            w,
            number(v["reward"]),
            f"{v['free']}/{v['visits']}",
            v["events"],
            number(v["first"], 2),
            number(v["rate"], 2),
            number(v["distance"], 3),
        )

    passed, joint, useful = (sum(r[key] for r in trials.values()) for key in ("passed", "joint", "useful"))
    rover = study["changes"]["rewire-lag"]["rover"]
    parts = [
        "# Can different practice teach the same controller to adapt?",
        "[Registered design](changing-design.md) · [Earlier motor reversals](motor-memory.md) · [Physical practice](coverage.md)",
        "The Lag reference uses the [same GPU settings](device-design.md) as the six new treatments.",
        (
            f"**{passed} of eight comparisons passed. {joint} also kept flight against the named comparison. "
            f"{useful} met all the criteria for useful transfer.** All six methods and Lag started from the same twelve Long Changing checkpoints. "
            "These familiar tasks cannot establish performance on unseen mechanisms."
        ),
        (
            "Training adds motor reversals on the flight rigs (Rewire), in ordinary practice (Flips) or in both settings (Both changes). "
            "Quiet turns off the prediction loss during flight practice. Fixed offset shifts the rewarded target privately. "
            "New offset also moves that hidden target once during affected flights."
        ),
        "## Eight registered tests",
        (
            "The amendment before training added 24 starts to the original eight per fit for tracker and hidden-goal comparisons. "
            "These measures use 32 starts per fit (384 total) for all learned controllers. Rank and every other outcome, "
            "including historical checks, use eight per fit (96 total). Twelve training fits remain the independent units."
        ),
        (
            "Tracker reward covers the first two seconds after both motors reverse. A lower steady score cannot by itself improve this endpoint. "
            "Hidden goal reward covers the next ten seconds across four families with truthful feedback. "
            "The ten previous bodies exclude planar flight and include both motor delays."
        ),
        (
            "Each sign represents one fit from 1240 to 1251 in order. Exact ties (=) drop out of the one-sided sign test. "
            "Passing requires a positive mean, at least ten positive fits, a paired 95% resampling interval above zero and a Holm-adjusted p below 0.05 across all eight tests."
        ),
        table(
            "Comparison|Endpoint|Starts per fit|Change [95% interval]|Improved|Fit signs|Adjusted p|Passed|Passed with flight|Useful transfer",
            (test(*h) for h in HYPOTHESES),
        ),
        "### Sensitivity to the number of starts",
        (
            "The first eight starts are included in the 32. Each pair of means follows the order of the comparison. "
            "The ten-body average stayed at eight starts. This table adds no significance tests."
        ),
        table(
            "Comparison|Endpoint|Means at 8|Change at 8|Improved at 8|Means at 32|Change at 32|Improved at 32",
            (sensitivity(*h) for h in HYPOTHESES),
        ),
        "## What did the controllers achieve?",
        (
            "The tracker columns compare identical starts with unchanged and reversed motors. Cost is steady reward minus switched reward. "
            "For hidden goals, drop compares the time before the change with the next ten seconds. These are different periods of the same visit."
        ),
        table(
            "Controller|Tracker steady|Tracker switched|Tracker cost|Goal before|Goal next 2 s|Goal next 10 s|Goal drop",
            means("steady", "switched", "cost", "goal_before", "goal_two", "reversal", "goal_drop", expanded=True),
        ),
        (
            "The delay cost subtracts reward with a new 60 ms delay from undelayed reward over the second ten seconds on the main seven bodies. "
            "Rover and the ten-body average include both original motor delays. Each flight score covers 20 seconds."
        ),
        table(
            "Controller|No delay|New delay|Delay cost|Rover|Ten previous bodies|Flight 0 ms|Flight 40 ms",
            means("ordinary", "delayed", "lag_cost", "rover", "old", "now", "late"),
        ),
        "## Which skills did the gains preserve?",
        (
            "Keeping flight requires both lower limits for 20-second flight reward to exceed −0.05 against the named comparison. "
            "Useful transfer also requires both flight margins, steady tracker reward and the ten-body average to clear that same threshold against Lag. "
            "For New offset the two references differ. Decisions use unrounded limits."
        ),
        table(
            "Comparison|Flight 0 ms|Flight 40 ms|Tracker steady|Ten previous bodies",
            paired("now", "late", "steady", "old"),
        ),
        "## How did the motor changes combine?",
        (
            "The motor interaction in these tables is (Both changes − Rewire) − (Flips − Lag), computed within each fit. "
            "Positive reward interactions mean a larger benefit from Flips when Rewire is present. Positive cost interactions mean a larger penalty. "
            "These differences and paired 95% intervals are descriptive outside the eight registered tests."
        ),
        table(
            "Comparison|Tracker switched|Tracker cost|Rover|Delay cost",
            paired("switched", "cost", "rover", "lag_cost"),
        ),
        table(
            "Comparison|Goal before|Goal next 2 s|Goal next 10 s|Goal drop",
            paired("goal_before", "goal_two", "reversal", "goal_drop"),
        ),
        "## Does the benefit extend to a different wiring change?",
        (
            "Each intervention reverses one external tracker motor while leaving the other unchanged. "
            "The two-second window is part of the ten-second window. Both use the same 32 starts per fit. "
            "The average weights the two interventions equally within fit. Differences from Lag include paired 95% intervals."
        ),
        table(
            "Controller|Seconds|Motor 0|Motor 1|Average|Motor 0 vs Lag|Motor 1 vs Lag|Average vs Lag",
            [isolated(k, w) for w in motor_memory.WINDOWS for k in PLAN.learned],
        ),
        (
            "We also expected Rewire to help on the unchanged rover because its motor effects rotate with its heading. "
            f"Rewire − Lag on rover reward averaged {estimate(rover)} across both delays, with {rover['positive']}/12 fits improving. "
            "The rover comparison and single-motor checks are descriptive and do not enter the pass criteria."
        ),
        "## Retention and historical checks",
        (
            "Retention checks each previous body against Long Changing separately. A lower limit at or below −0.05 misses the margin. "
            "These checks and the comparison with Rank are separate from the transfer criteria above."
        ),
        table(
            "Controller|Missed retention margin against Long Changing",
            [(names[k], ", ".join(map(label, study["below"][k])) or "None") for k in CONTINUATIONS],
        ),
        table(
            "Body|" + "|".join(names[k] for k in CONTINUATIONS),
            [
                (label(b), *(estimate(study["protections"][k]["old"][b]) for k in CONTINUATIONS))
                for b in refinement_results.OLD
            ],
        ),
        (
            "The historical screen requires a positive mean and at least ten improved fits on the main seven bodies at each delay "
            "with no higher failure counts at 0 ms and no consistent losses against Rank."
        ),
        guard_checks(study, PLAN.learned),
        (
            "Each of the 21 protected outcomes shows its mean difference against Rank and counts of positive / negative fits. "
            "A negative mean with at least ten negative fits counts as a consistent loss."
        ),
        table(
            "Outcome|" + "|".join(names[k] for k in PLAN.learned),
            [(GUARD_LABELS.get(m, label(m)), *(guard(k, m) for k in PLAN.learned)) for m in GUARDS],
        ),
        "## Uninterrupted flight and crashes",
        (
            "The first 20 seconds also begin the 60-second visit. Clear flights contribute the whole duration to mean time to first crash. "
            "Crash rates use total time under control and exclude downtime. Distance averages the scored airborne time."
        ),
        table(
            "Controller|Delay, ms|Length, s|Reward|Clear|Crashes|First crash, s|Crashes/min|Target miss, m",
            [air(k, d, w) for w, d, k in product(flight.WINDOWS, archive.DELAYS, flight.cases(PLAN))],
        ),
        "These results leave the viewer default and the sealed comparison unchanged.",
    ]
    return "\n\n".join(parts) + "\n"
