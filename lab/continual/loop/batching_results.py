"""Paired effects of regrouping the same examples during shared control training."""

from itertools import product

from . import archive, coverage_results, flight, refinement_results, statistics
from .coverage_eval import BATCHING as PLAN

CONTRASTS = (
    ("reversed", "lag"),
    ("alternating", "lag"),
    ("blended", "alternating"),
    ("blended", "lag"),
)
ENDPOINTS = {"old": "Ten previous bodies", "reversal": "After reversal"}
RESTART_ENDPOINTS = {**ENDPOINTS, "rover": "Rover"}
RESTARTS = (("ramped", "lag"), ("ramped", "matched_sum"))
SENSITIVITY = (("split", "alternating"), ("blended", "split"))
MARGIN = -0.05


def comparisons(scores, pairs, endpoints):
    return {
        f"{a}-{b}": {m: statistics.effect(scores[a][m], scores[b][m]) for m in (*endpoints, "now", "late")}
        for a, b in pairs
    }


def primary(changes, endpoints):
    tests = statistics.family({f"{k}-{m}": v[m] for k, v in changes.items() for m in endpoints})
    for k, v in changes.items():
        seen = all(v[m]["low"] > MARGIN for m in ("now", "late"))
        for m in endpoints:
            result = tests[f"{k}-{m}"]
            result["kept_flight"] = seen
            result["joint"] = seen and result["passed"]
    return tests


def summarize(data, airborne):
    rows, signals, goals = coverage_results.matched_rows(data, PLAN)
    scores = coverage_results.endpoints(rows, goals)
    for k in PLAN.cases:
        scores[k]["old"] = refinement_results.per_body(rows[k], refinement_results.OLD)
        scores[k]["rover"] = refinement_results.per_body(rows[k], ("rover",))
    changes = comparisons(scores, CONTRASTS, ENDPOINTS)
    restart = comparisons(scores, RESTARTS, RESTART_ENDPOINTS)
    restart_tests = primary(restart, RESTART_ENDPOINTS)
    names = {"hover": "Hover at launch", "matched_sum": "Matched sum"}

    guards = refinement_results.protections(rows, data["zero"], plan=PLAN)
    return {
        "labels": {k: names.get(k, coverage_results.names(k)) for k in (*PLAN.cases, *PLAN.anchors, "hover")},
        "means": {k: {m: float(v.mean()) for m, v in metrics.items()} for k, metrics in scores.items()},
        "tests": primary(changes, ENDPOINTS),
        "changes": changes,
        "sensitivity": comparisons(scores, SENSITIVITY, ENDPOINTS),
        "restart": restart,
        "restart_tests": restart_tests,
        "restart_passed": {
            m: {field: all(restart_tests[f"{k}-{m}"][field] for k in restart) for field in ("passed", "joint")}
            for m in RESTART_ENDPOINTS
        },
        "below": {k: [b for b, v in g["old"].items() if v["low"] <= MARGIN] for k, g in guards.items()},
        "protections": guards,
        "guards": statistics.safety(rows, signals, PLAN.learned),
        "flight": refinement_results.flight_table(airborne, PLAN),
    }


def summary():
    return summarize(*refinement_results.paired_visits(PLAN))


def results(s):
    from .tables import estimate, guard_checks, label, number, table

    labels = s["labels"]
    mark = lambda b: "Yes" if b else "No"

    def comparison(k):
        a, b = k.split("-")
        return labels[a] + " − " + labels[b]

    def contrast(key, t):
        pair, m = key.rsplit("-", 1)
        return (
            comparison(pair),
            RESTART_ENDPOINTS[m],
            estimate(t),
            f"{t['positive']}/12",
            number(t["adjusted"], 6),
            mark(t["passed"]),
            mark(t["joint"]),
        )

    def air(k, delay, duration):
        v = s["flight"][k][f"{delay}_{duration}"]
        return (
            labels[k],
            delay,
            duration,
            number(v["reward"]),
            f"{v['free']}/{v['visits']}",
            v["events"],
            number(v["first"], 2),
            number(v["rate"], 2),
            number(v["distance"], 3),
        )

    def air_change(a, b, d, w):
        v, m = (s["flight"][k][f"{d}_{w}"] for k in (a, b))
        return comparison(a + "-" + b), d, w, v["free"] - m["free"], number(v["rate"] - m["rate"], 2)

    return (
        "\n\n".join(
            [
                "# How should the network mix its practice?",
                "[Registered comparisons](batching-design.md) · [Short branch test](practice-order.md) · [Practice design](coverage-design.md)",
                "The Lag control here is a [fresh GPU continuation](device-design.md) with the same execution settings as the six alternatives.",
                f"**{sum(v['passed'] for v in s['tests'].values())} of eight order tests passed. {sum(v['joint'] for v in s['tests'].values())} also met the flight margins.** Every continuation used the same starting weights within each block, initial worlds, external random draws, total optimizer steps and loss. The resulting commands, feedback, labels and trajectories can change.",
                "Lag uses four flight updates followed by four ordinary ones. Reversed ends with flight. Both have one optimizer step between consecutive segments of a continuing flight. Alternating switches after every update. Blended combines half the rows of both types in each update. The two interleaved schedules take two optimizer steps between segments. Rates decay with optimizer position. Meeting a flight margin can still involve frequent crashes.",
                table(
                    "Method|Ten previous bodies|Rover|After reversal|Planar 0 ms|Planar 40 ms|Main seven",
                    [
                        (
                            labels[k],
                            *(number(s["means"][k][m]) for m in ("old", "rover", "reversal", "now", "late", "main")),
                        )
                        for k in PLAN.cases
                    ],
                ),
                "## Did the order matter?",
                "The first endpoint averages both delays across the ten bodies other than planar flight. The second covers the ten seconds following a hidden goal change. Each comparison pairs twelve training runs. P values adjust across all eight tests. The last column also requires the lower limits for both planar flight differences to exceed −0.05.",
                table(
                    "Contrast|Outcome|Change [95% interval]|Improved runs|Adjusted p|Passed|Passed with flight",
                    [contrast(k, t) for k, t in s["tests"].items()],
                ),
                table(
                    "Contrast|Planar 0 ms [95% interval]|Planar 40 ms [95% interval]",
                    [
                        (comparison(k), estimate(v["now"]), estimate(v["late"]))
                        for k, v in (s["changes"] | s["restart"]).items()
                    ],
                ),
                "## Can floating-point differences affect the answer?",
                "Split uses the same schedule as Alternating, operating on two halves of 40 rows each. The second contrast keeps these shapes fixed and changes how we combine the rows. Both comparisons are descriptive.",
                table(
                    "Comparison|Ten previous bodies|After reversal|Planar 0 ms|Planar 40 ms",
                    [
                        (comparison(k), *(estimate(v[m]) for m in ("old", "reversal", "now", "late")))
                        for k, v in s["sensitivity"].items()
                    ],
                ),
                "## Does the learning rate at restart matter?",
                "The [separate restart test](restart-design.md) leaves Lag’s order unchanged. Ramped starts at one 128th of the original rate and catches up by update 128. Matched sum uses a constant multiplier chosen to give the same total nominal rate as Ramped. We adjusted across these six tests together. We require both comparisons on a skill before attributing an improvement to timing beyond a smaller total rate.",
                table(
                    "Contrast|Outcome|Change [95% interval]|Improved runs|Adjusted p|Passed|Passed with flight",
                    [contrast(k, t) for k, t in s["restart_tests"].items()],
                ),
                table(
                    "Outcome|Both comparisons passed|Both also met flight margins",
                    [
                        (RESTART_ENDPOINTS[m], mark(v["passed"]), mark(v["joint"]))
                        for m, v in s["restart_passed"].items()
                    ],
                ),
                "## Which older skills are still at risk?",
                "A lower limit of −0.05 or less on even one body misses the retention condition against Long Changing. These intervals are descriptive. The historical checks use Rank as their reference.",
                table(
                    "Controller|Below the retention margin relative to Long Changing",
                    [(labels[k], ", ".join(map(label, v)) or "None") for k, v in s["below"].items()],
                ),
                table(
                    "Body|" + "|".join(labels[k] for k in s["protections"]),
                    [
                        (label(b), *(estimate(v["old"][b]) for v in s["protections"].values()))
                        for b in refinement_results.OLD
                    ],
                ),
                guard_checks(s, PLAN.learned),
                "## Flight across all starts",
                "First crash time includes the full duration for clear visits. The rate uses total crashes divided by total active minutes. Target distance uses the time successfully airborne. The same 20 seconds begin the longer visit. The comparison rows subtract the second file's clear count and pooled crash rate from the first file's.",
                table(
                    "Method|Delay, ms|Length, s|Reward|Clear|Crashes|First crash, s|Crashes/min|Target miss, m",
                    [air(k, d, w) for w, d, k in product(flight.WINDOWS, archive.DELAYS, s["flight"])],
                ),
                table(
                    "Contrast|Delay, ms|Length, s|Change in clear visits|Change in crashes/min",
                    [
                        air_change(a, b, d, w)
                        for (a, b), d, w in product(CONTRASTS + SENSITIVITY + RESTARTS, archive.DELAYS, flight.WINDOWS)
                    ],
                ),
                "These schedules were tested on new starts in familiar bodies. They never entered the sealed comparison and cannot establish generalization to an unseen mechanism.",
            ]
        )
        + "\n"
    )
