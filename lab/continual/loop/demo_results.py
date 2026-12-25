"""Audit the fixed-file rehearsal, independently of other Round 12 qualification tests."""

import json

import numpy as np

from .. import ring
from ..adaptation import results as tests
from . import archive, cohort, demo_blind, flight, preference
from . import demo_selection as choice
from . import demo_training as study
from . import demo_trials as trials
from .tables import label, number, table

N = len(trials.REHEARSAL)
PAIR_SEED = 1510096
REQUIRED = 72
BODIES = ("rover", "polar")


def name(k):
    if k == study.PARENT:
        return "Long Changing 1240"
    if k in study.FINAL:
        return f"65,536 updates · {study.FITS[study.FINAL.index(k)]}"
    return {"original": "Original order", "reordered": "Grouped layouts", "persistent": "Continuous lives"}[k]


def rehearsal(rows, baseline):
    """Apply the registered product thresholds to one and only one fixed endpoint."""
    if N != 96 or rows["event_ms"].shape != (N, len(trials.TIMES)):
        raise ValueError("Expected 96 complete feedback audits")
    reference = choice.metrics(baseline)
    admission = choice.assess(choice.metrics(rows), reference)
    native = rows["native"]
    health = {}
    for j, key in enumerate(archive.BODIES):
        body = native[j]
        if body.shape != (2, N, 6):
            raise ValueError("Expected both delays and all visits for each body")
        health[key] = {
            "mean": body[..., 0].mean(axis=-1).tolist(),
            "positive": (body[..., 0] > 0).sum(axis=-1).tolist(),
            "events": body[..., 3].sum(axis=-1).astype(int).tolist(),
            "without_events": (body[..., 3] == 0).sum(axis=-1).tolist(),
        }
    current = preference.FEEDBACK.index("true")
    stale = preference.FEEDBACK.index("previous")
    late = rows["goals"][..., preference.WINDOWS.index("last_ten")]
    advantage = late[..., current] - late[..., stale]
    gains = advantage[:, ring.FAMILIES.index("slide")]
    draws = tests.resample(trials.REHEARSAL, PAIR_SEED)
    lo, hi = np.quantile(gains[draws].mean(axis=1), [0.025, 0.975])
    goals = {
        family: {
            "true": float(late[:, j, current].mean()),
            "stale": float(late[:, j, stale].mean()),
            "delta": float(advantage[:, j].mean()),
            "wins": int((advantage[:, j] > 0).sum()),
            "ties": int((advantage[:, j] == 0).sum()),
        }
        for j, family in enumerate(ring.FAMILIES)
    }
    events = {}
    for j, k in enumerate(trials.TIMES):
        observed = rows["event_ms"][:, j]
        values = observed[observed != -1] - 10000
        events[k] = {
            "count": len(values),
            "first": int(values.min()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "last": int(values.max()) if len(values) else None,
        }
    checks = {
        "Bodies and individual motors": admission["margins"]["bodies"] >= 0,
        "Changed goals and slider": admission["margins"]["feedback"] >= 0,
        "Positive lower bound on slider benefit": bool(lo > 0),
        "At least 72 slider wins": goals["slide"]["wins"] >= REQUIRED,
        **{
            f"{label(b)} at {delay} ms": health[b]["positive"][j] >= REQUIRED
            for b in BODIES
            for j, delay in enumerate(archive.DELAYS)
        },
    }
    return {
        "ready": all(checks.values()),
        "checks": checks,
        "admission": admission,
        "baseline": reference,
        "flight_pass": admission["margins"]["flight"] >= 0,
        "tracker_pass": admission["margins"]["tracker"] >= 0,
        "native": health,
        "hidden": goals,
        "interval": [float(lo), float(hi)],
        "events": events,
        "n": N,
    }


def validate():
    key = choice.selected_file(verify=True)
    sources = {choice.RECIPE, choice.LOCK}
    sources.update(study.path(k) for k in (*study.PILOTS[1:], *study.FINAL))
    for fresh, cases in ((False, study.CASES), (True, dict.fromkeys((study.PARENT, key)))):
        for k in cases:
            trials.rows(k, fresh)
            sources.update(trials.path(k, fresh, j) for j in range(len(trials.blocks(fresh))))
    protected = demo_blind.validate()
    files = {p for p in study.ROOT.rglob("*") if p.is_file()}
    if files != sources | {cohort.FOLDER / k for k in protected}:
        raise ValueError("Demonstration inventory changed")
    return protected | {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(sources)}


def summary():
    key = choice.selected_file(verify=True)
    recipe, mixed = choice.selected_recipe()
    receipt = json.loads(choice.LOCK.read_text())
    return {
        "chosen": key,
        "training_recipe": recipe,
        "mixed_reversals": mixed,
        "selection_sha256": archive.digest(choice.LOCK),
        "model_sha256": receipt["sha256"],
        "revision": receipt["revision"],
        "file": receipt["path"],
        "development": receipt["results"],
        "fresh": rehearsal(trials.rows(key, True), trials.rows(study.PARENT, True)),
        "unseen": demo_blind.summary(),
    }


def results(record):
    r = record["fresh"]
    choice_row = r["admission"]
    metrics = choice_row["metrics"]
    baseline = r["baseline"]
    controller = name(record["chosen"])
    slide = r["hidden"]["slide"]
    failed = [k for k, v in r["checks"].items() if not v]
    status = "Passed the demonstration checks" if r["ready"] else "Research preview"
    recovery = metrics["tracker"]
    brief = "Every core check passed." if not failed else "Missed " + ", ".join(failed) + "."
    mixed = (
        "Training included both single and full motor reversals because each pilot missed a single-wire floor."
        if record["mixed_reversals"]
        else "At least one pilot met the single-wire floors. Longer training kept the same full reversals."
    )
    if record["chosen"] == study.PARENT:
        reason = "None of the physical continuations retained all the required skills on the development starts. The original controller remained selected."
    else:
        reason = "This file passed the eligibility checks and had the best worst margin among eligible files on the development starts."
    rows = record["development"]
    chosen_missed = min(rows[record["training_recipe"]]["one_wire"].values()) < 0
    if chosen_missed and not record["mixed_reversals"]:
        mixed += " A different pilot cleared the floors. The chosen recipe itself missed at least one."
    one_wire = table(
        "Single-motor margin|Polar|Tanks|Rover",
        [(name(k), *(number(rows[k]["one_wire"][b]) for b in trials.WIRES)) for k in (*study.PILOTS, *study.FINAL)],
    )
    margin_table = table(
        "Development file|Other bodies|Feedback|Tracker|Flight|Worst|Eligible",
        [
            (
                name(k),
                *(number(rows[k]["margins"][field]) for field in ("bodies", "feedback", "tracker", "flight")),
                number(rows[k]["worst"]),
                "reference" if k == study.PARENT else "yes" if rows[k]["eligible"] else "no",
            )
            for k in study.CASES
        ],
    )
    sensor_table = table(
        "First difference after change|Observed|Min ms|Median ms|Max ms",
        [
            (key.capitalize(), f"{row['count']}/{N}", *(number(row[k], 0) for k in ("first", "median", "last")))
            for key, row in r["events"].items()
        ],
    )
    hidden_table = table(
        "Hidden goal|Current feedback|Stale feedback|Gain|Wins|Ties",
        [
            (k.title(), number(v["true"]), number(v["stale"]), number(v["delta"]), v["wins"], v["ties"])
            for k, v in r["hidden"].items()
        ],
    )
    native = table(
        "Body|0 ms|40 ms|Positive visits 0 / 40 ms|Failures 0 / 40 ms|Mean vs reference",
        [
            (
                label(b),
                *(number(x) for x in v["mean"]),
                " / ".join(map(str, v["positive"])),
                " / ".join(map(str, v["events"])) if b in ("raw_drone", "cartpole", "quad") else "—",
                number(metrics["native"][b] - baseline["native"][b]),
            )
            for b, v in r["native"].items()
        ],
    )
    wires = table(
        "Body|First motor|Second motor|Reference average|Change|Margin",
        [
            (
                label(k),
                *(number(x) for x in metrics["single"][k]),
                number(np.mean(baseline["single"][k])),
                number(np.mean(metrics["single"][k]) - np.mean(baseline["single"][k])),
                number(choice_row["one_wire"][k]),
            )
            for k in trials.WIRES
        ],
    )
    other = table(
        "Mechanism|Delay|Reward|Last ten seconds|Events|Active reward",
        [
            (b, d, number(x["reward"]), number(x["late"]), x["events"], number(x["active_reward"]))
            for b, row in enumerate(record["unseen"])
            for d, x in zip(archive.DELAYS, row["delay"], strict=True)
        ],
    )
    air = r["native"][flight.BODY]
    return f"""# One network on different bodies

[Selection rules](demo-design.md) · [Independent training runs](frequency.md) · [Two hidden mechanisms](blind.md) · [Reproduction](reproduce.md)

**{status} · {controller}.** {brief} {reason} One file supplied all commands in the tests below. The simulation includes failures. This decision leaves the live default and the research qualification tests unchanged.

On the slider, the correct feedback helped on {slide["wins"]} of {N} fresh starts. Mean reward improved by {number(slide["delta"])} over stale feedback. The paired 95% interval was [{number(r["interval"][0])}, {number(r["interval"][1])}]. We resampled starts 20,000 times. This uncertainty applies to the selected file. Repeated training can produce different weights.

## Did the new information affect what the controller did?

Each goal moved after ten seconds. Both copies experienced the same history until then and earned reward against the same new goal afterward. We changed which reward one copy received. No goal coordinates, task label or switch signal entered the controller. The table covers the final ten seconds, with zero motor delay.

{hidden_table}

Here is when the two slider runs first differed after the goal moved. The times follow the simulation clock. Each visit included an independent restart with truthful feedback for both copies. Only observations after a different motor command could differ. A fast change in a command need not be a good correction.

{sensor_table}

## Which bodies could it control?

The same 96 new starts per body were used at both motor delays. Each visit ran for 20 seconds. A positive visit has a mean reward above zero. The last column compares the two-delay average to Long Changing 1240. A dash indicates a body without a failure count in this test.

{native}

The separate planar flight check **{"passed" if r["flight_pass"] else "failed"}**. Of 96 visits per delay, {air["without_events"][0]} at 0 ms and {air["without_events"][1]} at 40 ms had no crash. Reward includes recovery. This is a planar simulation.

## Could it still respond to a changed motor?

We reversed each wire separately after ten seconds at zero added delay and averaged the remaining ten seconds. Positive margins mean that the loss relative to the reference was less than 0.10.

{wires}

On the tracker we reversed both motors. During the first two seconds after the switch the score was {number(recovery["early"])}, compared with {number(recovery["steady_early"])} without the switch. The early recovery check **{"passed" if r["tracker_pass"] else "failed"}**. This test does not measure the exact time to recovery.

## How did the locked file handle mechanisms the training team had never seen?

The independent author kept these mechanisms hidden until the original panel and this exact controller were committed. Each row covers 96 visits. The main panel contains the paired controls. These extra measurements could not affect model selection. Real-world transfer remains unknown.

{other}

## How the training decision was made

Only the 24 familiar development starts appear below. Higher margins are better. Eligibility requires both the other-body and feedback margins to reach zero. The separate flight and tracker floors can distinguish eligible controllers.

{margin_table}

The next table isolates the individual motor checks. A value below zero means losing more than 0.10 relative to the reference when one wire reverses.

{one_wire}

The chosen recipe was **{name(record["training_recipe"])}**. {mixed} All four 65,536-update runs started from their own independently trained Long Changing parent. We recorded the recipe first, then locked the file before the fresh rehearsal. The lock includes all inputs to the thresholds and hashes of the development blocks.

## Model card

- File relative to this report is `{record["file"]}`. It has 101,640 parameters.
- SHA-256 of the checkpoint is `{record["model_sha256"]}`.
- SHA-256 of the selection receipt is `{record["selection_sha256"]}`.
- Commit recorded at selection is `{record["revision"]}`.
- The network has fixed weights and fresh recurrent state in each visit. It uses signed scalar observations, the previous command, scalar feedback, elapsed time, motor noise and the fixed reading price. The evaluator requests both readings every 80 ms. The model issues a command every 40 ms.
- The intended use is a simulated demonstration of feedback-driven behavior. These trials cannot establish autonomous choice of computation, long-term weight adaptation, general planning or control of a real machine.
"""
