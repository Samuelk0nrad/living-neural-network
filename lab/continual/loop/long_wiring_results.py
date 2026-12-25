"""What changed on the aircraft and what carried to the tracker, for one matched pair."""

import numpy as np

from ..adaptation import results as tests
from . import archive, guards
from . import flight_budget as budget
from . import flight_budget_eval as panel
from . import flight_budget_results as physical
from . import flight_reversal as reversal
from . import long_wiring as study
from .tables import label, number, table

RESAMPLE = 1500065
FLIGHT_MARGIN = -0.10
TRACKER_GAIN = 0.20


def contrast(differences, draws):
    a = np.asarray(differences)
    if a.shape != (64,) or not np.isfinite(a).all():
        raise ValueError("Expected paired differences by start")
    low, high = np.quantile(a[draws].mean(1), [0.025, 0.975])
    return {"gain": float(a.mean()), "low": float(low), "high": float(high), "positive": int((a > 0).sum())}


def _recovery(a):
    # [mode, start, field]
    rows = {}
    for mode, values in zip(reversal.MODES, a, strict=True):
        early, late, crashes, before, after, _ = values.T
        rows[mode] = {
            "early": float(early.mean()),
            "late": float(late.mean()),
            "crashes": int(crashes.sum()),
            "clear10": int(before.sum()),
            "clear20": int(after.sum()),
        }
    return rows


def summary():
    files = [study.read(i, match_controls=True) for i in budget.FITS]
    refs = [panel.read(i) for i in budget.FITS]
    return summarize(files, refs)


def summarize(files, refs):
    if len(files) != 8 or len(refs) != 8:
        raise ValueError("All 64 paired starts are required")
    sign = np.stack([r["same_sign"] for r in refs])
    draws = tests.resample(range(64), RESAMPLE)
    discovery = panel.SOURCES.index("discovery")
    control = budget.CASES.index("long_run")
    rows = {}
    paired = []
    for changed in (False, True):

        def read(k, changed=changed):
            return np.stack([r[k] for r in files]) if changed else np.stack([r[k][discovery, control] for r in refs])

        air, tracker, native, goals = (read(k) for k in ("flight", "tracker", "native", "goals"))
        rows["changed" if changed else "ordinary"] = {
            "flight": physical._flight(air, sign),
            **physical._skills(native, tracker, goals),
        }
        paired.append(
            {
                "flight": air[..., 0, 0].mean(1).ravel(),
                "flight_0": air[:, 0, :, 0, 0].ravel(),
                "flight_40": air[:, 1, :, 0, 0].ravel(),
                **{name: tracker[..., j].ravel() for j, name in enumerate(guards.SWITCH)},
                "goals": goals[:, :, :, 0, -1].mean(2).ravel(),
                "other": native[..., 0][:, [j for j, k in enumerate(archive.BODIES) if k != "raw_drone"]]
                .mean((1, 2))
                .ravel(),
            }
        )
    changes = {k: contrast(paired[1][k] - paired[0][k], draws) for k in paired[0]}
    recovery = {}
    air = {}
    for k in study.CASES:
        # Keep the delay axis separate and preserve the original order of all 64 starts.
        cases = np.stack([np.concatenate([study.scores(r, k, d) for r in files], axis=1) for d in archive.DELAYS])
        recovery[k] = [_recovery(m) for m in cases]
        air[k] = cases.mean(0)
    kernel = {}
    for n in study.STEPS:
        ordinary, changed = air[study.CONTROL[n]], air[study.TREATMENT[n]]
        diff = changed - ordinary
        kernel[str(n)] = {
            "steady": contrast(diff[0, :, 1], draws),
            "early": contrast(diff[1, :, 0], draws),
            "late": contrast(diff[1, :, 1], draws),
            "interaction": contrast(diff[1, :, 1] - diff[0, :, 1], draws),
        }
    return {
        "conditions": rows,
        "changes": changes,
        "recovery": recovery,
        "trajectory": kernel,
        "promising": bool(changes["flight"]["gain"] >= FLIGHT_MARGIN and changes["early"]["gain"] >= TRACKER_GAIN),
    }


def results(data):
    v = data["changes"]
    interesting = "met" if data["promising"] else "did not meet"
    names = {"ordinary": "Ordinary practice", "changed": "Both changes"}
    series = {"parent": "Long Changing", "extended": "Extended"}
    for n in study.STEPS:
        series[study.CONTROL[n]] = f"Ordinary · {n:,}"
        series[study.TREATMENT[n]] = f"Changes · {n:,}"

    def interval(r):
        return f"{number(r['gain'])} [{number(r['low'])}, {number(r['high'])}]"

    lines = [
        "# Can the same controller fly and recover from a reversal?",
        "[Pilot design](long-wiring-design.md) · [Short practice](changing-design.md) · [Duration replication](flight-budget.md) · [Round 12](README.md)",
        f"This one pair **{interesting} both exploratory thresholds**. Adding motor changes during practice changed mean planar reward by {interval(v['flight'])} and the first two seconds of tracking after reversal by {interval(v['early'])}. The thresholds were −0.10 for flight and +0.20 for the tracker. They apply to the point estimates.",
        "Both controllers started from the same Long Changing file and used the same 16,384-update cosine schedule. Both changes altered the motor behavior in two types of practice world. It did not tell the network when a change happened. This comparison cannot separate the effects of those two training changes.",
        "Each interval uses 20,000 paired resamples of the same 64 starts. The two delays were averaged within each start for pooled flight results. These intervals describe variation between starts conditional on fit 1240. They cannot establish how another training run will behave. Neither file becomes a new default.",
        table(
            "Measure|Both changes minus ordinary [95% interval]|Starts up",
            (
                (name, interval(v[key]), v[key]["positive"])
                for key, name in (
                    ("flight", "Planar, both delays"),
                    ("flight_0", "Planar, 0 ms"),
                    ("flight_40", "Planar, 40 ms"),
                    ("early", "Reversed tracker, 10–12 s"),
                    ("late", "Reversed tracker, 10–20 s"),
                    ("steady_early", "Steady tracker, 10–12 s"),
                    ("steady_late", "Steady tracker, 10–20 s"),
                    ("other", "Ten other bodies"),
                    ("goals", "Hidden goal, truthful feedback"),
                )
            ),
        ),
        "## Ordinary flight and retained skills",
        table(
            "Controller|Time|Mean|0 ms|40 ms|Crash-free|Crashes|Per active min",
            (
                (
                    names[k],
                    f"{t} s",
                    number(row["all"]["reward"]),
                    *(number(d["reward"]) for d in row["delays"]),
                    f"{row['all']['clear']}/{row['all']['visits']}",
                    row["all"]["crashes"],
                    number(row["all"]["per_minute"], 2),
                )
                for k, r in data["conditions"].items()
                for t, row in r["flight"].items()
            ),
        ),
        "These flights keep the same wiring for the whole minute. The first 20 seconds use the same trajectories. A crash-free visit cannot have needed a recovery.",
        table(
            "Body|Ordinary practice|Both changes",
            (
                (
                    label(body),
                    *(
                        f"{number(r['bodies'][body]['reward'])} / {r['bodies'][body]['failures']}"
                        for r in data["conditions"].values()
                    ),
                )
                for body in data["conditions"]["ordinary"]["bodies"]
            ),
        ),
        "Entries give 20-second reward and total failure events over 128 visits. Bodies without a failure counter contribute zero events.",
        table(
            "Controller|Reversed 2 s|Reversed 10 s|Steady 2 s|Steady 10 s|True goal|Previous goal",
            (
                (names[k], *(number(r["tracker"][a]) for a in guards.SWITCH), *(number(w[-1]) for w in r["goal"]))
                for k, r in data["conditions"].items()
            ),
        ),
        table(
            "Hidden goal|Ordinary practice|Both changes",
            (
                (label(f), *(" / ".join(number(s) for s in r["families"][j]) for r in data["conditions"].values()))
                for j, f in enumerate(guards.ring.FAMILIES)
            ),
        ),
        "Goal entries show true / previous feedback in the last ten seconds. These generated worlds give no direct goal coordinate.",
        "## Reverse the aircraft motors in flight",
        "Both motors change sign at 10 seconds, including any queued command reaching the aircraft at that instant. The paired steady flight uses the same starting world and commands until then. Direct changes below compare files at the same training step. The final column subtracts the steady gain from the switched gain over seconds 10–20. Inspect both components since worse steady control can make this contrast larger.",
        table(
            "Updates|Steady 10–20 s|Switched 10–12 s|Switched 10–20 s|Switched gain minus steady gain",
            (
                (f"{int(n):,}", *(interval(t[k]) for k in ("steady", "early", "late", "interaction")))
                for n, t in data["trajectory"].items()
            ),
        ),
        "A higher score after switching does not show how the controller inferred the change. Every intervention here is descriptive. All ten intermediate and final checkpoints follow one of two schedules. Extended ends at 4,096 updates and has a different rate schedule from the 4,096th update of either long run.",
    ]
    for j, d in enumerate(archive.DELAYS):

        def cells(row):
            return (
                number(row["early"]),
                number(row["late"]),
                row["crashes"],
                f"{row['clear20']}/{row['clear10']}" if row["clear10"] else "—",
            )

        lines.extend(
            [
                f"### {d} ms motor delay",
                "The same 64 starts appear in each row. Clear at 10 s is the number without an earlier crash. Survival is the number of these still crash-free at 20 s over the eligible count. A dash means no eligible starts. Crashes count all events after 10 s.",
                table(
                    "Controller|Clear at 10 s|Steady 2 s|Steady 10 s|Crashes|Survival|Switched 2 s|Switched 10 s|Crashes|Survival",
                    (
                        (
                            name,
                            data["recovery"][k][j]["steady"]["clear10"],
                            *(cell for m in reversal.MODES for cell in cells(data["recovery"][k][j][m])),
                        )
                        for k, name in series.items()
                    ),
                ),
            ]
        )
    return "\n\n".join(lines) + "\n"
