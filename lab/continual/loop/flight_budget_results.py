"""Evaluate the registered minimum effect on new networks, separately from the discovery files."""

import numpy as np

from ..adaptation import results as tests
from . import archive, flight, guards
from . import flight_budget as study
from .tables import label, number, table

MARGIN = 0.10
RESAMPLE = 1500064
LABELS = {
    "parent": "Long Changing",
    "extended": "4,096 updates",
    "long_run": "16,384 updates",
    "zero": "Zero",
    "expert": "Expert",
    "hover": "Hover",
}


def primary(change):
    """Only average after pairing. Fit 1240 never contributes to this test."""
    x = np.asarray(change, dtype=np.float64)
    if x.shape != (len(study.FITS),) or not np.isfinite(x).all():
        raise ValueError("Expected one finite flight reward difference per independent fit")
    lo, hi = np.quantile(x[tests.resample(study.FITS, RESAMPLE)].mean(1), [0.025, 0.975])
    plus, minus = int((x > MARGIN).sum()), int((x < MARGIN).sum())
    p = tests.sign_test(plus, minus)
    return {
        "gain": float(x.mean()),
        "low": float(lo),
        "high": float(hi),
        "positive": plus,
        "negative": minus,
        "p": float(p),
        "margin": MARGIN,
        "passed": bool(plus >= 7 and lo > MARGIN and p < 0.05),
        "blocks": x.tolist(),
    }


def _outcome(x):
    # All starts and delays have equal weight for reward. Pool event and
    # at-risk counts before computing failures per active minute.
    reward, hits, _, ticks, _, _ = np.moveaxis(x, -1, 0)
    return {
        "reward": float(reward.mean()),
        "clear": int((hits == 0).sum()),
        "visits": int(hits.size),
        "crashes": int(hits.sum()),
        "per_minute": float(60 * hits.sum() / (flight.DT * ticks.sum())) if ticks.sum() else None,
    }


def _flight(v, signs):
    # [fit, delay, start, window, field]
    if v.shape != (8, 2, 8, 2, 6) or signs.shape != (8, 8) or signs.dtype != np.bool_:
        raise ValueError("Expected two complete flight windows per delay and start")
    no_event = v[..., 1] == 0
    if np.any(no_event[..., 1] & ~no_event[..., 0]):
        raise ValueError("Recovery cannot make a visit crash-free")
    windows = {}
    for j, seconds in enumerate(flight.WINDOWS):
        x = v[..., j, :]
        mask = np.broadcast_to(signs[:, None], x.shape[:-1])
        windows[str(seconds)] = {
            "all": _outcome(x),
            "delays": [_outcome(x[:, d]) for d in range(2)],
            "wires": [_outcome(x[mask == same]) if np.any(mask == same) else None for same in (True, False)],
            "blocks": x[..., 0].mean((1, 2)).tolist(),
        }
    return windows


def _skills(native, tracker, goals):
    other = [b for b in archive.BODIES if b != flight.BODY]
    return {
        "other": float(native[:, [archive.BODIES.index(b) for b in other], ..., 0].mean()),
        "bodies": {
            b: {"reward": float(native[:, j, ..., 0].mean()), "failures": int(native[:, j, ..., 3].sum())}
            for j, b in enumerate(archive.BODIES)
            if b in other
        },
        "tracker": dict(zip(guards.SWITCH, tracker.mean((0, 1)).tolist(), strict=True)),
        "goal": goals.mean((0, 1, 2)).tolist(),
        "families": goals[..., -1].mean((0, 1)).tolist(),
    }


def summarize(records, sources, references):
    if set(records) != set(study.FITS) or tuple(sources) != ("independent", "discovery"):
        raise ValueError("Expected the eight independent blocks, each with a separate discovery comparison")
    data = {
        field: np.stack([records[i][field] for i in study.FITS])
        for field in ("same_sign", "flight", "references", "native", "goals", "tracker")
    }
    result = {"fits": list(study.FITS), "labels": LABELS, "sources": {}}
    for r, source in enumerate(sources):
        rows = {}
        for j, k in enumerate(study.CASES):
            rows[k] = {
                "flight": _flight(data["flight"][:, r, j], data["same_sign"]),
                **_skills(data["native"][:, r, j], data["tracker"][:, r, j], data["goals"][:, r, j]),
            }
        result["sources"][source] = rows
    result["references"] = {k: _flight(data["references"][:, j], data["same_sign"]) for j, k in enumerate(references)}
    rows = result["sources"]["independent"]
    long, short = [np.asarray(rows[k]["flight"]["20"]["blocks"]) for k in ("long_run", "extended")]
    result["primary"] = primary(long - short)
    return result


def summary():
    from . import flight_budget_eval as evaluation

    return summarize({i: evaluation.read(i) for i in study.FITS}, evaluation.SOURCES, evaluation.REFERENCES)


def results(data):
    p = data["primary"]
    verdict = "passed" if p["passed"] else "did not pass"
    trial = data["sources"]["independent"]
    anchor = data["sources"]["discovery"]
    lines = [
        "# Does longer flight practice help after retraining?",
        "[Registered test](flight-budget-design.md) · [One-run study](batch-scale.md) · [Round 12](README.md)",
        f"**The replication {verdict} its one planned test.** Across eight new training runs, increasing practice from 4,096 to 16,384 updates changed 20-second planar flight reward by **{number(p['gain'])}**. The paired 95% interval was [{number(p['low'])}, {number(p['high'])}]. The gain exceeded +0.10 on {p['positive']} of eight fits. The one-sided sign test against that threshold gave p = {number(p['p'], 6)}.",
        "Within each fit, both 101,640-parameter networks began independently from the same Long Changing checkpoint. They used the same training worlds in the same order while the streams overlapped. Each followed a cosine rate schedule across its full run. Training duration changes the number of examples and optimizer steps as well as the rate at each update. Evaluation forces a fresh reading and command every 40 ms. The original discovery file is excluded from this test.",
        table(
            "Fit|4,096|16,384|Change",
            (
                (i, number(short), number(long), number(x))
                for i, short, long, x in zip(
                    data["fits"],
                    trial["extended"]["flight"]["20"]["blocks"],
                    trial["long_run"]["flight"]["20"]["blocks"],
                    p["blocks"],
                    strict=True,
                )
            ),
        ),
        "The interval uses 20,000 resamples of the eight paired training fits. Each fit contributes eight new starts, repeated at both delays. The primary outcome includes every recovery pause. Passing requires at least seven gains above +0.10, p below .05 and a lower endpoint above +0.10.",
        "## Staying airborne",
        "Every 20-second result is the prefix of a 60-second flight. The last column at 60 seconds divides the remaining crash-free visits by those that reached 20 seconds without a crash. A visit with a failure can recover reward but cannot regain its crash-free status. Rates divide all events by pooled minutes of active flight.",
    ]

    def flight_row(title, v, t):
        x = v[t]["all"]
        first = v["20"]["all"]["clear"]
        return (
            title,
            t,
            number(x["reward"]),
            *(number(d["reward"]) for d in v[t]["delays"]),
            f"{x['clear']}/{x['visits']}",
            x["crashes"],
            number(x["per_minute"], 2),
            f"{x['clear']}/{first}" if t == "60" and first else "—",
        )

    jobs = [(LABELS[k], r["flight"]) for k, r in trial.items()]
    jobs.extend((LABELS[k], v) for k, v in data["references"].items())
    jobs.extend((f"Fit 1240 · {LABELS[k]}", r["flight"]) for k, r in anchor.items())
    lines.append(
        table(
            "File|s|Reward|0 ms|40 ms|Clear|Crashes|Per active min|Clear at 60 of clear at 20",
            (flight_row(title, v, t) for title, v in jobs for t in ("20", "60")),
        )
    )
    lines += [
        "Fit 1240 uses the discovery files on the same 64 fresh starts. The other learned rows use eight independent sets of weights. The reference commands are shared across comparisons. Hover and Expert have privileged information. Zero commands can still generate lift.",
        "### Motor delay",
        table(
            "File|s|Delay|Clear|Crashes|Per active min",
            (
                (
                    title,
                    t,
                    f"{ms} ms",
                    f"{w['clear']}/{w['visits']}",
                    w["crashes"],
                    number(w["per_minute"], 2),
                )
                for title, v in jobs
                for t in ("20", "60")
                for ms, w in zip(archive.DELAYS, v[t]["delays"], strict=True)
            ),
        ),
        "### Motor signs",
        "The evaluation checked the sign of each rotor wire on a separate copy of the motor connection. The controller does not receive this information.",
        table(
            "File|s|Signs|Reward|Clear|Crashes|Per active min",
            (
                (
                    title,
                    t,
                    sign,
                    number(w["reward"]),
                    f"{w['clear']}/{w['visits']}",
                    w["crashes"],
                    number(w["per_minute"], 2),
                )
                for title, v in jobs
                for t in ("20", "60")
                for sign, w in zip(("Same", "Opposite"), v[t]["wires"], strict=True)
                if w
            ),
        ),
    ]
    for title, rows in (("Eight independent fits", trial), ("Discovery files on fresh starts", anchor)):
        lines.extend(
            [
                f"## {title}",
                "The other ten bodies receive equal weight. Each cell below shows 20-second reward and total recorded failure events across the 128 visits. Zero events are uninformative for bodies without a failure counter.",
                table(
                    "Body|Long Changing|4,096 updates|16,384 updates",
                    [
                        (
                            label(b),
                            *(
                                f"{number(v['bodies'][b]['reward'])} / {v['bodies'][b]['failures']}"
                                for v in rows.values()
                            ),
                        )
                        for b in rows["parent"]["bodies"]
                    ]
                    + [("Mean reward", *(number(v["other"]) for v in rows.values()))],
                ),
                "Tracker columns give reward in the first two seconds and the full ten seconds after both motor signs change, followed by the same windows with steady motors. Goal columns give mean reward in the final ten seconds under true feedback and under feedback for the previous goal.",
                table(
                    "File|Reversed 2 s|Reversed 10 s|Steady 2 s|Steady 10 s|True goal|Previous goal",
                    (
                        (
                            LABELS[k],
                            *(number(r["tracker"][a]) for a in guards.SWITCH),
                            *(number(v[-1]) for v in r["goal"]),
                        )
                        for k, r in rows.items()
                    ),
                ),
                table(
                    "Hidden goal|Long Changing|4,096 updates|16,384 updates",
                    (
                        (label(f), *(" / ".join(number(x) for x in r["families"][j]) for r in rows.values()))
                        for j, f in enumerate(guards.ring.FAMILIES)
                    ),
                ),
                "Each pair in the last table gives true / previous feedback. All outcomes beyond the registered flight contrast are descriptive.",
            ]
        )
    lines.append(
        "The comparison measures simulated flight and retention. It cannot certify real-world performance or replace the separate fixed-file and sealed tests."
    )
    return "\n\n".join(lines) + "\n"
