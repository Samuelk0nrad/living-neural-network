"""Post hoc comparison of native failure events and reward on the same recorded visits."""

import numpy as np

from . import (
    archive,
    cohort,
    duration,
    duration_fixed,
    frequency_fixed,
    installed,
    statistics,
    tables,
)

SHARED = (("long", "short"), ("long_mixed", "long"), ("long_mixed", "short"))
VISIBLE = (("long_visible", "long"), ("long_mixed", "long_visible"))
CHANGING = (("long_changing", "long_mixed"),)
SERIES = {
    "duration": ("Duration", SHARED + VISIBLE),
    "frequency": ("Frequency", SHARED + CHANGING),
    "duration_fixed": ("Duration files", (("long_mixed", "long"),)),
    "frequency_fixed": ("Frequency files", CHANGING),
}
FIRST = ("short", "long", "long_mixed")
BODIES = statistics.FAILURES
INDICES = [archive.BODIES.index(b) for b in BODIES]
CRASHES = archive.RESULTS.index("crashes")
REWARD = archive.RESULTS.index("mean")


def _trained(plan, fits=cohort.FITS):
    """Split the case axis before selecting any bodies. Keep the paired block axis first."""
    data = [duration.read(i, plan)["values"] for i in fits]
    return dict(zip(plan.cases, np.stack(data, axis=1), strict=True))


def _record(row):
    counts = [statistics.counts(row, d) for d in range(len(archive.DELAYS))]
    return {
        "ordinary": counts[0],
        "delayed_failures": counts[1],
        "total": sum(sum(c.values()) for c in counts),
        "clear": {b: int((row[:, i, ..., CRASHES] == 0).sum()) for b, i in zip(BODIES, INDICES, strict=True)},
        "primary": float(statistics.endpoint(row).mean()),
    }


def _change(a, b):
    effect = statistics.effect(a, b)
    return {k: effect[k] for k in ("gain", "low", "high", "blocks")}


def _outcomes(a, b):
    return {"events": _change(a[..., CRASHES], b[..., CRASHES]), "reward": _change(a[..., REWARD], b[..., REWARD])}


def _contrast(left, right):
    # Take only along the body axis. Mixing advanced indexing with field selection can move it ahead of blocks.
    a, b = (np.take(row, INDICES, axis=1) for row in (left, right))
    joint = _outcomes(a, b)
    events, reward = (np.asarray(joint[k]["blocks"]) for k in ("events", "reward"))
    return {
        **joint,
        "primary": _change(statistics.endpoint(left), statistics.endpoint(right)),
        "more_with_higher": int(((events > 0) & (reward > 0)).sum()),
        "fewer_with_lower": int(((events < 0) & (reward < 0)).sum()),
        "bodies": {
            body: {
                "both": _outcomes(a[:, i], b[:, i]),
                **{str(ms): _outcomes(a[:, i, d], b[:, i, d]) for d, ms in enumerate(archive.DELAYS)},
            }
            for i, body in enumerate(BODIES)
        },
    }


def _cases(pairs):
    return dict.fromkeys(k for pair in pairs for k in reversed(pair))


def _compare(rows, series):
    _, pairs = SERIES[series]
    return {
        "records": {k: _record(rows[k]) for k in _cases(pairs)},
        "changes": {f"{a}-{b}": _contrast(rows[a], rows[b]) for a, b in pairs},
    }


def summary():
    """Require the complete validated archives, with no imputation or pooling of starts."""
    rows = _trained(duration.ORIGINAL)
    study = _compare(rows, "duration")
    study["first"] = {k: _record(rows[k][:1]) for k in FIRST}
    return {
        "duration": study,
        "frequency": _compare(_trained(duration.FOLLOWUP), "frequency"),
        "duration_fixed": _compare(installed.read(duration_fixed.STUDY)[1], "duration_fixed"),
        "frequency_fixed": _compare(installed.read(frequency_fixed.STUDY)[1], "frequency_fixed"),
    }


def results(study):
    def name(key):
        return key.replace("_", " ").title()

    def entries(field):
        for series, (title, pairs) in SERIES.items():
            link = f"[{title}]({series.replace('_', '-')}.md)"
            if field == "changes":
                for a, b in pairs:
                    yield link, f"{name(a)} − {name(b)}", study[series][field][f"{a}-{b}"]
            else:
                for k in _cases(pairs):
                    yield link, name(k), study[series][field][k]

    def counts(row):
        return [f"{row['ordinary'][b]} / {row['delayed_failures'][b]}" for b in BODIES]

    def fixed(series):
        ((a, b),) = SERIES[series][1]
        records = study[series]["records"]
        bodies = study[series]["changes"][f"{a}-{b}"]["bodies"]
        changes = ", ".join(f"{estimate(bodies[k]['both']['events'], 3)} for {tables.label(k)}" for k in BODIES)
        return (
            f"Across 576 matched visits per viewer file, **{name(a)}** recorded {records[a]['total']:,} events "
            f"against {records[b]['total']:,} for **{name(b)}**. Combining both delays, the changes per visit were {changes}."
        )

    table, estimate = tables.table, tables.estimate
    header = "|".join(tables.label(b) for b in BODIES)
    parts = [
        "# Does more training change how often the controller fails?",
        "[Design and limits](stability-design.md) · [Overview](README.md)",
        "This post hoc check counts crashes and falls during each 20-second visit. Lower event counts and higher reward are desirable. A failure costs reward during recovery, so these measures are related. The archives cannot tell us the time to first failure or the longest uninterrupted flight.",
        "Duration and Frequency each pair twelve training runs on eight starts per run. They reuse some networks on different starts. Each file comparison instead pairs twelve groups of eight starts for fixed weights from training seed 1240. We keep the four sets separate.",
        "## Paired changes",
        "We compare events per visit and reward for the raw drone, cartpole and quad at both delays. Primary reward covers all seven main bodies. The last column counts blocks with higher reward and more events, then lower reward and fewer events, on the three bodies. The descriptive 95% intervals resample whole paired blocks without adjustment for multiple comparisons.",
        table(
            "Study|Difference|Events per visit|Reward on three bodies|Primary reward|Both up / both down",
            (
                (
                    title,
                    key,
                    estimate(v["events"], 3),
                    estimate(v["reward"]),
                    estimate(v["primary"]),
                    f"{v['more_with_higher']} / {v['fewer_with_lower']}",
                )
                for title, key, v in entries("changes")
            ),
        ),
        "## Observed events",
        "Each body shows event totals at 0 / 40 ms across 96 starts. The last column counts visits with zero events out of 192 per body, in the same body order.",
        table(
            f"Study|Controller|{header}|Total events|Event-free visits",
            (
                (title, key, *counts(v), v["total"], " / ".join(str(v["clear"][b]) for b in BODIES))
                for title, key, v in entries("records")
            ),
        ),
        "## Changes within each body",
        fixed("duration_fixed"),
        fixed("frequency_fixed"),
        "The same subtraction applies to events per visit and reward at each motor delay. Each row uses only the named body.",
        table(
            "Study|Difference|Body|Events at 0 ms|Reward at 0 ms|Events at 40 ms|Reward at 40 ms",
            (
                (
                    title,
                    key,
                    tables.label(body),
                    *(
                        estimate(v["bodies"][body][str(ms)][metric], precision)
                        for ms in archive.DELAYS
                        for metric, precision in (("events", 3), ("reward", 4))
                    ),
                )
                for title, key, v in entries("changes")
                for body in BODIES
            ),
        ),
        "## Checking the first eight starts",
        "The first Duration block is already included above. Short at seed 1240 is `r12-joint` in the viewer. Counts here combine both delays. The three rows compare specific files on the same starts and cannot establish a training trend or a cause such as forgetting.",
        table(
            f"Controller|{header}|Total events|Primary reward",
            (
                (
                    name(k),
                    *(v["ordinary"][b] + v["delayed_failures"][b] for b in BODIES),
                    v["total"],
                    tables.number(v["primary"]),
                )
                for k in FIRST
                for v in [study["duration"]["first"][k]]
            ),
        ),
    ]
    return "\n\n".join(parts) + "\n"
