"""Validate and summarize the hidden-change diagnostic using complete training groups."""

import argparse
import json
from itertools import product

import numpy as np

from . import choice, recovery, screen, trust
from . import recovery_study as study

OUTPUT = trust.FOLDER / "recovery.md"
NAMES = {**choice.NAMES, "zero": "Zero", "random": "Random"}
TITLES = {"goal": "Hidden goal reversal", "motor": "One reversed motor", "delay": "40 ms motor delay begins"}
# All equally likely ordered bootstrap samples. No Monte Carlo seed is needed.
DRAWS = np.indices((6,) * 6).reshape(6, -1).T
WINDOWS = tuple(recovery.WINDOWS)


def _events(init):
    """Regenerate the hidden assignment without running any policy or physics."""
    for seed, (slot, family) in product(study.seeds(init), enumerate(recovery.FAMILIES)):
        wiring = np.random.default_rng([seed, 7052, slot])
        wiring.permutation(recovery.SENSORS)
        motor = int(wiring.integers(recovery.MOTORS))
        for i, change in enumerate(recovery.CHANGES):
            onset = int(np.random.default_rng([seed, 7054, slot, i]).integers(128, 192))
            yield [seed, family, change, onset, motor if change == "motor" else None]


def _validate(run, reference, events):
    case, init = run["case"], run["init"]
    expected = {"case": case, "init": init}
    if case not in study.CONTROLS:
        record = reference[case, init]
        expected.update({k: record[k] for k in ("source", "weights", "parameters") if k in record})
    if {k: v for k, v in run.items() if k != "rows"} != expected:
        raise ValueError("Recovery checkpoints differ from the frozen memory comparison")
    rows = run["rows"]
    for row, event in zip(rows, events, strict=True):
        if len(row) != 9 or row[:5] != event or row[5] is not True:
            raise ValueError("Mismatched event or divergent prefix")
        first, pre = row[6:8]
        if first is not None and (type(first) is not int or not 1 <= first < recovery.POST or case in study.CONTROLS):
            raise ValueError("Impossible response to the hidden event")
        if not -1 <= pre <= 1:
            raise ValueError("Invalid pre-event mean")

    scores = np.asarray([row[-1] for row in rows], dtype=float)
    if scores.shape != (len(events), 6, 3) or not np.all(np.abs(scores) <= 1):
        raise ValueError("Invalid score matrix")
    lengths = [stop - start for start, stop in recovery.WINDOWS.values()]
    pooled = np.average(scores[:, :-1], weights=lengths[:-1], axis=1)
    if not np.allclose(pooled, scores[:, -1], rtol=0, atol=1e-14):
        raise ValueError("Window lengths do not recover the complete score")
    response = np.array([row[6] or recovery.POST for row in rows])
    ends = np.array([stop for _, stop in recovery.WINDOWS.values()])
    if np.any((scores[:, :, 0] != scores[:, :, 2]) & (ends[None] <= response[:, None])):
        raise ValueError("Replay gain before the first different command")
    if case == "zero":
        physical = np.array([row[2] != "goal" for row in rows])
        if not np.array_equal(scores[physical, :, 0], scores[physical, :, 1]):
            raise ValueError("Zero drive changed under delayed or reversed motors")
    return scores, response


def summarize(raw):
    """Keep the six fit means paired. Preserve response offsets at event resolution."""
    settings = json.loads(json.dumps(study.settings()))
    if any(raw.get(k) != v for k, v in settings.items()) or [(r["case"], r["init"]) for r in raw["runs"]] != list(
        product(study.CASES, study.INITS)
    ):
        raise ValueError("Missing or unexpected study pairs")
    reference = {(r["case"], r["init"]): r for r in json.loads(screen.SOURCE.read_text())["runs"]}
    draws = {init: list(_events(init)) for init in study.INITS}
    scores, response = zip(*[_validate(r, reference, draws[r["init"]]) for r in raw["runs"]], strict=True)
    # Each fit has 4 seeds × 4 families, each with all three paired events.
    observations = np.asarray(scores).reshape(len(study.CASES), 6, 4, 4, 3, 6, 3)
    means = observations.mean(axis=(2, 3))
    family = observations[..., -1, :].mean(axis=(1, 2))
    offsets = np.asarray(response).reshape(len(study.CASES), 6 * 16, 3)
    result = {}
    for i, case in enumerate(study.CASES):
        for j, change in enumerate(recovery.CHANGES):
            row = {"offsets": offsets[i, :, j], "family_gain": family[i, :, j, 0] - family[i, :, j, 2]}
            for k, name in enumerate(WINDOWS):
                values = means[i, :, j, k].T
                row[name] = dict(zip(study.SCORES, values, strict=True))
                row[name]["gain"] = values[0] - values[2]
            result[case, change] = row
    return result


def interval(differences):
    """Descriptive percentile interval over all 6**6 resamplings of six matched fits."""
    values = np.asarray(differences)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("Need one finite paired difference per training group")
    low, high = np.quantile(values[DRAWS].mean(axis=1), (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def _comparison(values):
    mean, low, high = interval(values)
    return f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]"


def _event_table(results, change):
    """Reward and replay gain use the same event window for each matched comparison."""
    lines = [
        f"## {TITLES[change]}",
        "",
        "| Estimator | Changed | Unchanged | Replay | Gain | First (ms) | Early | Next | Late | Fresh |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for case in study.CASES:
        row = results[case, change]
        responses = row["offsets"][row["offsets"] < recovery.POST]
        first = f"{np.median(responses) * 80:.0f}" if len(responses) else "—"
        fields = [
            NAMES[case],
            *(f"{row['all'][key].mean():+.4f}" for key in (*study.SCORES, "gain")),
            first,
            *(f"{row[k]['gain'].mean():+.4f}" for k in ("early", "next", "late", "fresh")),
        ]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "<details>",
        "<summary>Paired differences and 95% resampling intervals</summary>",
        "",
        "Mean changed reward minus each comparison over 12.8 s. The replay column uses each",
        "controller's own replay. All other columns use the other controller's changed reward.",
        "",
        "| Estimator | Replay | Fixed 8 | Adaptive 8/16 | Zero | Random |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    references = (*trust.REFERENCE, *study.CONTROLS)
    for case in trust.CASES:
        full = results[case, change]["all"]
        fields = [NAMES[case], _comparison(full["gain"])]
        for ref in references:
            delta = full["changed"] - results[ref, change]["all"]["changed"]
            fields.append("—" if ref == case else _comparison(delta))
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "Difference in gain relative to each reference, subtracting each controller's own replay first.",
        "",
        "| Estimator | Gain vs Fixed 8 | Gain vs Adaptive 8/16 |",
        "| --- | ---: | ---: |",
    ]
    for case in trust.CASES:
        gain = results[case, change]["all"]["gain"]
        fields = [NAMES[case]]
        for ref in trust.REFERENCE:
            delta = gain - results[ref, change]["all"]["gain"]
            fields.append("—" if ref == case else _comparison(delta))
        lines.append("| " + " | ".join(fields) + " |")
    return [*lines, "", "</details>", ""]


def report(raw):
    results = summarize(raw)

    def gain(case, event, window="all"):
        return results[case, event][window]["gain"].mean()

    def difference(event, ref):
        return _comparison(results["attention", event]["all"]["changed"] - results[ref, event]["all"]["changed"])

    lines = [
        "# What happened after a hidden change?",
        "",
        "**All eight estimators improved on replay when a goal or motor reversed. All eight",
        "did worse when a 40 ms motor delay appeared.** The direction held in all six fits of",
        "each estimator over 12.8 seconds and in the final 2.56 seconds. It also held over",
        "the full interval for every estimator in each of the four generated families.",
        "Even with delay, all eight earned more average reward than zero or random commands.",
        "",
        "Replay sends the commands from an unchanged twin through the changed world.",
        "The twin can keep planning from observations without the new delay. Its actions",
        "are an offline comparison unavailable to the live controller. Simply ignoring",
        "feedback would not reproduce them. The gap persisted long after all pre-change",
        "observations left memory. This makes stale observations alone an incomplete",
        "explanation. The physical state can still carry consequences of earlier mistakes.",
        "",
        "## Did attention help?",
        "",
        f"After a goal reversal, Attention 8 gained {gain('short', 'goal', 'next'):+.4f} over replay during",
        f"0.40–1.68 s, ahead of Adaptive 8/16 at {gain('adaptive', 'goal', 'next'):+.4f}. Over the full interval",
        f"the order reversed ({gain('short', 'goal'):+.4f} against {gain('adaptive', 'goal'):+.4f}).",
        "The early advantage faded as the visit progressed.",
        "",
        "Attention 18 earned lower average reward than Adaptive 8/16 after each change.",
        "It had a smaller loss relative to its own replay under delay, where its replay",
        "also scored lower. The table compares **changed reward** directly. Feedforward 18",
        "has the same weight count as Attention 18.",
        "",
        "| Change | Attention 18 minus Adaptive 8/16 | Attention 18 minus Feedforward 18 |",
        "| --- | ---: | ---: |",
    ]
    for event in recovery.CHANGES:
        lines.append(f"| {TITLES[event]} | {difference(event, 'adaptive')} | {difference(event, 'local')} |")
    lines += [
        "",
        "## Reading the results",
        "",
        "The [protocol](recovery-protocol.md) was fixed at `a07c473` after the",
        "[development decision](memory.md). Each estimator used the same six frozen",
        "networks, four new starts per network and four generated families, giving",
        "96 events per change. No weights or selection criteria changed.",
        "",
        "Changed, unchanged and replay are 12.8 s mean rewards. Gain subtracts replay",
        "from changed reward. The last four columns show gain at 0.08–0.40 s,",
        "0.40–1.68 s, 1.68–10.24 s and 10.24–12.80 s. The first 80 ms always",
        "had zero gain. First gives the median time before a different command was",
        "issued, which can reflect ordinary feedback without explicit change detection.",
        "All eight estimators eventually responded on every visit. Zero and random commands",
        "always matched their unchanged twins.",
        "",
        "Intervals use the 2.5th and 97.5th percentiles over all 46,656 ordered",
        "resamples of the six paired training groups. Each group keeps its 16 worlds",
        "together. These exploratory intervals omit correction for multiple comparisons.",
        "New starts on familiar simulated families cannot establish transfer to new bodies.",
        "",
    ]
    for event in recovery.CHANGES:
        lines += _event_table(results, event)
    lines += [
        "## Reproduce",
        "",
        "The [saved scores](data/recovery.json) include exact means by event and window.",
        "Column names appear under `fields` and `scores`. Each inner score array follows",
        "the declared `windows` order. The [validator](../../lab/continual/attention/recovery_results.py)",
        "checks checkpoint identities against the [development data](data/memory.json),",
        "event assignments, prefix agreement, timing and control invariants.",
        "",
        "To verify this report from saved data, run",
        "",
        "```sh",
        ".venv/bin/python -m lab.continual.attention.recovery_results --check",
        ".venv/bin/python -m unittest lab.tests.test_memory_recovery_results",
        "```",
        "",
        "To repeat the [evaluation](../../lab/continual/attention/recovery_study.py) with the",
        "same base files and trained estimators in `lab/.cache/r7/trust`, run",
        "",
        "```sh",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "nice -n 10 .venv/bin/python -m lab.continual.attention.recovery_study --jobs 10 --output research/round-7/data/recovery.json",
        ".venv/bin/python -m lab.continual.attention.recovery_results",
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report(json.loads(study.SOURCE.read_text()))
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the recovery report")
    else:
        OUTPUT.write_text(content)
