"""Validate and rank the shared-start screen of existing 80 ms controllers."""

import argparse
import json
from itertools import product

import numpy as np

from .. import transfer_results
from . import checkpoints as study
from . import trust

OUTPUT = trust.FOLDER / "checkpoint-choice.md"
REFERENCE = (341, "adaptive")
DEFAULT = (460, "fixed8")
RULES = {"fixed8": "Fixed 8", "adaptive": "Adaptive"}


def summarize(raw):
    """Check all paired visits. Preserve body scores for the descriptive breakdown."""
    settings = json.loads(json.dumps(study.settings()))
    expected = list(product(study.SEEDS, study.FILES))
    if any(raw.get(k) != v for k, v in settings.items()) or [(r["seed"], r["init"]) for r in raw["runs"]] != expected:
        raise ValueError("Incomplete or unexpected shared-start screen")

    hashes = study.known_hashes()
    cases = list(product(study.FILES, study.RULES))
    pairs = {key: [] for key in cases}
    for run in raw["runs"]:
        init = run["init"]
        if hashes.setdefault(init, run["sha256"]) != run["sha256"]:
            raise ValueError("Controller changed between starts")
        for rule, visits in zip(study.RULES, run["pair"], strict=True):
            for _, (scores, counts) in zip(study.TIMINGS, visits, strict=True):
                if len(scores) != len(study.BODIES) or any(
                    type(x) not in (int, float) or not -1 <= x <= 1 for x in scores
                ):
                    raise ValueError("Invalid primary scores")
                # Each of these worlds imposes 50 down ticks after each failure.
                if len(counts) != len(study.FAILURES) or any(type(x) is not int or not 0 <= x <= 20 for x in counts):
                    raise ValueError("Invalid visit failure counts")
            pairs[init, rule].append(visits)

    study.verify_manifest(hashes)
    result = {}
    for key, visits in pairs.items():
        # seed × timing × body, keeping each body equally weighted
        scores = np.asarray([[v[0] for v in visits_at_start] for visits_at_start in visits])
        counts = np.asarray([[v[1] for v in visits_at_start] for visits_at_start in visits])
        result[key] = {
            "sha256": hashes[key[0]],
            "mean": scores.mean(axis=(0, 2)),
            "bodies": scores.mean(axis=0),
            "failures": counts.sum(axis=0),
        }
    return result


def margin(rows, key):
    return float(np.min(rows[key]["mean"] - rows[REFERENCE]["mean"]))


def rank(rows):
    """Maximize the weaker gain, then break exact ties in the locked order."""

    def priority(key):
        init, rule = key
        extra = np.count_nonzero(rows[key]["failures"][0] > rows[DEFAULT]["failures"][0])
        return -margin(rows, key), extra, -rows[key]["mean"].mean(), init, rule != "fixed8"

    return sorted(rows, key=priority)


def nominee(rows):
    key = rank(rows)[0]
    return key if margin(rows, key) > 0 else None


def choose(raw):
    """Return (training seed, rule) for confirmation, or None if no file improves both means."""
    return nominee(summarize(raw))


def _label(key):
    return f"{RULES[key[1]]}, fit {key[0]}"


def report(raw):
    rows = summarize(raw)
    ordered = rank(rows)
    winner = nominee(rows)
    lead = winner or REFERENCE
    positive = sum(margin(rows, key) > 0 for key in rows)
    delta = rows[lead]["mean"] - rows[REFERENCE]["mean"]
    lines = [
        "# Screening 42 controller files with two memory rules",
        "",
    ]
    if winner is None:
        better = np.sum([row["mean"] > rows[REFERENCE]["mean"] for row in rows.values()], axis=0)
        closest = next(key for key in ordered if key != REFERENCE)
        gap = rows[closest]["mean"] - rows[REFERENCE]["mean"]
        lines += [
            "**Keep Adaptive 341 for mean reward.** No combination improved both timing means.",
            f"Of the 83 alternatives, {better[0]} beat it with ordinary motors and {better[1]} beat it",
            f"with a 40 ms delay. The closest challenger ({_label(closest)}) scored",
            f"{gap[0]:+.5f} and {gap[1]:+.5f} relative to Adaptive 341, respectively.",
            "The rule stops here. The reserved confirmation starts remain unused.",
        ]
    else:
        lines += [
            f"**Nominate {_label(lead)} for a separate test.** Relative to Adaptive 341",
            f"it gained {delta[0]:+.5f} under ordinary actuation and {delta[1]:+.5f} with 40 ms of motor delay.",
            f"{positive} of the 84 combinations improved both means. The selected file's",
            "advantage may be overstated by choosing it on these starts.",
        ]
    lines += [
        "",
        "This [development screen](checkpoint-protocol.md) was fixed at `fee2e34`.",
        "It compares trained files. No weights changed. It leaves the live default",
        "and the conclusions about training methods unchanged.",
        "",
        "## Shared comparisons",
        "",
        "Each combination used the same 16 starts (88000–88015) on seven equally",
        "weighted bodies at both timings. Each 20 s visit used 250 decisions and",
        "5,000 proposals. That gives 18,816 visits, 4,704,000 decisions and",
        "94,080,000 proposals. No other bodies or goal checks entered the ranking.",
        "",
        "| Controller | Ordinary | 40 ms | Ordinary failures | 40 ms failures |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for key in dict.fromkeys((lead, REFERENCE, DEFAULT)):
        r = rows[key]
        a, b = r["mean"]
        failures = [" / ".join(map(str, counts)) for counts in r["failures"]]
        lines.append(f"| {_label(key)} | {a:+.5f} | {b:+.5f} | {failures[0]} | {failures[1]} |")
    lines += [
        "",
        "Failure totals list planar drone crashes, cart falls and quadcopter crashes, in that",
        "order. A single visit can include repeated failures and automatic restarts.",
    ]
    if winner is None:
        lines += [
            "",
            "The [published 341 weights](../round-6/ends-4-341.npz) use the",
            "[adaptive 8/16 rule](../round-6/adaptive-choice.md) in this comparison.",
        ]
    if winner is not None:
        crashes = rows[lead]["failures"][0] - rows[DEFAULT]["failures"][0]
        lines += [
            f"The selected file had {crashes[0]:+d} planar crashes, {crashes[1]:+d} cart falls",
            f"and {crashes[2]:+d} quad crashes relative to the default on ordinary starts.",
            "",
            "### Selected file relative to Adaptive 341",
            "",
            "| Mechanism | Ordinary difference | 40 ms difference |",
            "| --- | ---: | ---: |",
        ]
        differences = rows[lead]["bodies"] - rows[REFERENCE]["bodies"]
        for name, (a, b) in zip(study.BODIES, differences.T, strict=True):
            lines.append(f"| {transfer_results.NAMES[name]} | {a:+.5f} | {b:+.5f} |")
    lines += [
        "",
        "## All 84 combinations",
        "",
        "The smaller gain is the lower of the two reward differences from Adaptive 341.",
        "Exact ties favor fewer kinds of increased ordinary failures versus Fixed 8, fit 460,",
        "then higher mean across timings, lower training seed and finally Fixed 8.",
        "Ranks use full precision. Adaptive mixes estimates from eight and sixteen",
        "outcomes using recent errors. Both rules use the same eight movements.",
        "",
        "| Rank | Fit | Rule | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |",
        "| ---: | ---: | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for place, key in enumerate(ordered, 1):
        a, b = rows[key]["mean"]
        c, d = (" / ".join(map(str, counts)) for counts in rows[key]["failures"])
        lines.append(
            f"| {place} | {key[0]} | {RULES[key[1]]} | {a:+.5f} | {b:+.5f} | {margin(rows, key):+.5f} | {c} | {d} |"
        )
    lines += [
        "",
        "## Verify the files and ranking",
        "",
        f"Controller file for {_label(lead)} under `lab/.cache/r6`",
        "",
        f"`{study.FILES[lead[0]]}`",
        "",
        f"SHA-256 `{rows[lead]['sha256']}`",
        "",
        "All six development files and twelve history files matched the saved",
        "[training](../round-6/data/current-budget.json) and [history](../round-6/data/history-check.json)",
        "digests. Files 341 and 460 also matched the published weights. The 36 files",
        "in the control, motion and history reproduction folders matched the separate",
        "original archives byte for byte. The validator checks the complete ordered",
        "list of file identities without requiring those archives.",
        "",
        "Each [saved record](data/checkpoints.json) identifies one training seed,",
        "start and file digest. Index `pair` by rule, then timing, in the orders given",
        "in the file. Each entry contains seven full-precision mean rewards and three",
        "integer failure counts in the declared body and failure orders.",
        "",
        "To check the saved [ranking](../../lab/continual/attention/checkpoint_choice.py), run",
        "",
        "```sh",
        ".venv/bin/python -m lab.continual.attention.checkpoint_choice --check",
        ".venv/bin/python -m unittest lab.tests.test_attention_checkpoints",
        "```",
        "",
        "To rerun the [screen](../../lab/continual/attention/checkpoints.py) with the",
        "[Round 6 archives](../round-6/reproduce.md) at the paths in `files` under `lab/.cache/r6`, run",
        "",
        "```sh",
        "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        "nice -n 12 .venv/bin/python -m lab.continual.attention.checkpoints --jobs 10 --output research/round-7/data/checkpoints.json",
        ".venv/bin/python -m lab.continual.attention.checkpoint_choice",
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    saved = json.loads(study.SOURCE.read_text())
    content = report(saved)
    if args.check:
        if OUTPUT.read_text() != content:
            raise SystemExit("Regenerate the checkpoint report")
    else:
        OUTPUT.write_text(content)
    print(choose(saved))
