"""Fresh test of whether overriding the transfer model with random commands is worthwhile."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    center_path,
    demo,
    planning_schedule,
    ring,
    screen,
    selection,
    transfer_check,
    transfer_results,
)
from .goals import _score
from .lifetime import STEPS, GeneratedBody
from .run import arguments
from .run import run as run_study
from .worlds import HOLDOUT

INITS = tuple(range(380, 392))
LIVES = 8
CASES = ("scheduled", "immediate", "neutral")
LABELS = {"immediate": "Plan immediately", "scheduled": "Explore first", "neutral": "Zero commands"}
NAMES = {**transfer_results.NAMES, "moving": "Moving goal", "moving_benefit": "Moving feedback benefit"}
SOURCE = transfer_results.FOLDER / "data" / "planning-check.json"


def seeds(i):
    if i not in INITS:
        raise ValueError("Reserved for the planning follow-up")
    start = 48000 + (i - INITS[0]) * LIVES
    return range(start, start + LIVES)


class Moving(GeneratedBody):
    """Reward an invisible moving goal in reading space on a tethered body."""

    def __init__(self, seed, *, feedback):
        super().__init__(HOLDOUT, seed, sensors=5, motors=3)
        rng = np.random.default_rng([seed, 1611])
        phase = rng.uniform(-np.pi, np.pi)
        omega = rng.choice((-1, 1)) * rng.uniform(0.4, 1.2)
        angle = phase + omega * np.arange(1, STEPS + 1) * 0.1
        self.targets = 0.45 * np.column_stack((np.cos(angle), np.sin(angle)))
        self.feedback = feedback
        self.actual = []

    def step(self, action):
        center = super().step(action)
        reward = float(_score(self.observation, self.targets[len(self.actual)]))
        self.actual.append(reward)
        return reward if self.feedback else center


def moving(model, seed, case, *, evaluate=planning_schedule.visit):
    scores = []
    for feedback in (True, False):
        body = Moving(seed, feedback=feedback)
        evaluate(model, body, seed, case)
        scores.append(float(np.mean(body.actual[STEPS // 2 :])))
    return {"seed": seed, "score": scores[0], "cross": scores[1]}


def measure(init, archives=None):
    draws = seeds(init)
    base, updates = selection.fit(init, transfer_check.CANDIDATE)
    if archives is not None:
        demo.save(base, Path(archives) / f"{transfer_check.CANDIDATE}-{init}.npz")
    net = selection.configure(base, transfer_check.CALIBRATION)
    scores = {}
    for case in CASES:
        trials = []
        for name, seed in product(transfer_check.BODIES, draws):
            body = transfer_check.body(name, seed)
            if case == "neutral":
                row = center_path.reference(body, seed, False)
            else:
                row = planning_schedule.visit(net, body, seed, case)
            trials.append({"body": name, "seed": seed, **row})
        result = {"trials": trials}
        if case != "neutral":
            result["goals"] = [
                planning_schedule.objectives(net, family, seed, case) for family, seed in product(ring.FAMILIES, draws)
            ]
            result["moving"] = [moving(net, seed, case) for seed in draws]
        scores[case] = result
    return {"init": init, "updates": updates, "parameters": sum(w.size for w in net.weights), "scores": scores}


def summarize(raw):
    """Pair by the declared fit, body, family and seed. Never mix in the new mechanism."""
    if (
        tuple(r["init"] for r in raw["runs"]) != INITS
        or raw["cases"] != list(CASES)
        or raw["lives"] != LIVES
        or raw["steps"] != STEPS
        or raw["moving_body"] != HOLDOUT
        or tuple(raw["bodies"]) != transfer_check.BODIES
        or tuple(raw["families"]) != ring.FAMILIES
        or any(r["parameters"] != 4058 or r["updates"] != 8192 or set(r["scores"]) != set(CASES) for r in raw["runs"])
    ):
        raise ValueError("Incomplete planning check")
    failures = {}
    metrics = {}
    for case in CASES:
        runs = [record["scores"][case] for record in raw["runs"]]
        for i, run in zip(INITS, runs, strict=True):
            draws = seeds(i)
            transfer_results.validate_visits(run["trials"], draws)
            if case != "neutral":
                transfer_results.validate_goals(run["goals"], draws)
                if [t["seed"] for t in run["moving"]] != list(draws):
                    raise ValueError("Unpaired moving goal trials")
                transfer_results.validate_scores(run["moving"], ("score", "cross"))
        failures[case] = {
            k: sum(t["crashes"] for run in runs for t in run["trials"] if t["body"] == k)
            for k in transfer_check.FAILURES
        }
        bodies = {
            k: np.asarray([[t["mean"] for t in run["trials"] if t["body"] == k] for run in runs])
            for k in transfer_check.BODIES
        }
        metrics[case] = {"main": np.concatenate([bodies[n] for n in screen.BODIES], axis=1), **bodies}
        if case != "neutral":
            values = transfer_results.metrics(runs)
            m = np.asarray([[t["score"] for t in run["moving"]] for run in runs])
            x = np.asarray([[t["cross"] for t in run["moving"]] for run in runs])
            metrics[case].update(
                {k: values[k] for k in ("ring", "feedback", "reversal")}, moving=m, moving_benefit=m - x
            )
    samples = np.random.default_rng(606).integers(len(INITS), size=(20000, len(INITS)))
    comparisons = {
        case: {
            k: transfer_results.paired(metrics["immediate"][k], v, samples, inits=INITS)
            for k, v in metrics[case].items()
        }
        for case in ("scheduled", "neutral")
    }
    diffs = comparisons["scheduled"]
    averages = {case: {k: float(v.mean()) for k, v in by_case.items()} for case, by_case in metrics.items()}
    if not all(-2 <= v <= 2 for row in averages.values() for v in row.values()):
        raise ValueError("Invalid scores")
    losses = [key for key, score in diffs.items() if score["gain"] < 0 and score["negative"] >= 10]
    increased = [k for k in transfer_check.FAILURES if failures["immediate"][k] > failures["scheduled"][k]]
    promote = bool(diffs["main"]["gain"] > 0 and diffs["main"]["positive"] >= 10 and not losses and not increased)
    return {
        "fits": len(INITS),
        "labels": LABELS,
        "names": {k: NAMES[k] for k in diffs},
        "scores": averages,
        "comparisons": comparisons,
        "failures": failures,
        "decision": {"losses": losses, "increased": increased, "promote": promote},
    }


def load(path=SOURCE):
    return summarize(json.loads(path.read_text()))


def report(summary):
    lines = [
        "| Measure | Scheduled | Immediate | Gain | 95% interval | Paired wins | Fits ahead |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in summary["comparisons"]["scheduled"].items():
        a, b = [summary["scores"][case][k] for case in CASES[:2]]
        lines.append(
            f"| {NAMES[k]} | {a:+.4f} | {b:+.4f} | {row['gain']:+.4f} | "
            f"[{row['low']:+.4f}, {row['high']:+.4f}] | {row['wins']}/{row['n']} | {row['positive']}/12 |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path)
    args = parser.parse_args()
    run_study(
        args,
        [(i, args.archives) for i in INITS],
        measure,
        cases=CASES,
        lives=LIVES,
        bodies=transfer_check.BODIES,
        families=ring.FAMILIES,
        moving_body=HOLDOUT,
        steps=STEPS,
    )
    summary = load(args.output)
    print(report(summary))
    print("Failure counts", summary["failures"])
    print("Promote immediate planning", summary["decision"]["promote"])
