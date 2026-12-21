"""Train the existing predictor with a few longer labels while retaining the two-step planner."""

import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import (
    balanced,
    branch_objective,
    branch_teacher,
    candidates,
    control_choice,
    control_selection,
    demo,
    file_trials,
    latency_selection,
    latency_training,
    pair_results,
    rank_training,
    reached_branches,
    replanning_audit,
    ring,
    scale_current,
    screen,
    selection,
)
from .core import train
from .data import SHAPES
from .run import arguments, run

EPISODES = 4096
LAYOUTS = tuple(range(len(SHAPES)))
ARCHIVES = screen.ROOT / "teacher"
TEACHER = replanning_audit.PRIMARY
STRENGTH = 60.0
OBJECTIVES = ("regression", "preference")
SOURCES = ("replan", "random", "shuffle")
CASES = ("base", "more", *(f"{mode}-{source}" for mode, source in product(OBJECTIVES, SOURCES)))
SOURCE = control_choice.SOURCE.with_name("branch-training.json")


def base_dataset(init, layout, n, history):
    delays = latency_training.delays(init, layout, n, "ends")
    arrays = reached_branches.labelled(init, layout, n, history, variant="future", ticks=4, delay_ticks=delays)
    return rank_training.pack_branches(*arrays, history, zero=True)


def path(archives, init, layout):
    return archives / f"examples-{init}-{layout}.npz"


def collect(init, layout, archives):
    """Match the normal dataset before sharing paired returns across methods and controls."""
    latency_selection.seeds(init)
    net = replanning_audit.load(TEACHER)
    n = EPISODES // len(LAYOUTS)
    base, mask, returns, random_returns = branch_teacher.dataset(net, init, layout, n)
    for a, b in zip(base, base_dataset(init, layout, n, net.history), strict=True):
        if not np.array_equal(a, b):
            raise ValueError("The original two-step examples changed")
    if mask.sum() != n * branch_teacher.FORKS:
        raise ValueError("Expected the same number of selected comparisons on each layout")
    target = path(archives, init, layout)
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_suffix(".npz.part")
    with part.open("wb") as stream:
        np.savez(
            stream, packed=base[0], actions=base[1], labels=base[2], mask=mask, replan=returns, random=random_returns
        )
    part.replace(target)
    return {"init": init, "layout": layout, "sha256": file_trials.fingerprint(target)}


def collect_all(jobs, archives):
    args = SimpleNamespace(jobs=jobs, output=archives / "examples.json")
    teacher = file_trials.FOLDER / file_trials.FILES[TEACHER][0]
    run(
        args,
        [(i, k, archives) for i, k in product(selection.INITS, LAYOUTS)],
        collect,
        teacher=TEACHER,
        teacher_sha256=file_trials.fingerprint(teacher),
        episodes=EPISODES,
    )


def processed(base, mask, returns, random_returns, init, layout, case):
    """Use only the contrast for regression. Preference also keeps the short contrast."""
    if case == "base":
        return base
    if case not in CASES or case == "more":
        raise ValueError("Expected a branch training case")
    mode, source = case.split("-")
    packed, actions, labels = base
    scores = labels[..., -1].mean(axis=-1)
    short = scores[:, 0] - scores[:, 1]
    measured = random_returns if source == "random" else returns
    future = (measured[..., 0] - measured[..., 1]).mean(axis=1)
    gap = (short + future) / 2
    if source == "shuffle":
        gap = shuffle(gap, mask, init, layout)
    if mode == "preference":
        return branch_objective.dataset(base, mask, gap)
    # Adjust the extra contrast from s(p-a)²/8 to s(p-g)²/8. Shift
    # the two branches equally and oppositely. The two objectives differ
    # only by a target-dependent constant, as in delayed_effect.shift_targets.
    offset = STRENGTH / (1 + STRENGTH) * (gap[mask] - short[mask]) / 2
    target = labels.copy()
    target[mask, 0, :, -1] += offset[:, None]
    target[mask, 1, :, -1] -= offset[:, None]
    return packed, actions, target


def groups(init, layout, n):
    """Family, delay and chosen fork, preserving the original example order."""
    width = len(rank_training.PREFIXES)
    delays = latency_training.delays(init, layout, n, "ends")
    positions = branch_teacher.positions(init, layout)
    for slot, block in enumerate(np.split(np.arange(n), len(ring.FAMILIES))):
        for delay, index in product((0, 2), positions[slot]):
            yield block[delays[block] == delay] * width + index


def shuffle(gap, mask, init, layout):
    """Break the connection between each history and its mixed label within matched strata."""
    rng = np.random.default_rng([init, 2773, layout])
    mixed = gap.copy()
    n = len(gap) // len(rank_training.PREFIXES)
    seen = np.zeros_like(mask)
    for rows in groups(init, layout, n):
        mixed[rows] = rng.permutation(gap[rows])
        seen[rows] = True
    if not np.array_equal(seen, mask):
        raise ValueError("Unmatched shuffling blocks")
    return mixed


def examples(archives, init, layout):
    target = path(archives, init, layout)
    with np.load(target, allow_pickle=False) as arrays:
        base = tuple(arrays[k] for k in ("packed", "actions", "labels"))
        return base, arrays["mask"], arrays["replan"], arrays["random"]


def consistency(short, draws):
    """Descriptive check only. Score each two-stream estimate on the unused stream."""
    signal = draws.mean(axis=1)
    mixed = (short + signal) / 2
    changed = (mixed > candidates.TOLERANCE) != (short > candidates.TOLERANCE)
    votes = draws > candidates.TOLERANCE
    agreed = votes.all(axis=1) | ~votes.any(axis=1)
    other = np.stack([np.delete(draws, i, axis=1).mean(axis=1) for i in range(draws.shape[1])], axis=1)
    return {
        "changed": int(changed.sum()),
        "agreed_changes": int((changed & agreed).sum()),
        "held_short": float(pair_results.regret(short[:, None], draws).mean()),
        "held_mixed": float(pair_results.regret((short[:, None] + other) / 2, draws).mean()),
        "long": float(np.abs(signal).mean()),
        "mixed": float(np.abs(mixed).mean()),
    }


def diagnostics(archives, init):
    """How often is the teaching signal different from the two-step preference?"""
    values = []
    for layout in LAYOUTS:
        base, mask, replanned, random = examples(archives, init, layout)
        label = base[2][mask, ..., -1].mean(axis=-1)
        short = label[:, 0] - label[:, 1]
        gaps = [scores[mask, :, 0] - scores[mask, :, 1] for scores in (replanned, random)]
        delays = latency_training.delays(init, layout, EPISODES // len(LAYOUTS), "ends")
        values.append(np.column_stack([np.repeat(delays, len(rank_training.PREFIXES))[mask], short, *gaps]))
    stacked = np.concatenate(values)
    rows = []
    for delay in (0, 2):
        data = stacked[stacked[:, 0] == delay, 1:]
        short = data[:, 0]
        row = {"delay": delay, "comparisons": len(short), "short": float(np.abs(short).mean())}
        row["replan"] = consistency(short, data[:, 1:4])
        row["random"] = consistency(short, data[:, 4:7])
        rows.append(row)
    return rows


def fit(init, case, archives):
    if case == "more":
        return latency_training.fit(init, "ends", ticks=4, episodes=4 * EPISODES, epochs=2)
    net = balanced.BalancedProbe(init, "motion", True)
    data = [processed(*examples(archives, init, layout), init, layout, case) for layout in LAYOUTS]
    loss = branch_objective.PreferenceLoss if case.startswith("preference-") else rank_training.RankLoss
    updates = train(loss(net, STRENGTH), data, init, epochs=8, batch=32)
    return net, updates


def measure(init, case, archives):
    draws = latency_selection.seeds(init)
    net, updates = fit(init, case, archives)
    if updates != 8192 or sum(w.size for w in net.weights) != 4058:
        raise ValueError("Training budget changed")
    target = archives / f"{case}-{init}.npz"
    demo.save(net, target)
    row = {
        "init": init,
        "case": case,
        "updates": updates,
        "parameters": 4058,
        "sha256": file_trials.fingerprint(target),
        **control_selection.assess(selection.configure(net, "p0.001"), 4, "radius-square", draws),
    }
    if case == "base":
        scale_current.verify_weights(net, init, scale_current.REFERENCE)
        scale_current.verify_default(row, json.loads(control_choice.SOURCE.read_text()))
    target.with_suffix(".json").write_text(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    print(
        case, init, *[round(float(np.mean([t["mean"] for t in row[k]])), 5) for k in ("trials", "delayed")], flush=True
    )
    return row


def settings(archives):
    records = json.loads((archives / "examples.json").read_text())
    teacher = file_trials.FOLDER / file_trials.FILES[TEACHER][0]
    if (
        records["teacher"] != TEACHER
        or records["teacher_sha256"] != file_trials.fingerprint(teacher)
        or records["episodes"] != EPISODES
        or [(r["init"], r["layout"]) for r in records["runs"]] != list(product(selection.INITS, LAYOUTS))
        or any(r["sha256"] != file_trials.fingerprint(path(archives, r["init"], r["layout"])) for r in records["runs"])
    ):
        raise ValueError("Incomplete or changed training examples")
    return {
        "cases": CASES,
        "inits": selection.INITS,
        "bodies": screen.BODIES,
        "families": ring.FAMILIES,
        "lives": selection.LIVES,
        "horizon": branch_teacher.HORIZON,
        "streams": branch_teacher.STREAMS,
        "forks": branch_teacher.FORKS,
        "temperature": branch_objective.TEMPERATURE,
        "strength": STRENGTH,
        "examples": records,
        "diagnostics": [diagnostics(archives, i) for i in selection.INITS],
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=ARCHIVES)
    parser.add_argument("--reuse-examples", action="store_true", help="Reuse the verified rollouts in --archives")
    args = parser.parse_args()
    if not args.reuse_examples:
        collect_all(args.jobs, args.archives)
    run(args, [(i, k, args.archives) for k, i in product(CASES, selection.INITS)], measure, **settings(args.archives))
