"""Cross-motor forecast probes and the corresponding unassisted control visits."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import archive, confidence, direction, effects, interaction, slopes, streaming
from .config import CORRECTIONS, GUIDANCE, PILOT_COUPLING

MODELS = (
    "w3072",
    "bo3072",
    *(k + "3072" for k in ("bx", "by", "bz", "ca", "cb", "cd", "ce", "cf", "cg", "ch", "ci", "cj", "ck", "cl")),
)
OWN = tuple(range(329000, 329016))
MASK = "_local"
MEMORY = {
    "w": "online",
    "bo": "later_effect",
    "cg": "joint_slope",
    "ci": "joint_own_slope",
    "cm": "motor_only",
    "cn": "history_effect",
    "co": "joint_effect",
    "cp": "history_joint_effect",
    "cq": "history_joint_slope",
    "cr": "history_joint_own_slope",
    "cs": "history_joint_crossed_slope",
    "ct": "joint_crossed_slope",
}
MEMORY_MODELS = tuple(k + "3072" for k in MEMORY)
MEMORY_COMMON = tuple(range(332000, 332016))
MEMORY_OWN = tuple(range(333000, 333016))
ORDER = {
    "w": "online",
    "bo": "later_effect",
    "bx": "amplify",
    "ce": "joint_amplify",
    "cm": "motor_only",
    "co": "joint_effect",
    "cp": "history_joint_effect",
    "cu": "history_amplify",
    "cv": "history_joint_amplify",
    "cw": "joint_order",
    "cx": "history_joint_order",
    "cy": "joint_strong",
    "cz": "history_joint_strong",
    "da": "history_joint_focus",
    "db": "history_joint_exchange",
    "dc": "order",
    "dd": "strong",
}
ORDER_MODELS = tuple(k + "3072" for k in ORDER)
ORDER_COMMON = tuple(range(334000, 334016))
ORDER_OWN = tuple(range(335000, 335016))
CORRECTION = {
    "w": "online",
    "bx": "amplify",
    "by": "slope",
    "cm": "motor_only",
    **dict(zip(("d" + k for k in "efghijklmnop"), CORRECTIONS, strict=True)),
}
CORRECTION_MODELS = tuple(k + "3072" for k in CORRECTION)
CORRECTION_COMMON = tuple(range(337000, 337016))
CORRECTION_OWN = tuple(range(338000, 338016))
# One identical, fresh set of starts for the decision about what to repeat.
# Exclude deliberate negative controls and 40 ms or uncentered targets.
SCREEN = {
    k: clock
    for k, clock in {
        "w": "online",
        "cm": "motor_only",
        "bo": "later_effect",
        "bv": "sensitive_effect",
        **dict(zip(("bx", "by", "bz", "ca", "cb"), GUIDANCE, strict=True)),
        **dict(zip(("c" + k for k in "defghijkl"), PILOT_COUPLING, strict=True)),
        **MEMORY,
        **ORDER,
        **CORRECTION,
    }.items()
    if not clock.startswith("local_") and "crossed" not in clock and "exchange" not in clock
}
SCREEN_MODELS = tuple(k + "3072" for k in SCREEN)
SCREEN_STARTS = tuple(range(339000, 339032))


def pilots(root):
    return effects.pilots(root, MODELS, interaction.STARTS, ("online", "later_effect", *GUIDANCE, *PILOT_COUPLING))


def memory_pilots(root):
    return effects.pilots(root, MEMORY_MODELS, MEMORY_COMMON, tuple(MEMORY.values()))


def order_pilots(root):
    return effects.pilots(root, ORDER_MODELS, ORDER_COMMON, tuple(ORDER.values()))


def correction_pilots(root):
    return effects.pilots(root, CORRECTION_MODELS, CORRECTION_COMMON, tuple(CORRECTION.values()))


def screen_pilots(root):
    return effects.pilots(root, SCREEN_MODELS, SCREEN_STARTS, tuple(SCREEN.values()))


def nominations(data):
    """Choose whole training recipes on development data, never actions in a controller."""
    if set(data) != set(SCREEN_MODELS):
        raise ValueError("The training screen needs every registered recipe")
    eligible = sorted(set(data) - {"w3072", "cm3072"})
    driver = max(eligible, key=lambda k: data[k]["control"])
    adequate = [k for k in eligible if data[k]["control"] >= data["cm3072"]["control"]]

    def replacement(k):
        # A weaker actor can leave more room to repair its own mistakes.
        # Use the same actor, candidates and successor policy for all readers.
        return sum(data[k]["tests"][d]["160"]["common"]["choice"]["gain"] for d in ("0", "40")) / 2

    return {
        "driver": driver,
        "reader": max(adequate or eligible, key=replacement),
        "adequate": adequate,
    }


def masked(readers):
    """Remove only the communication route during the fixed-history diagnostic."""
    return {**readers, **{k + MASK: replace(w, query="local") for k, w in readers.items() if w.query == "joint"}}


def collect(study, jobs, *, own=OWN):
    """Keep probes around the parent's command separate from checks around each learner's own command."""
    if set(own).intersection(study.seeds):
        raise ValueError("Own command probes require a second set of starts")
    data = slopes.collect(study, jobs)
    readers = study.readers()
    checks = interaction.collect(masked(readers), jobs, actor=study.names[0], starts=study.seeds)
    data.update({"cross_" + k: v for k, v in checks.items()})
    for j, (k, w) in enumerate(readers.items()):
        row = direction.collect({k: w}, jobs, actor=k, starts=own)
        data.update({f"own_{j}_{field}": v for field, v in row.items()})
    unpack(data, study, own=own)
    return data


def unpack(data, study, *, own=OWN):
    def group(prefix):
        return {k[len(prefix) :]: v for k, v in data.items() if k.startswith(prefix)}

    if set(own).intersection(study.seeds):
        raise ValueError("Own command probes require a second set of starts")
    original = {k: v for k, v in data.items() if not k.startswith(("cross_", "own_"))}
    _, small, _ = slopes.unpack(original, study)
    cross = group("cross_")
    interaction.validate(cross, tuple(masked(study.readers())), actor=study.names[0], starts=study.seeds)
    which = [streaming.MAIN.index(name) for name in interaction.BODIES]
    if not np.array_equal(cross["actual"], small["actual"][which]) or not np.array_equal(
        cross["forecast"][: len(study.names), ..., 0], np.take(small["forecast"][..., 0], which, axis=1)
    ):
        raise ValueError("Unchanged trajectories must agree across both instruments")
    relatives = {}
    for j, k in enumerate(study.names):
        row = group(f"own_{j}_")
        direction.validate(row, (k,), actor=k, starts=own)
        relatives[k] = row
    if len(original) + len(cross) + sum(map(len, relatives.values())) != len(data):
        raise ValueError("Unexpected interaction payload")
    return original, cross, relatives


def stress(data, key, lag):
    """Leave a whole body out, then separate predictions within and beyond the training duration."""
    forecasts = data["small_forecast"][key, :, lag].astype(float)
    future = data["small_trace"][:, lag].mean(-1)

    def score(keep):
        return direction.metrics(forecasts[keep], future[keep])["order"]["weighted"]

    out = {name: score(np.arange(len(streaming.MAIN)) != j) for j, name in enumerate(streaming.MAIN)}
    age = {}
    for group, mask in (("early", np.array(confidence.CHECKS) < 32), ("late", np.array(confidence.CHECKS) >= 32)):
        q = direction.metrics(forecasts[:, :, mask], future[:, :, mask])
        actual = data["trace"][key, :, lag].mean(-1)
        # Match the visit and the age of the probing policy itself for
        # estimates of its own chance of beating a random command.
        check = effects.metrics(
            data["belief"][key, :, lag][:, :, mask], data["forecast"][key, :, lag][:, :, mask], actual[:, :, mask]
        )
        age[group] = {
            "order": q["order"]["weighted"],
            "own_order": check["ordering"]["weighted"],
            "p": check["p"],
            "win": check["win"],
            "brier": check["brier"],
            "baseline": check["body_brier"],
        }
    return {"without": out, "age": age}


def examples(data):
    """First physical switch in each body and delay. Selection never looks at a model's prediction."""
    truth = data["cross_trace"][..., 1:5, :].mean(-1)
    edges = interaction._edges(truth)
    output = []
    for b, body in enumerate(data["cross_bodies"]):
        for d, lag in enumerate(data["cross_delays"]):
            events = np.argwhere(interaction._flips(edges[b, d]))
            i, t, m = events[0] if len(events) else (0, 0, 0)
            predicted = data["cross_forecast"][:, b, d, i, t, 1:5].astype(float)
            changed = data["cross_commands"][b, d, i, t, 1:5]
            # Rows ++, +-, -+, -- identify each motor index uniquely.
            ports = [int(np.flatnonzero(changed[0] != changed[q]).item()) + 1 for q in (2, 1)]
            output.append(
                {
                    "body": str(body),
                    "lag": int(lag),
                    "start": int(data["cross_starts"][i]),
                    "cycle": int(data["cross_checks"][t]),
                    "motor": ports[m],
                    "other": ports[1 - m],
                    "flipped": bool(len(events)),
                    "actual": edges[b, d, i, t, m].tolist(),
                    "predicted": dict(
                        zip(data["cross_readers"].tolist(), interaction._edges(predicted)[:, m].tolist(), strict=True)
                    ),
                }
            )
    return output


def summarize(data, study, *, own=OWN):
    original, cross, relatives = unpack(data, study, own=own)
    primary = slopes.summarize(original, study)
    corners = interaction.summary(cross, starts=study.seeds)
    for i, k in enumerate(study.names):
        primary[k].update(
            corner=corners[k],
            masked=corners.get(k + MASK),
            own=direction.summary(relatives[k], starts=own)[k],
            sensitivity={str(d): stress(original, i, j) for j, d in enumerate(archive.DELAYS)},
        )
    return primary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--history", action="store_true")
    group.add_argument("--order", action="store_true")
    group.add_argument("--correction", action="store_true")
    group.add_argument("--screen", action="store_true")
    a = p.parse_args()
    if a.screen:
        archive.output(a.out, **effects.collect(screen_pilots(a.root), a.jobs))
        raise SystemExit
    if a.correction:
        run, own = correction_pilots, CORRECTION_OWN
    elif a.order:
        run, own = order_pilots, ORDER_OWN
    elif a.history:
        run, own = memory_pilots, MEMORY_OWN
    else:
        run, own = pilots, OWN
    archive.output(a.out, **collect(run(a.root), a.jobs, own=own))
