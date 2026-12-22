"""Replay the frozen calibration networks. Attribute costs to the final, active windows."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import context_learning
from ..attention import scale, scale_data, streams, transfer_audit
from ..data import SHAPES
from ..decisions import audit
from . import evaluate, report, study, validate

P = evaluate.Protocol("calibration", "original")
ROLES = P.PRIMARY
STATES = ("Off", "Partial", "Full")
INPUTS = ("count", "prior_std", "reward_std")
COSTS = ("cost", "endpoints", "original", "bypass")
DATA = P.source.with_name("saturation.json")
PAGE = study.FOLDER / "saturation.md"
STRIDE = 16


def classify(short, long, mix):
    """Both extremes require unanimity among the windows with positive weight."""
    if mix is None or mix == 0:
        long = short
    elif mix == 1:
        short = long
    elif not 0 < mix < 1:
        raise ValueError("Invalid mixing weight")
    if short == long == 0:
        return 0
    return 2 if short == long == 1 else 1


def windows(net, memory, past):
    """Reconstruct both possible final fractions before applying the live mixing weight."""
    sensors = memory.shape[1] - 2
    gain, _ = net._gain(past, sensors)
    factors = []
    for width in (net.history, net.window):
        part = memory[-width:]
        valid = part[part[:, -1].astype(bool)]
        base = net._features(valid[:, :-2], gain)[0]
        rewards = valid[:, -2]
        factors.append(context_learning.fraction(base, rewards, net.variant))
        if width == net.history:
            stats = (1, np.std(base), np.std(rewards))
    return factors, stats


def measure(net, memory, past, totals, costs=()):
    factors, stats = windows(net, memory, past)
    totals[classify(*factors, net.last_mix)] += (*stats, *costs)


def training(init, nets):
    counts = np.zeros((2, len(ROLES), len(STATES), len(INPUTS)))
    rows = np.arange(scale_data.PAIRS).reshape(scale_data.EPISODES, -1)[::STRIDE].ravel()
    for layout, sizes in enumerate(SHAPES):
        arrays = streams.labelled(init, layout, scale_data.EPISODES)
        packed = streams.pack(arrays, study.HISTORY, rows=rows)[0]
        for x in packed[:, :-1]:
            past, memory = x[-study.MOTION :, : sum(sizes)], x[:, sum(sizes) :]
            target = counts[int(memory[:, -1].all())]
            for k, net in enumerate(nets):
                net.adjust(memory, past)
                measure(net, memory, past, target[k])
    return counts


def driving(record, nets):
    """Repeat the audit, checking every archived number before saving the diagnostic."""
    totals = np.zeros((2, len(ROLES), len(STATES), len(INPUTS) + len(COSTS)))
    menu, endpoint = (audit.SCORES.index(k) for k in ("menu_regret", "endpoint_regret"))

    def inspect(models, owner, body, seen, actions, *args):
        shared, scores, x, r = audit.probe(models, owner, body, seen, actions, *args)
        observer = transfer_audit._restore(models[owner], seen, actions)
        memory = observer.memory[-study.HISTORY :]
        target = totals[int(memory[:, -1].all())]
        for k, role in enumerate(ROLES):
            costs = scores[k][menu], scores[k][endpoint], scores[0][menu], scores[k + len(ROLES)][menu]
            measure(models[role], memory, observer.past, target[k], costs)
        return shared, scores, x, r

    for delay, (digest, expected, scores) in zip(audit.DELAYS, record["rows"], strict=True):
        visits, common, results = [], [], []
        for seed in record["seeds"]:
            actual, _, cells = transfer_audit.visit(
                nets, audit.DRIVER, record["body"], seed, delay, inspect=inspect, checks=audit.CHECKS
            )
            visits.append(actual)
            common.append([row[0] for row in cells])
            results.append([row[1] for row in cells])
        if (
            digest != audit.fingerprint(visits)
            or not np.array_equal(expected, np.mean(common, axis=0))
            or not np.array_equal(scores, np.mean(results, axis=0))
        ):
            raise ValueError("Diagnostic changed a decision, measurement or visit")
    return totals


def collect(records):
    init = records[0]["init"]
    nets = {}
    for role in ROLES:
        nets[role], digest = evaluate.controller(P, P.folder, init, role)
        if any(record["sha256"][role] != digest for record in records):
            raise ValueError("Different calibration weights")
    trained = training(init, nets.values())
    nets.update({evaluate.BYPASS + k: evaluate.bypass(nets[k]) for k in ROLES})
    observed = sum(driving(record, nets) for record in records)
    print("Matched each observation and visit for", init, flush=True)
    return {"init": init, "training": trained.tolist(), "driving": observed.tolist()}


def settings():
    return {
        "roles": list(ROLES),
        "states": list(STATES),
        "inputs": list(INPUTS),
        "costs": list(COSTS),
        "stride": STRIDE,
        "histories": ["partial", "complete"],
    }


def validate_counts(doc, observations):
    validate._check_settings(doc, settings())
    if [r["init"] for r in doc["runs"]] != list(P.INITS):
        raise ValueError("Invalid seeds")
    tables = {}
    for label, per_seed, fields in [
        ("training", (1024, 1024), INPUTS),
        ("driving", (112, 784), INPUTS + COSTS),
    ]:
        table = np.asarray([r[label] for r in doc["runs"]], dtype=float)
        if table.shape != (len(P.INITS), 2, len(ROLES), len(STATES), len(fields)) or not np.isfinite(table).all():
            raise ValueError("Wrong saturation table")
        count = table[..., 0]
        if (
            np.any(count % 1)
            or np.any(table < 0)
            or np.any(table[..., 1:] > 2 * count[..., None])
            or np.any(count.sum(-1) != np.asarray(per_seed)[:, None])
        ):
            raise ValueError("Invalid count, scale or cost")
        if label == "driving":
            # Pair within the same complete/partial histories for every training seed.
            n = len(ROLES)
            for column, (key, index) in enumerate(
                (
                    ("menu_regret", slice(n)),
                    ("endpoint_regret", slice(n)),
                    ("menu_regret", slice(0, 1)),
                    ("menu_regret", slice(n, None)),
                ),
                len(INPUTS),
            ):
                values = observations[key][0, ..., index]
                for h, at in enumerate((slice(0, 1), slice(1, None))):
                    expected = values[:, :, :, at].mean(axis=(1, 2, 3))
                    costs = table[:, h, :, :, column].sum(-1) / per_seed[h]
                    if not np.allclose(costs, expected, rtol=0, atol=1e-14):
                        raise ValueError("Conditional costs do not recover the calibration audit")
        tables[label] = table.sum(0)
    return tables


def markdown(tables):
    lines = [
        "# When did the reward correction switch off?",
        "",
        "These counts describe the [calibration follow-up](calibration.md). All seven",
        "frozen estimators used the same live computation on sampled training",
        "histories and on real histories from the evaluation driver. These are",
        "measurements after training. The original loss used no slope multiplier.",
        "",
        "Off means calibration suppressed the varying part of the correction",
        "in every window used to rank actions. Full means the opposite. Partial",
        "includes mixtures. The prior and the mean adjustment still contribute.",
        "The last two columns average the within-history standard deviations of",
        "the prior and measured reward over up to eight recent outcomes.",
    ]
    for h, heading in [(1, "With all eighteen outcomes"), (0, "With shorter histories")]:
        lines += [
            "",
            "## " + heading,
            "",
            *report.header("Source", "Model", "Choices", "Off", "Partial", "Full", "Prior SD", "Reward SD"),
        ]
        for label, totals in tables.items():
            for k, role in enumerate(ROLES):
                counts = totals[h, k, :, 0]
                n, prior, rewards = totals[h, k, :, :3].sum(0)
                lines.append(
                    report.table(
                        label.capitalize(),
                        report.NAMES[role],
                        f"{n:,.0f}",
                        *(f"{v / n:.2%}" for v in counts),
                        f"{prior / n:.5f}",
                        f"{rewards / n:.5f}",
                    )
                )
    lines += [
        "",
        "## Where did the cost arise?",
        "",
        "All 10,752 evaluation decisions count. Each model groups them by its own",
        "state. Within each group, compare missed reward against Original on the",
        "same choices, or bypass the slope on the same weights. Endpoints gives",
        "the model measured future readings for scoring. Gap contribution is the",
        "difference from Original multiplied by the group’s share of decisions.",
        "Sum the three contributions to recover the overall gap before rounding.",
        "",
        "High costs in a group can reflect difficult choices. The groups change",
        "with the weights and cannot establish that clipping caused an error.",
        "Bypass also recomputes the window mixture without slope calibration.",
        "",
        *report.header("Model", "State", "Choices", "Cost", "Original", "Endpoints", "Bypass", "Gap contribution"),
    ]
    for role, grouped in zip(ROLES, tables["driving"].sum(0), strict=True):
        for state, row in zip(STATES, grouped, strict=True):
            n, _, _, cost, endpoint, original, bypass = row
            lines.append(
                report.table(
                    report.NAMES[role],
                    state,
                    f"{n:,.0f}",
                    *(f"{v / n:.6f}" if n else "—" for v in (cost, original, endpoint, bypass)),
                    f"{(cost - original) / grouped[:, 0].sum():+.6f}",
                )
            )
    lines += [
        "",
        "[Diagnostic design](saturation-protocol.md) · [Counts and sums per fit](data/saturation.json) · [Verified decisions](data/calibration-decisions.json)",
        "",
        report.LINKS,
        "",
    ]
    return "\n".join(lines)


def run(jobs=None, check=False):
    _, _, obs = validate.read(p=P)
    if jobs is not None:
        records = json.loads(P.audits["decisions"].read_text())["runs"]
        groups = [[r for r in records if r["init"] == i] for i in P.INITS]
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            doc = dict(**settings(), runs=list(pool.map(collect, groups)))
    else:
        doc = json.loads(DATA.read_text())
    output = markdown(validate_counts(doc, obs["decisions"][1]))
    if check:
        if doc != json.loads(DATA.read_text()) or output != PAGE.read_text():
            raise ValueError("Saturation records or tables changed")
    else:
        if jobs is not None:
            scale.save_json(DATA, doc)
        PAGE.write_text(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Recompute from the calibrated models and driver records"
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="Compare the results with the published files")
    args = parser.parse_args()
    run(args.jobs if args.collect else None, args.check)
