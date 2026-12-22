"""Exploratory paired-goal training. The scorer, controller and deployment data are unchanged."""

import argparse
import hashlib
import json
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from ..data import SHAPES
from . import archive, generate, notes, relative, scenes, scoring, spec, twins

FITS = (986, 987)
STREAM = 10046
REPORTS = (1, 2, 3, 4, 6, 8, 12, 16)
CASES = ("standard", "batched", "twins", "contrast")
ALL = ("prior", "original", *CASES)
RANK = "relative-regret"
INPUTS = ("history", "menu", "rewards")
CACHE = spec.CACHE / "paired-training"
SOURCE = spec.FOLDER / "data/paired-training.json.gz"
PAGE = spec.FOLDER / "paired-training.md"
MARKER = "## Measured outcomes"


def ordinary(net, init, split, device):
    """Existing development streams, without writing into the shared generator cache."""
    import torch

    if split not in ("train", "dev"):
        raise ValueError("Use only generated development streams")
    with torch.inference_mode():
        blocks = [
            b
            for i, j in product(range(len(SHAPES)), range(len(worlds.FAMILIES)))
            for b in generate.menus(net, init, split, i, j, device)
        ]
    return {k: np.concatenate([b[k] for b in blocks]) for k in (*INPUTS, "kind", "step", "event")}


def paired(net, init, layout, slot, device, *, count=64):
    """Every pair shares actions and movements. Only the reported reward can distinguish them."""
    import torch

    from .batched import BatchAgent

    if count < 2 or count % 2:
        raise ValueError("An even number of pairs is required")
    rng = np.random.default_rng([init, STREAM, layout, slot])
    bank = scenes.Scene(rng, 8 * count, layout, worlds.FAMILIES[slot])
    selected = np.flatnonzero(bank.kind == "outlier")
    scene = bank.fork((selected[:, None] + [0, 1]).ravel())
    if not np.array_equal(scene.kind, np.tile(twins.DRIVERS, count)):
        raise ValueError("Wrong goals in training pair")
    twins._same(scene.event, scene.goal, scene.body._delay)
    drivers = 2 * np.arange(count) + rng.permutation(count) % 2
    event = scene.event[::2]
    first = np.zeros(count, dtype=int)
    rows = np.arange(2 * count)
    shape = (count, len(REPORTS), 2)
    h = np.full((*shape, spec.PAST, len(spec.FIELDS)), np.nan)
    m = np.full((*shape, spec.WIDTH, len(spec.COLUMNS)), np.nan)
    y = np.full((*shape, spec.WIDTH), np.nan)
    body = scene.body
    with torch.inference_mode():
        agent = BatchAgent(net, body.observation, body.motors, device)
        for t in range(int(event.max()) + REPORTS[-1] + 1):
            twins._physical(body)
            options = scenes.proposals(rng, 2 * count, body.motors, t)
            menu = agent.forecast(options)
            live = scoring.choose(menu, scoring.endpoints(menu)[1])
            pick = np.repeat(live[drivers], 2)
            action = options[rows, pick]
            twins._same(options, action, menu[..., :3])
            twins._same(agent.history, menu, live, where=first == 0)
            age = t - event
            group = np.flatnonzero(np.isin(age, REPORTS))
            if len(group):
                query = (2 * group[:, None] + [0, 1]).ravel()
                pos = np.searchsorted(REPORTS, age[group])
                h[group, pos] = agent.history[query].reshape(len(group), 2, *h.shape[-2:])
                m[group, pos] = menu[query].reshape(len(group), 2, *m.shape[-2:])
                reward, reading, report, true = generate.branch(scene.fork(query), options[query])
                twins._same(reading)
                y[group, pos] = reward.reshape(len(group), 2, spec.WIDTH)
            obs, feedback, actual = scene.step(action)
            twins._physical(body)
            twins._same(obs)
            twins._same(feedback, where=age <= 0)
            if len(group):
                for observed, branch in ((obs, reading), (feedback, report), (actual, true)):
                    if not np.array_equal(observed[query], branch[np.arange(len(query)), pick[query]]):
                        raise ValueError("The chosen command did not reproduce its private outcome")
            different = feedback[::2] != feedback[1::2]
            first = np.where((first == 0) & different, age + 1, first)
            agent.observe(pick, obs, feedback)
    if np.any((first == 1) | (first < 0)) or not all(np.isfinite(a).all() for a in (h, m, y)):
        raise ValueError("Invalid training evidence")
    return {"history": h, "menu": m, "rewards": y, "first": first, "driver": drivers % 2}


def compose(base, blocks):
    """Select the same ordinary half in every layout, family and time cell."""
    n = len(base["menu"])
    block = generate.SPLITS["train"][0]
    if n != 32768 or len(blocks) != len(SHAPES) * len(worlds.FAMILIES):
        raise ValueError("Training budget changed")
    common = np.arange(n).reshape(-1, block)[:, : block // 2].ravel()
    positions = np.r_[common, common + block // 2]
    ordinary_rows = {k: base[k][positions] for k in INPUTS}
    mixed = {}
    for key in INPUTS:
        matched = np.concatenate([b[key] for b in blocks]).reshape(n // 2, *base[key].shape[1:])
        mixed[key] = np.concatenate([base[key][common], matched])
    return ordinary_rows, mixed


def schedule(seed, n):
    """Half the minibatch contains independently shuffled rows. Keep the other half in pairs."""
    if n < relative.BATCH or n % relative.BATCH or relative.BATCH % 4:
        raise ValueError("Expected complete mixed batches")
    half = relative.BATCH // 2
    rng = np.random.default_rng(seed)
    for _ in range(relative.EPOCHS):
        single = rng.permutation(n // 2).reshape(-1, half)
        groups = n // 2 + 2 * rng.permutation(n // 4)
        paired_rows = (groups[:, None] + [0, 1]).reshape(-1, half)
        yield np.concatenate((single, paired_rows), axis=1)


def contrast_loss(torch, predicted, measured, prior, live, valid):
    """Regret on the contrast, centered at a tied prediction without altering its gradient."""
    delta = predicted[::2] - predicted[1::2]
    target = measured[::2] - measured[1::2]
    # The existing loss computes the RMS across both of its forecast inputs.
    # Pool each twin's frozen forecast pair, preserving that unit for the contrast.
    rms = ((prior.square() + live.square()) / 2).sqrt()
    terms = (target, rms[::2], rms[1::2], valid[::2])
    return relative._loss(torch, RANK, delta, *terms) - relative._loss(torch, RANK, torch.zeros_like(delta), *terms)


def objective(torch, predictions, rewards, p, q, mask, *, contrast):
    if not contrast:
        return relative._loss(torch, RANK, predictions, rewards, p, q, mask)
    mid = len(predictions) // 2
    inputs = (predictions, rewards, p, q, mask)
    ordinary = relative._loss(torch, RANK, *(x[:mid] for x in inputs))
    paired_inputs = tuple(x[mid:] for x in inputs)
    standard = relative._loss(torch, RANK, *paired_inputs)
    return 0.5 * ordinary + 0.25 * standard + 0.25 * contrast_loss(torch, *paired_inputs)


def fit(case, history, menu, rewards, *, seed, device="cpu"):
    """Match the standard trainer, changing only the batch order and the optional paired loss."""
    if case not in CASES:
        raise ValueError("Unknown training treatment")
    if case == "standard":
        return relative.fit(RANK, history, menu, rewards, seed=seed, device=device)
    context, local, prior, live, valid = relative._inputs(history, menu)
    if rewards.shape != valid.shape or not len(context) or len(context) % relative.BATCH:
        raise ValueError("Expected complete batches and one target per command")
    if case in ("twins", "contrast"):
        half = len(context) // 2
        twins._same(menu[half:, :, :3], history[half:, :, [0, 2, 4, 6, 7]])
    target = np.where(valid, rewards, 0)
    if not all(np.isfinite(x).all() for x in (context, local, prior, live, valid, target)):
        raise ValueError("Nonfinite training inputs")
    import torch

    mean = context.mean(0)
    scale = np.maximum(context.std(0), relative.EPS)
    context = (context - mean) / scale

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    data = [tensor(x) for x in (context, local, prior, live, valid, target)]
    weights = {k: tensor(v).requires_grad_() for k, v in relative._init(seed, context.shape[1]).items()}
    optimizer = torch.optim.Adam(weights.values(), lr=relative.RATE)
    for order in schedule(seed, len(context)):
        for rows in torch.as_tensor(order, device=device).unbind():
            batch, actions, p, q, mask, y = (v.index_select(0, rows) for v in data)
            fraction, term = relative._parts(RANK, weights, batch, actions, p, q, mask, torch)
            predicted = p + fraction * (q - p) + term
            loss = objective(torch, predicted, y, p, q, mask, contrast=case == "contrast")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    learned = {k: v.detach().cpu().numpy().astype(float) for k, v in weights.items()}
    if not all(np.isfinite(x).all() for x in learned.values()):
        raise ValueError("Nonfinite relative score weights")
    return {**learned, "mean": mean, "scale": scale}


def train(init, device):
    if init not in FITS:
        raise ValueError("Use only the two registered development seeds")
    CACHE.mkdir(parents=True, exist_ok=True)
    net, digest = spec.base(init)
    base = ordinary(net, init, "train", device)
    cells = product(range(len(SHAPES)), range(len(worlds.FAMILIES)))
    blocks = [paired(net, init, i, j, device) for i, j in cells]
    grouped, mixed = compose(base, blocks)
    data = dict(zip(CASES, (base, grouped, mixed, mixed), strict=True))
    identity = {k: generate.digest({key: v[key] for key in INPUTS}) for k, v in data.items()}
    report = {
        "init": init,
        "base": digest,
        "device": device,
        "inputs": identity,
        "schedule": generate.digest({"index": np.stack(list(schedule(init, len(base["menu"]))))}),
        "pairs": [generate.digest(block) for block in blocks],
        "evidence_at_two": sum(int((block["first"] == 2).sum()) for block in blocks),
        "weights": {},
        "seconds": {},
    }
    for case in CASES:
        args = [data[case][k] for k in INPUTS]
        start = perf_counter()
        params = fit(case, *args, seed=init, device=device)
        report["seconds"][case] = perf_counter() - start
        report["weights"][case] = generate.digest(params)
        if sum(v.size for k, v in params.items() if k not in ("mean", "scale")) != 801:
            raise ValueError("Different deployment model size")
        np.savez(CACHE / f"{init}-{case}.npz", **params)
        print(init, case, round(report["seconds"][case], 3), report["weights"][case], flush=True)
    archive.save_json(CACHE / f"{init}-training.json.gz", report)
    return report


EXTRA = ("outlier_D", "reversal_D", "swap_outlier", "swap_reversal", "swap_outlier_D", "swap_reversal_D")
FIELDS = (*twins.FIELDS, *EXTRA)


def paired_metrics(menu, rewards, index, swap):
    """Preserve both directional terms of D along with the two per-goal costs."""
    summary = twins.metrics(menu, rewards, index, swap)
    top = np.where(menu[..., 0] > 0, rewards, -np.inf).max(-1)

    def payoffs(k):
        return np.take_along_axis(rewards, k[..., None], axis=-1)[..., 0]

    own = payoffs(index)
    switched = payoffs(swap)
    return np.concatenate(
        (summary, own - payoffs(index[..., ::-1]), top - switched, switched - payoffs(swap[..., ::-1])), axis=-1
    )


def development(tape, rules):
    """Ordinary cost on all development rows and by generated condition."""
    menu = tape["menu"]
    selected = {k: v.index(tape["history"], menu) for k, v in rules.items()}
    y = tape["rewards"]
    best = np.where(menu[..., 0] > 0, y, -np.inf).max(1)
    groups = [tape["kind"] == k for k in scenes.NAMES]
    cost = best - y[np.arange(len(y)), np.stack(list(selected.values()))]
    return {
        "tape": generate.digest(tape),
        "choices": generate.digest(selected),
        "n": [int(mask.sum()) for mask in groups],
        "cost": np.stack([cost[:, mask].mean(axis=1) for mask in groups], axis=1).tolist(),
    }


def cable(tape, rules):
    twins.validate(tape)
    for x in tape.values():
        x.setflags(write=False)
    h, m, y = (tape[k] for k in INPUTS)
    unknown = (tape["first"][..., None] == 0) | (np.asarray(twins.REPORTS) < tape["first"][..., None])
    actions = {case: twins.select(rule, h, m) for case, rule in rules.items()}
    blocks = []
    for case, (a, swap) in actions.items():
        if any(np.any(k[unknown][:, 0] != k[unknown][:, 1]) for k in (a, swap)):
            raise ValueError("A controller inferred the change before its first evidence")
        v = paired_metrics(m, y, a, swap)
        if np.any(v[:, :, 0, 1]) or (case == "prior" and np.any(v[..., 1])):
            raise ValueError("A controller inferred the hidden goal")
        blocks.append(v.reshape(2, -1, 2, len(twins.REPORTS), len(FIELDS)).mean(1))
    return np.stack(blocks), {
        "tape": generate.digest(tape),
        "draws": tape["draws"].tobytes().hex(),
        "choices": generate.digest({k: np.stack(v) for k, v in actions.items()}),
        "evidence_at_two": int((tape["first"][:, 0] == 2).sum()),
    }


def evaluate(report):
    """All four variants use exactly the same pre-existing inference code."""
    init = report["init"]
    if init not in FITS:
        raise ValueError("Wrong pilot seed")
    net, base = spec.base(init)
    if base != report["base"]:
        raise ValueError("The original model changed")
    rules = {case: scoring.Rule(case, {}) for case in ("prior", "original")}
    for case in CASES:
        weights = archive.arrays(CACHE / f"{init}-{case}.npz")
        if generate.digest(weights) != report["weights"][case]:
            raise ValueError("The learned weights changed")
        rules[case] = scoring.Rule(RANK, weights)
    dev = development(ordinary(net, init, "dev", report["device"]), rules)
    measurements, runs = [], []
    for layout in range(len(scenes.STRESS)):
        tape = twins.collect(net, init, layout, report["device"])
        values, info = cable(tape, rules)
        measurements.append(values)
        runs.append(info)
    block = np.stack(measurements, axis=1)
    return {
        "training": report,
        "dev": dev,
        "cable": runs,
        "values": block.tolist(),
        "sha256": generate.digest({"values": block}),
    }


def protocol():
    return {
        "version": 1,
        "fits": list(FITS),
        "cases": list(ALL),
        "rank": RANK,
        "pair_stream": STREAM,
        "paired_reports": list(REPORTS),
        "paired_per_cell": 64,
        "training": 32768,
        "ordinary_per_mixed_batch": relative.BATCH // 2,
        "dev": 8192,
        "batch": relative.BATCH,
        "passes": relative.EPOCHS,
        "rate": relative.RATE,
        "generators": {k: list(generate.SPLITS[k]) for k in ("train", "dev")},
        "training_layouts": [list(x) for x in SHAPES],
        "training_families": list(worlds.FAMILIES),
        "dev_kinds": list(scenes.NAMES),
        "hidden": relative.WIDTH,
        "trainable": 801,
        "cable_stream": twins.STREAM,
        "layouts": [list(x) for x in scenes.STRESS],
        "delays": list(twins.DELAYS),
        "drivers": list(twins.DRIVERS),
        "reports": list(twins.REPORTS),
        "per_delay_parity": twins.PER_CELL,
        "axes": ["case", "layout", "delay", "driver", "report", "field"],
        "fields": list(FIELDS),
    }


def validate_cable(x):
    """Check all paired aggregates before reducing layouts, timings or reports."""
    shape = (len(ALL), len(scenes.STRESS), len(twins.DELAYS), 2, len(twins.REPORTS), len(FIELDS))
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Invalid cable measurement shape or nonfinite values")
    m = {key: x[..., i] for i, key in enumerate(FIELDS)}
    if np.any(m["ceiling"] != m["ceiling"][0]) or (m["ceiling"] < 0).any() or (m["ceiling"] > 2).any():
        raise ValueError("Different or infeasible opportunity bound")
    for mode in ("", "swap_"):
        for field in ("cost", "outlier", "reversal"):
            c = m[mode + field]
            if (c < 0).any() or (c > 2).any():
                raise ValueError("Infeasible missed reward")
        for field in ("D", "cost"):
            suffix = "_D" if field == "D" else ""
            implied = (m[mode + "outlier" + suffix] + m[mode + "reversal" + suffix]) / 2
            if not np.allclose(m[mode + field], implied, rtol=0, atol=1e-14):
                raise ValueError("Inconsistent aggregate and individual twin values")
        if np.any(np.abs(m[mode + "D"]) > m["ceiling"] + 1e-14):
            raise ValueError("D exceeds the available difference in rewards")
        for field in ("D", "outlier_D", "reversal_D"):
            gain = m[mode + field]
            if gain[..., 0].any() or gain[0].any() or (np.abs(gain) > 2).any():
                raise ValueError("Impossible benefit before evidence or for the prior")
    for key in ("cost", "outlier", "reversal", "D", "outlier_D", "reversal_D"):
        delta = m[key] - m["swap_" + key]
        if delta[:2].any() or delta[..., 0].any():
            raise ValueError("An irrelevant history swap changed a value")
    for k in ("different", "swap_changes"):
        r = m[k]
        if (r < 0).any() or (r > 1).any() or r[..., 0].any() or r[0].any():
            raise ValueError("Impossible choice rate")
    if m["swap_changes"][1].any():
        raise ValueError("Original used the extra history")


def checked(data):
    """Rebuild the diagnostic using only the recorded cells and published source identities."""
    if data["protocol"] != protocol():
        raise ValueError("Pilot settings differ")
    record = json.loads((spec.FOLDER.parent / "round-9/data/replication.json").read_text())
    bases = {r["init"]: r["sha256"] for r in record["training"] if r["role"] == "original"}
    development_rows, cable_rows = [], []
    for init, row in zip(FITS, data["runs"], strict=True):
        train_record, dev = row["training"], row["dev"]
        if (train_record["init"], train_record["base"]) != (init, bases[init]):
            raise ValueError("Wrong Original weights or seed")
        if train_record["schedule"] != generate.digest({"index": np.stack(list(schedule(init, 32768)))}):
            raise ValueError("Mixed training schedule changed")
        if (
            any(tuple(train_record[k]) != CASES for k in ("inputs", "weights", "seconds"))
            or len(train_record["pairs"]) != 16
            or not 0 <= train_record["evidence_at_two"] <= 1024
            or len(row["cable"]) != 2
            or train_record["device"] not in ("cpu", "cuda")
            or not all(0 < s < np.inf for s in train_record["seconds"].values())
        ):
            raise ValueError("Missing or invalid treatment metadata")
        ids = train_record["inputs"]
        if ids["twins"] != ids["contrast"] or len(set(ids.values())) != 3:
            raise ValueError("Mismatched paired training data")
        for layout in row["cable"]:
            if not 0 <= layout["evidence_at_two"] <= twins.PER_CELL * 4:
                raise ValueError("Incorrect evidence count")
        hashes = [
            *train_record["pairs"],
            *ids.values(),
            *train_record["weights"].values(),
            dev["tape"],
            dev["choices"],
            *(cell[k] for cell in row["cable"] for k in ("choices", "tape", "draws")),
        ]
        if any(len(bytes.fromhex(value)) != 32 for value in hashes):
            raise ValueError("Invalid input or model fingerprint")
        n, costs = np.asarray(dev["n"]), np.asarray(dev["cost"])
        target = np.concatenate(scenes.PAIRS)
        if (
            not np.array_equal(n, [int((target == k).sum()) * 512 for k in scenes.NAMES])
            or costs.shape != (len(ALL), len(n))
            or not np.isfinite(costs).all()
            or (costs < 0).any()
            or (costs > 2).any()
        ):
            raise ValueError("Unexpected ordinary development costs or counts")
        overall = np.average(costs, axis=1, weights=n)
        development_rows.append(np.column_stack((overall, costs)))
        x = np.asarray(row["values"])
        validate_cable(x)
        if generate.digest({"values": x}) != row["sha256"]:
            raise ValueError("Changed measurements")
        cable_rows.append(x.mean((1, 2, 3)))
    return np.stack(development_rows), np.stack(cable_rows)


def label(case):
    return "Live" if case == "original" else case.title()


def units(x):
    return f"{1000 * x:.3f}"


def overview(dev, curve):
    rows = []
    late = curve[:, 1:].mean(1)
    for case, d, x in zip(ALL, dev, late, strict=True):
        values = [d[0], x[0], x[1], x[2], x[3], x[5], x[6], x[5] - x[0], x[0] + x[1] / 2]
        rows.append([label(case), *map(units, values)])
    return notes.table(
        [
            "Method",
            "Ordinary",
            "Cable",
            "D",
            "A cost",
            "B cost",
            "Swap cost",
            "Swap D",
            "History gain",
            "Random assignment",
        ],
        rows,
    )


def progression(curve, goal=None):
    if goal is None:
        columns = ["Cost", "D", "Swap cost", "Swap D", "Different commands", "Changed on swap"]
        fields = ("cost", "D", "swap_cost", "swap_D")
    else:
        columns = ["Cost", "D term", "Swap cost", "Swap D term"]
        fields = (goal, goal + "_D", "swap_" + goal, "swap_" + goal + "_D")
    rows = []
    for j, report in enumerate(twins.REPORTS):
        for case, values in zip(ALL, curve[:, j], strict=True):
            cells = [units(values[FIELDS.index(k)]) for k in fields]
            if goal is None:
                cells.extend([f"{values[4]:.1%}", f"{values[7]:.1%}"])
            rows.append([report, label(case), *cells])
    return notes.table(["Reports", "Method", *columns], rows, left=2)


def tabulate(data):
    dev, curves = checked(data)
    levels = curves[:, :, 1:].mean(axis=2)
    comparisons = []
    for source, target in (("standard", "batched"), ("batched", "twins"), ("twins", "contrast")):
        i, j = ALL.index(source), ALL.index(target)
        for k, init in enumerate(FITS):
            change = levels[k, j] - levels[k, i]
            delta = [dev[k, j, 0] - dev[k, i, 0], *change[:4], change[5] - change[0]]
            comparisons.append([f"{label(target)} − {label(source)}", init, *(f"{v * 1000:+.3f}" for v in delta)])
    evidence = sum(r["evidence_at_two"] for row in data["runs"] for r in row["cable"])
    early = sum(row["training"]["evidence_at_two"] for row in data["runs"])
    pieces = [
        MARKER,
        (
            "**Reward figures are in thousandths.** A cost of 34 means 0.034 missed reward per choice. "
            "Cable averages the decisions at reports 2, 3, 4, 8, 16 and 24. Ordinary averages all 8,192 "
            "development decisions per fit. Live always uses the corrected forecast. Prior omits the correction."
        ),
        (
            "A is the single false reward. B is a genuine reversal. Swap exchanges only the extra histories. "
            "History gain is swap cost minus matched cable cost. Random assignment is cable cost plus "
            "D/2, the expected cost of randomly exchanging the two already chosen commands half the time. "
            "This separates their general usefulness from assigning them to the correct goal."
        ),
        overview(dev.mean(0), curves.mean(0)),
        "### What changed at each step?",
        (
            "Each row subtracts the named control from the treatment. Negative cost changes are improvements. "
            "Positive D changes favor correct assignment. A larger history gain can also arise from a deterioration "
            "when the history is exchanged."
        ),
        notes.table(
            ["Difference", "Fit", "Δ ordinary", "Δ cable", "Δ D", "Δ A cost", "Δ B cost", "Δ history gain"],
            comparisons,
            left=2,
        ),
        "### By completed report, pooled over both fits",
        (
            f"The second report distinguished {early:,} of 2,048 training pairs and {evidence:,} of 512 "
            "held-out physical pairs. Each held-out checkpoint includes 1,024 paired choices counting the two "
            "driver paths. Those paths can coincide. The first report gave identical choices, as required. "
            "The different-command rate compares twins. The swap rate counts individual decisions affected by "
            "exchanging the additional histories."
        ),
        progression(curves.mean(0)),
        "### By training fit and goal",
        (
            "For each goal the D term is the true reward of the command chosen in that world minus the reward "
            "of the command chosen in the other world, measured in the first world. Average A and B to obtain D. "
            "The first report marks the event itself. No hidden event flag enters the model."
        ),
    ]
    for j, init in enumerate(FITS):
        pieces += [f"#### Fit {init}", overview(dev[j], curves[j])]
        for goal, name in ((None, "Paired outcomes"), ("outlier", "A · False reward"), ("reversal", "B · Reversal")):
            pieces += [
                f"<details>\n<summary>{name} · Fit {init} by report</summary>",
                progression(curves[j], goal),
                "</details>",
            ]
    pieces += [
        "### Ordinary development costs",
        (
            "All original checkpoints are included, including those before the event. The visitor can drive "
            "the two episodes differently in this split. No extra history was exchanged here."
        ),
        notes.table(
            ["Fit", "Condition", "Rows", *(label(k) for k in ALL)],
            [
                [init, name, data["runs"][i]["dev"]["n"][j], *map(units, dev[i, :, j + 1])]
                for i, init in enumerate(FITS)
                for j, name in enumerate(scenes.NAMES)
            ],
            left=2,
        ),
        "### Training time",
        (
            "Seconds for each fit, including input preparation inside the trainer and transfer of learned weights "
            "back to the CPU. Generation and evaluation are excluded. The first treatment can pay library startup "
            "costs. These are elapsed times on a shared machine."
        ),
        notes.table(
            ["Fit", "Device", *(label(k) for k in CASES)],
            [
                [r["training"]["init"], r["training"]["device"], *(f"{r['training']['seconds'][c]:.3f}" for c in CASES)]
                for r in data["runs"]
            ],
            left=2,
        ),
        f"Evidence SHA-256 over compact JSON is `{hashlib.sha256(archive.encode(data)).hexdigest()}`.",
    ]
    return notes.page(*pieces)


def rerun(device):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    records = [train(init, device) for init in FITS]
    return {"protocol": protocol(), "runs": [evaluate(r) for r in records]}


def comparable(doc):
    return {
        "protocol": doc["protocol"],
        "runs": [{**r, "training": {k: v for k, v in r["training"].items() if k != "seconds"}} for r in doc["runs"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Fit all treatments then evaluate them in the local cache")
    mode.add_argument("--publish", action="store_true", help="Install the measured aggregate cells and rebuild tables")
    mode.add_argument("--check", action="store_true", help="Recompute all tables from the portable cells")
    mode.add_argument("--compare", action="store_true", help="Compare a fresh run against the published evidence")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    file = CACHE / "pilot.json.gz"
    if args.run:
        data = rerun(args.device)
        checked(data)
        archive.save_json(file, data)
        print("Saved", file)
        return
    if args.compare:
        one, two = archive.read_json(file), archive.read_json(SOURCE)
        for data in (one, two):
            checked(data)
        if comparable(one) != comparable(two):
            raise ValueError("The pilot differs beyond elapsed times")
        print("All recorded data, weights, choices and results matched")
        return
    data = archive.read_json(file if args.publish else SOURCE)
    page = PAGE.read_text()
    content = page.partition(MARKER)[0].rstrip() + "\n\n" + tabulate(data)
    if args.publish:
        archive.save_json(SOURCE, data)
        PAGE.write_text(content)
    elif content != page:
        raise ValueError("Pilot tables differ from the recorded measurements")
    else:
        print("Verified 8 post-training fits, 2 development sets and 2 cable layouts per seed")


if __name__ == "__main__":
    main()
