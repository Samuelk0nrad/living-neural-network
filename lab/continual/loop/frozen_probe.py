"""Refit the single sensor row on frozen physics, goal and online checkpoints."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, cohort, pretrain_probe, screen_archive
from lab.continual.loop import pretrain_scale as study

ROOT = cohort.FOLDER / "local-study" / "frozen"
FITS = (1240, 1241, 1242)
BATCH, HISTORY, STEPS = 48, 16, 24
SHAPES = screen_archive.SHAPES
LAYOUT = [
    {"family": family, "sensors": sensors, "motors": motors}
    for family, sensors, motors in (("base", 6, 2), ("mechanism", 8, 3), ("arm", 8, 4), ("thrust", 12, 4))
]
TESTS = ("iid", "layout", "hold")
METHODS = ("untouched", "scalar", "probe", "shifted_train")
CONTROLS = ("untouched_permuted", "probe_permuted", "shifted_test")


def plan(fit):
    first = 2384000 + 10 * FITS.index(fit)
    return {
        "train": {"shapes": SHAPES, "pattern": "white", "seeds": [first, first + 1, first + 2]},
        "iid": {"shapes": SHAPES, "pattern": "white", "seeds": [first + 3, first + 4]},
        "layout": {"shapes": LAYOUT, "pattern": "white", "seeds": [first + 5]},
        "hold": {"shapes": SHAPES, "pattern": "hold", "seeds": [first + 6]},
    }


def samples(net, env, pattern, permute):
    """Measure private query features and original forecasts before observing the branch outcomes."""
    import torch

    from lab.continual.loop import pulse, pulse_eval

    actions = pulse.signals(env.commands, pattern)
    world, h, x, r, noise, price = pulse_eval._history(net, env, actions, HISTORY)
    g, (b, m) = net.groups, env.u.shape
    packet = tuple(pulse_eval._input(net, a) for a in (x, r, noise, price))
    commands = [u.expand_as(env.u) for u in pulse_eval.AMPLITUDE * torch.eye(m, dtype=x.dtype)]

    def query(state):
        features, original = [], []

        def capture(_, inputs, outputs):
            y = outputs[0].unflatten(0, (g, 2, b))
            pair = y.double().mean(-2)
            features.append((pair[:, 0] - pair[:, 1]) / 5)

        handle = net.register_forward_hook(capture)
        try:
            for cmd in commands:
                a = pulse_eval._input(net, cmd)
                high, low = pulse.shared_queries(net, state, *packet, a, -a, None)
                original.append((high[0] - low[0]).unflatten(0, (g, b)) / 5)
        finally:
            handle.remove()
        z = torch.stack(features, 2).flatten(1, 3)
        p = torch.stack(original, 2).flatten(1).double()
        # The bias cancels in the signed difference. The ordinary sensor row must recover each forecast.
        reconstructed = (z @ net.read_weight[:, 1, :, None].double()).squeeze(-1)
        err = (p - reconstructed).abs().max().item()
        if len(features) != m or not err < 2e-6:
            raise ValueError("The captured states do not reproduce the single sensor query")
        return z, p, err

    z, p, err = query(h)
    control = query(h.unflatten(0, (g, b)).roll(1, 1).flatten(0, 1)) if permute else None
    effects = []
    for cmd in commands:
        high, _ = pulse.consequence(env, world, cmd, HISTORY, 1)
        low, _ = pulse.consequence(env, world, -cmd, HISTORY, 1)
        effects.append(high - low)
    return z, p, torch.stack(effects, 1).double(), control, err


def draw(net, panel, fit, digests):
    import torch

    from lab.continual.loop import pulse

    block = plan(fit)[panel]
    for seed in block["seeds"]:
        torch.random.default_generator.manual_seed(seed)
        worlds = [pulse.generate(pulse.Shape(**s), BATCH, STEPS, "cpu") for s in block["shapes"]]
        for shape, env in zip(block["shapes"], worlds, strict=True):
            z, p, y, control, err = samples(net, env, block["pattern"], panel == "iid")
            family = shape["family"]
            digest = hashlib.sha256(y.numpy().tobytes()).hexdigest()
            if digests.setdefault(f"{seed}-{family}", digest) != digest:
                raise ValueError("Different simulated targets for matched checkpoints")
            yield family, z, p, y, control, err


def train_row(net, fit, digests):
    """Pool scalar responses across all training families, motors, sensors and lives in one solve."""
    import torch

    g, w = net.groups, net.width
    gram = torch.zeros(g, w, w, dtype=torch.float64)
    rhs = torch.zeros(g, w, 2, dtype=torch.float64)
    pp = torch.zeros(g, dtype=torch.float64)
    py = torch.zeros_like(pp)
    count, maxerr = 0, 0
    for _, z, p, y, _, err in draw(net, "train", fit, digests):
        labels = torch.stack((y.flatten(), y.roll(1, 0).flatten()), -1)
        gram += z.mT @ z
        rhs += z.mT @ labels
        pp += p.square().sum(-1)
        py += p @ labels[:, 0]
        count += y.numel()
        maxerr = max(maxerr, err)
    eig = torch.linalg.eigvalsh(gram)
    condition = (eig[:, -1] / eig[:, 0]).sqrt()
    if not (eig[:, 0] > 0).all() or not (condition < 1e6).all():
        raise ValueError("Ill-conditioned sensor readout fit")
    rows = torch.linalg.solve(gram, rhs)
    torch.testing.assert_close(gram @ rows, rhs, rtol=1e-8, atol=1e-10)
    scales = py / pp
    return (
        rows,
        scales,
        {
            "count": count,
            "condition": condition.tolist(),
            "scale": scales.tolist(),
            "max_error": maxerr,
            "fitted_rows": rows.mT.tolist(),
        },
    )


def evaluate(net, panel, fit, digests, rows, scales):
    import torch

    from lab.continual.loop import pulse_eval

    buckets, maxerr = {}, 0
    for family, z, p, y, control, err in draw(net, panel, fit, digests):
        maxerr = max(maxerr, err)
        fitted = z @ rows
        pred = {
            "untouched": p,
            "scalar": p * scales[:, None],
            "probe": fitted[:, :, 0],
            "shifted_train": fitted[:, :, 1],
        }
        if control is not None:
            zp, pp, ep = control
            maxerr = max(maxerr, ep)
            pred.update(
                untouched_permuted=pp,
                probe_permuted=(zp @ rows)[:, :, 0],
                shifted_test=fitted[:, :, 0].unflatten(1, (BATCH, -1)).roll(1, 1).flatten(1),
            )
        totals = pulse_eval._totals(torch.stack(list(pred.values()), 1), y)
        if not torch.isfinite(totals).all():
            raise ValueError("Nonfinite sensor forecast")
        for group in (family, "pooled"):
            buckets.setdefault(group, torch.zeros_like(totals)).add_(totals)
    report = {}
    for family, total in buckets.items():
        report[family] = {}
        for case, group in zip(study.CASES, total.tolist(), strict=True):
            report[family][case] = {name: pulse_eval._scores(data) for name, data in zip(pred, group, strict=True)}
    return {"max_error": maxerr, "scores": report}


def measure(fit):
    import torch

    from lab.continual.loop import pulse_eval

    digests, reports = {}, {}
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        for stage in study.STAGES:
            net, sources = pretrain_probe.load_pair(fit, stage)
            net.requires_grad_(False)
            frozen = [p.clone() for p in net.parameters()]
            rows, scales, training = train_row(net, fit, digests)
            tests = {panel: evaluate(net, panel, fit, digests, rows, scales) for panel in TESTS}
            if not all(torch.equal(a, b) for a, b in zip(frozen, net.parameters(), strict=True)):
                raise ValueError("Frozen weights changed")
            reports[stage] = {"sources": sources, "training": training, "tests": tests}
    return {
        "fit": fit,
        "plan": plan(fit),
        "history": HISTORY,
        "batch": BATCH,
        "steps": STEPS,
        "amplitude": pulse_eval.AMPLITUDE,
        "targets": digests,
        "stages": reports,
    }


def _check_scores(scores, block, panel, targets, scales):
    counts = {s["family"]: BATCH * len(block["seeds"]) * s["sensors"] * s["motors"] for s in block["shapes"]}
    methods = METHODS + (CONTROLS if panel == "iid" else ())
    screen_archive._keys(scores, [*counts, "pooled"], "frozen probe families")
    for group, values in scores.items():
        screen_archive._keys(values, study.CASES, "pretraining budgets")
        for case, scale in zip(study.CASES, scales, strict=True):
            rows = values[case]
            screen_archive._keys(rows, methods, "frozen probe controls")
            for name, row in rows.items():
                screen_archive._score(row, counts.get(group, sum(counts.values())))
                key = (panel, group)
                identity = (row["nonzero"], row["actual_rms"])
                if not identity[0] or targets.setdefault(key, identity) != identity:
                    raise ValueError("Unmatched test targets")
                if group == "pooled":
                    screen_archive._pooled(row, [scores[f][case][name] for f in counts])
            screen_archive._close(rows["scalar"]["gain"], abs(scale) * rows["untouched"]["gain"], "scalar fit")
            if panel == "iid":
                screen_archive._close(rows["shifted_test"]["gain"], rows["probe"]["gain"], "shifted prediction")


def check(record, fit):
    """Bind the fit to the original experiment and check the disjoint splits and held-out scores."""
    expected = plan(fit)
    settings = {"fit": fit, "plan": expected, "history": HISTORY, "batch": BATCH, "steps": STEPS, "amplitude": 0.7}
    screen_archive._keys(record, (*settings, "targets", "stages"), "frozen probe record")
    if any(record[key] != value for key, value in settings.items()):
        raise ValueError("Changed frozen probe protocol or splits")
    identities = [f"{s}-{shape['family']}" for b in expected.values() for s in b["seeds"] for shape in b["shapes"]]
    screen_archive._keys(record["targets"], identities, "target batches")
    hashes = set(record["targets"].values())
    if len(hashes) != len(identities) or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in hashes):
        raise ValueError("Repeated or invalid target batches")
    screen_archive._keys(record["stages"], study.STAGES, "frozen probe stages")
    with np.load(study.trial(fit), allow_pickle=False) as trial:
        if trial["fit"] != fit or tuple(trial["cases"]) != study.CASES or tuple(trial["stages"]) != study.STAGES:
            raise ValueError("Changed physics budget archive")
        sources = trial["sources"]
    targets = {}
    for j, stage in enumerate(study.STAGES):
        part = record["stages"][stage]
        screen_archive._keys(part, ("sources", "training", "tests"), "frozen stage")
        screen_archive._keys(part["sources"], study.CASES, "frozen checkpoints")
        for i, case in enumerate(study.CASES):
            digest = archive.digest(study.path(case, fit, stage))
            source = {
                "seed": fit,
                "sha256": digest,
                "step": pretrain_probe.STEPS[stage][i],
                "query": "single",
                "time_feature": False,
            }
            if sources[i, j] != digest or part["sources"][case] != source:
                raise ValueError("Changed frozen checkpoint")
        train, tests = part["training"], part["tests"]
        screen_archive._keys(tests, TESTS, "frozen probe panels")
        if train["count"] != 18720 or any(not 0 <= t["max_error"] < 2e-6 for t in (train, *tests.values())):
            raise ValueError("Changed fitting budget or failed query reconstruction")
        for field, shape in (("scale", (2,)), ("condition", (2,)), ("fitted_rows", (2, 2, 128))):
            values = np.asarray(train[field], dtype=float)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError("Invalid shared readout")
        if any(not 1 <= c < 1e6 for c in train["condition"]):
            raise ValueError("Ill-conditioned sensor readout fit")
        for panel in TESTS:
            _check_scores(tests[panel]["scores"], expected[panel], panel, targets, train["scale"])


def path(fit, root=ROOT):
    return root / f"fit-{fit}.json.gz"


def read(fit, root=ROOT):
    record = screen_archive._parse(gzip.decompress(path(fit, root).read_bytes()))
    check(record, fit)
    return record


def write(record, fit, root=ROOT):
    check(record, fit)
    data = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    root.mkdir(exist_ok=True, parents=True)
    with path(fit, root).open("xb") as file:
        file.write(gzip.compress(data, mtime=0))


def records(root):
    if set(root.rglob("*.gz")) != {path(i, root) for i in FITS}:
        raise ValueError("Incomplete frozen probe archive")
    rows = [read(i, root) for i in FITS]
    hashes = [h for row in rows for h in row["targets"].values()]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Repeated target batches across fits")
    return rows


def validate(root=ROOT):
    records(root)
    return {str(path(i).relative_to(cohort.FOLDER)): archive.digest(path(i, root)) for i in FITS}


def summary(root=ROOT):
    rows = records(root)
    report = {}
    for panel in TESTS:
        groups = report[panel] = {}
        for stage in study.STAGES:
            tests = [row["stages"][stage]["tests"][panel]["scores"] for row in rows]
            for group, values in tests[0].items():
                dest = groups.setdefault(group, {})[stage] = {}
                for method in values["short"]:
                    item = dest[method] = {}
                    for case in study.CASES:
                        data = [test[group][case][method] for test in tests]
                        item[case] = {
                            k: float(np.mean([d[k] for d in data]))
                            for k in ("skill", "direction", "gain", "actual_rms", "predicted_rms")
                        }
                        item[case]["individual"] = [d["skill"] for d in data]
                    paired = np.subtract(item["long"]["individual"], item["short"]["individual"])
                    item.update(paired=paired.tolist(), delta=float(paired.mean()), positive=int((paired > 0).sum()))
    report["alignment"] = [_alignment(fit, case) for fit in FITS for case in study.CASES]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true", help="Validate and print Markdown without running Torch")
    mode.add_argument("--replay", action="store_true", help="Repeat the fits and compare every saved field")
    mode.add_argument("--measure", action="store_true", help="Create fresh fit records")
    args = parser.parse_args()
    if args.report:
        print(results(summary(args.out)), end="")
        return

    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for fit in FITS:
        record = measure(fit)
        if args.replay:
            if read(fit, args.out) != record:
                raise ValueError(f"Different frozen probe replay for fit {fit}")
        else:
            write(record, fit, args.out)
        print("Replayed" if args.replay else "Measured", "frozen probe", fit, flush=True)


def _alignment(fit, case):
    rows = []
    for stage in study.STAGES:
        with np.load(study.path(case, fit, stage), allow_pickle=False) as data:
            rows.append(data["read.weight"][1].astype(float))
    physics, goals, online = rows
    p, g, o = map(np.linalg.norm, rows)
    return {
        "goal_ratio": float(g / p),
        "goal_cosine": float(goals @ physics / (p * g)),
        "online_cosine": float(online @ goals / (o * g)),
    }


def results(data):
    def pair(values, field="skill"):
        return " / ".join(f"{values[c][field]:.3f}" for c in study.CASES)

    lines = [
        "# Can a fresh sensor row recover motor response?",
        "",
        (
            "[Physics budgets](pretrain-scale.md) · [Original forecasts](pretrain-probe.md) · "
            "[Fit records](local-study/frozen/)"
        ),
        "",
        (
            "Only partly. After goal training, a fresh row beat simple rescaling in all six checkpoints. "
            "Even after refitting, every goal and online checkpoint scored below its own physics parent. "
            "Longer physics practice helped the refitted online forecast in two of three pairs."
        ),
        "",
        "## Held-out single-motor skill",
        "",
        (
            "Each pair shows short / long physics practice (2,048 / 8,192 updates), followed by 6,144 goal "
            "and 3,072 online updates. Skill is one minus squared error divided by squared target magnitude. "
            "Zero matches predicting no response. We pool readings within each fit, then average the three fits equally. "
            "The last column gives fresh-row differences, long minus short, for fits 1240, 1241 and 1242."
        ),
        "",
        "| Stage | Original | Rescaled | Fresh row | Paired differences |",
        "|---|---:|---:|---:|---:|",
    ]
    pooled = data["iid"]["pooled"]
    for stage in study.STAGES:
        r = pooled[stage]
        deltas = " / ".join(f"{x:+.3f}" for x in r["probe"]["paired"])
        lines.append(
            f"| {stage.title()} | {pair(r['untouched'])} | {pair(r['scalar'])} | {pair(r['probe'])} | {deltas} |"
        )
    a = data["alignment"]
    lines += [
        "",
        (
            "The archived sensor row kept nearly the same direction during goal training "
            f"(minimum cosine {min(v['goal_cosine'] for v in a):.12f}). Its average length fell to "
            f"{np.mean([v['goal_ratio'] for v in a]):.5f} of its original length. "
            f"Cosines between the goal and online rows ranged from {min(v['online_cosine'] for v in a):.3f} "
            f"to {max(v['online_cosine'] for v in a):.3f}."
        ),
        "",
        "## Where the fresh row still misses",
        "",
        (
            "Gain divides predicted RMS by actual RMS. Direction weights sign agreement by absolute response "
            "and gives ties half credit. Large arm and base responses dominate pooled skill. The much smaller "
            "3D thrust response was overestimated even after physics practice."
        ),
        "",
        "| Family | Physics skill | Goal skill | Goal gain | Goal direction | Online skill |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for family in ("pooled", *screen_archive.FAMILIES):
        r = data["iid"][family]
        goal = r["goals"]["probe"]
        lines.append(
            f"| {family.title()} | {pair(r['physics']['probe'])} | {pair(goal)} | {pair(goal, 'gain')} "
            f"| {pair(goal, 'direction')} | {pair(r['online']['probe'])} |"
        )
    lines += [
        "",
        "## Controls and shifts",
        "",
        (
            "The first three controls roll whole lives one place within each family and batch. "
            "They shift training labels before fitting, test predictions before scoring, or history state before "
            "querying while keeping the current packet fixed. The last two columns test the same fresh row on "
            "changed port counts and on histories holding each command for four packets. The layout test omits "
            "planar flight and changes the relative weight of each family."
        ),
        "",
        "| Stage | Shift labels | Shift predictions | Shift memory | Changed layout | Held commands |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage in study.STAGES:
        values = [pooled[stage][method] for method in ("shifted_train", "shifted_test", "probe_permuted")]
        values.extend(data[p]["pooled"][stage]["probe"] for p in ("layout", "hold"))
        lines.append(f"| {stage.title()} | " + " | ".join(map(pair, values)) + " |")
    lines += [
        "",
        "## What was measured",
        "",
        (
            "After 16 forced commands, a ±0.7 pulse on one motor branches the same simulated world for 40 ms. "
            "The target is the difference in the two next sensor readings. Before observing either outcome we "
            "capture the two private query states, average over the motor axis, subtract and divide by five. "
            "The original row must recover the normal forecast within 0.000002 sensor units. Bias cancels."
        ),
        "",
        (
            "For each frozen checkpoint we fit one 128-coefficient row by least squares across all sensors, motors and "
            "families. The scalar control fits a single multiplier on the same data. The first three physics-budget pairs "
            "use seed blocks starting at 2384000, 2384010 and 2384020. Offsets 0–2 fit on 720 lives and 18,720 "
            "responses. Offsets 3–4 test 480 fresh lives and 12,480 responses. Offsets 5 and 6 test 192 layout "
            "and 240 held-command lives. All six checkpoints per fit share the same simulated problems."
        ),
        "",
        (
            "These exploratory results measure linear recovery from a particular state summary on imposed histories. "
            "They leave open what other summaries, nonlinear readouts, more fitting data or controller-chosen histories "
            "could recover. They do not establish information loss throughout the network or a causal effect on reward."
        ),
        "",
        "## Reproduction",
        "",
        (
            "From the repository root the first command verifies the archive and prints this report with NumPy alone. "
            "The second recomputes every field on CPU using Python 3.13, NumPy 2.5.5 and PyTorch 2.13.0. "
            "Numerical libraries can affect exact replay. To write new records, replace `--replay` with "
            "`--measure --out fresh-directory`."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.frozen_probe --report",
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m lab.continual.loop.frozen_probe --replay",
        "```",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
