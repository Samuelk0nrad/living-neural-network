"""Re-score the exploratory two-motor forecast test offline, or replay its original CPU queries."""

import argparse
import hashlib
import json
from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np

from lab.continual.loop import archive, arm_probe, capacity, cohort, screen_archive

ROOT = cohort.FOLDER / "local-study" / "pairs"
SCREENS = ROOT.parent / "screens"
MOTORS = (3, 5)
CONTRASTS = (("longer", "keep_motion"), ("longer", "finer"), ("finer", "finer_shuffled"))
FITS = (1240, 1241, 1242)
CASES = ("longer", "relative", "keep_motion", "small", "finer", "finer_shuffled", "read", "read_finer", "weak_motion")
AMPLITUDES = (0.25, 1.0)
CLOCK = (1, 2, 4, 8)
HISTORY = 20
BATCH = 8
BLOCKS = 7
STARTS = BATCH * BLOCKS
BOOT = 4096
# Pin the numerical evidence independently of zip compression and header provenance.
DIGESTS = {
    3: "557cf3c0cc4ec23b73c21368ce3a5f0af46ebee3d158f32b5c7c1672cd2929e2",
    5: "79097d66d72348f5282fba5e80f3ee0d596740f75bdcd1e530ee7a122f99ee8b",
}


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid paired arm probe {label}")


def _sources():
    """Bind the query order and each parent to the original local control archive."""
    rows = []
    for k, fit in enumerate(FITS):
        model = capacity.model("longer", fit, "physics")
        _check(model.query == "single" and not model.time_feature, "physics readout")
        name = f"precision-{chr(97 + k)}"
        file = SCREENS / f"{name}.json.gz"
        doc = screen_archive.load(file)
        manifest = doc["manifest"]
        cfg = manifest["study"]
        parent = {"seed": fit, "step": 8192, "sha256": archive.digest(capacity.path("longer", fit, "physics"))}
        _check(doc["name"] == name and manifest["parent"] == parent, "parent")
        _check(cfg["seed"] == 2260100 + k and cfg["pre"] == 0 and cfg["goals"] == 1024, "goal run")
        _check(
            tuple(x["name"] for x in cfg["lessons"]) == CASES[1:] and not any(x["couple"] for x in cfg["lessons"]),
            "readouts",
        )
        rows.append(
            {
                "name": name,
                "screen": archive.digest(file),
                "manifest": doc["report"]["source"],
                "parent": parent,
                "controls": manifest["files"],
            }
        )
    return rows


def _models(sources):
    import torch

    from lab.continual.loop import local_study, pulse
    from lab.continual.loop.cell import Loop

    groups = []
    for src in sources:
        folder = cohort.CACHE / "sprint" / src["name"]
        _check(archive.digest(folder / "manifest.json") == src["manifest"], "sprint manifest")
        control, cfg = local_study.load(folder, "control", "cpu")
        _check(tuple(lesson.name for lesson in cfg.lessons) == CASES[1:], "sprint order")
        seed = src["parent"]["seed"]
        model = Loop(128, attention=True, change=40)
        with np.load(capacity.path("longer", seed, "physics"), allow_pickle=False) as data:
            model.load_state_dict({k: torch.from_numpy(data[k]) for k in model.state_dict()})
        groups.append(
            pulse.Packed([model] + [control.unpack(i) for i in range(control.groups)]).requires_grad_(False).eval()
        )
    return groups


def _seeds(m):
    return (2382000 + (2 * np.arange(BLOCKS)[:, None] + MOTORS.index(m)) * BATCH + np.arange(BATCH)).flatten()


def _history(m, delay, seeds):
    """Extend the public speed servo to odd link counts. The model sees only signed, permuted readings."""
    w = arm_probe.Arms.__new__(arm_probe.Arms)
    initial = np.zeros(m)
    initial[[0, m // 2]] = (0.5, 1.5)
    w.limits = np.tile([-1.4, 1.4], (m, 1))
    w.limits[[0, m // 2]] = arm_probe.LIMITS
    w.angles = np.tile(initial, (len(seeds), 1))
    w.speed = np.zeros_like(w.angles)
    w.pending = np.zeros_like(w.angles)
    w.delay = delay
    w.sensors = arm_probe.cable(seeds, 3 * m + 2, 2202)
    w.motors = arm_probe.cable(seeds, m, 2203)
    tape = np.stack([np.random.default_rng([s, 2382]).uniform(-1, 1, (2 * HISTORY + 2, m)) for s in seeds])
    low, high = w.limits.T
    w.targets = arm_probe.links(low + 0.5 * (1 + tape[:, 0]) * (high - low)).sum(1)
    w.initial = w.sense()
    x, u, r = w.observe("full"), np.zeros_like(w.angles), np.zeros((len(seeds), 1))
    last_x, last_r = x, r
    packets = []
    for t in range(HISTORY + 1):
        noise = tape[:, HISTORY + 1 + t - t % 2]
        packets.append(
            (x, x - last_x, r, r - last_r, u, noise, np.full_like(r, 0.5 if t else 1), np.full_like(r, 0.25))
        )
        if t < HISTORY:
            last_x, last_r, u = x, r, tape[:, t + 1]
            r = arm_probe.reward(w.step(u))[:, None]
            x = w.observe("full")
    return w, packets


def _indices(m):
    i, j = np.array(list(combinations(range(m), 2))).T
    return np.stack((i, i, i + m, i + m), -1), np.stack((j, j + m, j, j + m), -1)


def _sum(single, m):
    left, right = _indices(m)
    return single[..., left, :] + single[..., right, :]


def _grid(m):
    axes = np.vstack((np.eye(m), -np.eye(m)))
    return np.vstack((np.zeros(m), axes, _sum(axes, m).reshape(-1, m)))


def _physical(world, m, amplitude, ticks):
    """Hold each command on a separate copy of the fork, including its queue."""
    grid = _grid(m)
    f = deepcopy(world)

    def repeat(a):
        return np.tile(a, (len(grid), 1))

    f.angles, f.pending, f.speed, f.targets = map(repeat, (world.angles, world.pending, world.speed, world.targets))
    f.motors = tuple(map(repeat, world.motors))
    act = np.repeat(grid * amplitude, len(world.angles), axis=0)
    outcomes = []
    for t in range(1, max(ticks) + 1):
        distances = f.step(act)
        if t in ticks:
            y = np.c_[f.sense(), arm_probe.reward(distances)].reshape(len(grid), len(world.angles), -1).swapaxes(0, 1)
            outcomes.append(y[:, 1:] - y[:, :1])
    return np.stack(outcomes)


def _forecast(net, packets, m, delay, check):
    import torch

    from lab.continual.loop import pulse, pulse_eval

    def inp(a):
        return pulse_eval._input(net, torch.from_numpy(a))

    h = net.start(inp(packets[0][0]), inp(packets[0][4]))
    for packet in packets:
        x, dx, r, dr, u, n, e, p = map(inp, packet)
        h, _ = net(h, x, dx, r, dr, u, n, e, p)

    def forward(hh, a):
        _, y = net(hh, x, torch.zeros_like(x), r, torch.zeros_like(r), a, n, torch.zeros_like(r), p)
        # One call pools the old state before inserting each motor's command.
        # Save its contribution to the linear mean before pooling across motors.
        return (
            torch.cat((y[..., 1].transpose(1, 2), y[..., 2].mean(1)[..., None]), -1)
            .double()
            .unflatten(0, (net.groups, BATCH))
        )

    def predict(memory, amp, zero):
        return torch.cat([forward(memory, torch.full_like(u, sign * amp)) - zero for sign in (1, -1)], 2) / (5 * m)

    zero = forward(h, torch.zeros_like(u))
    full = predict(h, 1.0, zero)
    if delay:
        return full.numpy()
    quarter = predict(h, 0.25, zero)
    swapped = h.unflatten(0, (net.groups, BATCH)).roll(1, 1).flatten(0, 1)
    switch = predict(swapped, 1.0, forward(swapped, torch.zeros_like(u)))
    errors = np.zeros(2)
    if check:
        # Directly issue every singleton and the first pair to the public query function.
        grid = _grid(m)
        commands = np.vstack((grid[: 1 + 2 * m + 4], grid[0]))
        for amp, single in zip(AMPLITUDES, (quarter, full), strict=True):
            preds = []
            for a, b in commands.reshape(-1, 2, m):
                cmd = [torch.as_tensor(c * amp).to(x).expand_as(u) for c in (a, b)]
                for ds, dreward, _ in pulse.shared_queries(net, h, x, r, n, p, *cmd, None):
                    preds.append(torch.cat((ds, dreward), 1).double().unflatten(0, (net.groups, BATCH)) / 5)
            obs = torch.stack(preds, 2)
            expected = torch.einsum("rk,gbko->gbro", torch.as_tensor(np.maximum(0, np.c_[commands, -commands])), single)
            a, b, c, d = obs[:, :, -5:-1].unbind(2)
            errors = np.maximum(
                errors,
                [float((expected - (obs - obs[:, :, :1])).abs().max()), float(((a - b - c + d) / 4).abs().max())],
            )
    return full.numpy(), quarter.numpy(), switch.numpy(), errors


def _decode(world, arr):
    order, signs = world.sensors
    result = np.empty_like(arr)
    result[..., :-1] = np.take_along_axis(
        arr[..., :-1] * signs[:, None, :], np.broadcast_to(order.argsort(1)[:, None, :], arr[..., :-1].shape), axis=-1
    )
    result[..., -1] = arr[..., -1]
    return result


def _measure(m, groups):
    blocks = []
    for i, seeds in enumerate(_seeds(m).reshape(BLOCKS, BATCH)):
        now, packets = _history(m, 0, seeds)
        late, queued = _history(m, 40, seeds)
        full, quarter, switched, errors = map(
            np.stack, zip(*(_forecast(g, packets, m, 0, i == 0) for g in groups), strict=True)
        )
        delayed = np.stack([_forecast(g, queued, m, 40, False) for g in groups])
        # Only the hand channels enter the three control analyses.
        output = [
            _decode(now, full),
            _decode(now, quarter)[..., -3:-1],
            _decode(now, switched)[..., -3:-1],
            _decode(late, delayed)[..., -3:-1],
        ]
        blocks.append(np.concatenate(output, axis=-1))
        if i == 0:
            checks = errors
    return {"forecasts": np.concatenate(blocks, axis=2), "checks": checks}


def _labels(m):
    seeds = _seeds(m)
    now, _ = _history(m, 0, seeds)
    late, _ = _history(m, 40, seeds)
    actual = np.stack([_physical(now, m, a, CLOCK) for a in AMPLITUDES])
    for a, y in zip(AMPLITUDES, actual, strict=True):
        queued = _physical(late, m, a, (1, 2))
        _check(not queued[0].any() and np.array_equal(queued[1], y[0]), "delayed delivery")
    _check(
        np.max(abs((_paired(actual, m) - _sum(actual[..., : 2 * m, :], m))[..., : 3 * m])) < 2e-14, "servo independence"
    )
    return {"immediate": actual[1, 0], "hand_reward": actual[..., -3:]}


def _paired(values, m):
    return values[..., 2 * m :, :].reshape(*values.shape[:-2], -1, 4, values.shape[-1])


def _header(m, sources):
    return {
        "version": 1,
        "sources": json.dumps(sources, sort_keys=True),
        "cases": CASES,
        "seeds": _seeds(m),
        "motors": m,
        "commands": _grid(m),
        "amplitudes": AMPLITUDES,
        "ms": np.multiply(40, CLOCK),
        "history": HISTORY,
        "batch": BATCH,
        "controls": ("quarter", "switched", "delayed"),
    }


def path(m, root=ROOT):
    return root / f"arm-{m}.npz"


def _write(m, data, root):
    root.mkdir(exist_ok=True, parents=True)
    with path(m, root).open("xb") as file:
        np.savez_compressed(file, **data)


def read(m, root=ROOT):
    """Load signed forecasts and matched labels with no local training environment or cache."""
    _check(m in MOTORS, "motor count")
    header = _header(m, _sources())
    c, d = len(_grid(m)) - 1, 3 * m + 3
    shapes = {
        "forecasts": (len(FITS), len(CASES), STARTS, 2 * m, d + 6),
        "checks": (len(FITS), 2),
        "immediate": (STARTS, c, d),
        "hand_reward": (2, 4, STARTS, c, 3),
    }
    with np.load(path(m, root), allow_pickle=False) as file:
        _check(sorted(file.files) == sorted(header.keys() | shapes.keys()), "inventory")
        for key, value in header.items():
            _check(np.array_equal(file[key], value), key)
        data = {key: file[key] for key in shapes}
    for key, shape in shapes.items():
        a = data[key]
        _check(a.shape == shape and a.dtype == np.float64 and np.isfinite(a).all(), key)
    _check(np.all((data["checks"] >= 0) & (data["checks"] < 2e-6)), "query cross-check")
    _check(np.array_equal(data["immediate"][..., -3:], data["hand_reward"][1, 0]), "hand labels")
    digest = hashlib.sha256()
    for key in sorted(data):
        digest.update(np.ascontiguousarray(data[key], dtype="<f8"))
    _check(digest.hexdigest() == DIGESTS[m], "evidence digest")
    return data


def validate(root=ROOT):
    files = {path(m, root) for m in MOTORS}
    _check({p for p in root.rglob("*") if p.is_file()} == files, "record set")
    for m in MOTORS:
        read(m, root)
    return {f"local-study/pairs/{p.name}": archive.digest(p) for p in sorted(files)}


def _run(root, replay):
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = _sources()
    groups = _models(sources)
    with torch.inference_mode():
        for m in MOTORS:
            data = _measure(m, groups) | _labels(m)
            if replay:
                for key, old in read(m, root).items():
                    _check(np.array_equal(data[key], old), f"{m} motors, replay {key}")
            else:
                _write(m, _header(m, sources) | data, root)
            print("Replayed" if replay else "Measured", m, "motors", flush=True)


def _panel(m, data, rng):
    """Compute each ratio within a layout and fit. Keep entire starts together in each draw."""
    w = np.vstack((np.ones(STARTS), rng.multinomial(STARTS, np.full(STARTS, 1 / STARTS), size=BOOT)))

    def ratio(a, b, bootstrap=False):
        # Denominators are shared by all fits and cases. All trailing axes are outcomes within a start.
        weight = w if bootstrap else w[:1]
        rows = a.reshape(-1, STARTS, b.size // STARTS).sum(-1)
        total = weight @ b.reshape(STARTS, -1).sum(-1)
        return ((weight @ rows.T) / total[:, None]).reshape((len(weight),) + a.shape[: -b.ndim])

    def direction(pred, true, bootstrap=False):
        return 0.5 + 0.5 * ratio(np.sign(pred) * true, np.abs(true), bootstrap)

    def skill(pred, true, bootstrap=False):
        return 1 - ratio((pred - true) ** 2, true**2, bootstrap)

    def capture(pred, true, bootstrap=False):
        chosen = np.take_along_axis(np.broadcast_to(true, pred.shape), pred.argmax(-1)[..., None], axis=-1)[..., 0]
        uniform, best = true.mean(-1), true.max(-1)
        return ratio(chosen - uniform, best - uniform, bootstrap), (np.abs(chosen - best) < 1e-12).mean((-1, -2))

    y = data["immediate"]
    truth = _paired(y, m)
    x = data["forecasts"]
    raw = x[..., : y.shape[-1]]
    forecast = _sum(raw, m)
    xy = truth[..., -3:-1]
    pred = forecast[..., -3:-1]
    reward = truth[..., -1]
    cap, hits = capture(forecast[..., -1], reward, True)
    quarter, switched, delayed = np.split(_sum(x[..., y.shape[-1] :], m), 3, axis=-1)
    small = _paired(data["hand_reward"][0, 0], m)[..., :2]

    def contrast(x):
        return (x[..., :m, -3:-1] - x[..., m : 2 * m, -3:-1]) / 2

    # A stop can make one of the commands physically ineffective. Count corners
    # where *both* commanded joints move relative to their matched coast.
    changed = (truth[..., :m] != 0) | (truth[..., m : 2 * m] != 0)
    moved = changed.sum(-1) == 2
    model = {
        "single": direction(contrast(raw), contrast(y))[0],
        "packet": direction(forecast[..., :-1], truth[..., :-1])[0],
        "gain": np.sqrt(ratio(pred**2, xy**2)[0]),
        "hits": hits,
        "quarter": direction(quarter, small)[0],
        "switched": direction(switched, xy)[0],
        "false": np.sqrt(np.mean(delayed**2, axis=(-1, -2, -3, -4))),
        "later": direction(delayed, xy)[0],
    }
    draws = {"direction": direction(pred, xy, True), "skill": skill(pred, xy, True), "capture": cap}
    model.update({k: v[0] for k, v in draws.items()})
    physics = {}
    for amplitude, outcomes in zip(AMPLITUDES, data["hand_reward"], strict=True):
        for tick, delta in zip(CLOCK, outcomes, strict=True):
            actual = _paired(delta, m)
            additive = _sum(delta[:, : 2 * m], m)
            a, b, c, d = np.moveaxis(actual, -2, 0)
            interaction = (a - b - c + d) / 4
            change = interaction[..., None, :] * np.array([1, -1, -1, 1])[:, None]

            def relative(error, signal):
                return np.sqrt(ratio(error**2, signal**2)[0])

            r = actual[..., -1]
            physics[amplitude, tick * 40] = {
                "xy_sum": relative((actual - additive)[..., :2], actual[..., :2]),
                "xy_mixed": relative(change[..., :2], actual[..., :2]),
                "reward_sum": relative((actual - additive)[..., -1], r),
                "reward_mixed": relative(change[..., -1], r),
                "sum_capture": capture(additive[..., -1], r)[0][0],
                "project_capture": capture(r - change[..., -1], r)[0][0],
            }
    return {
        "model": model,
        "draws": draws,
        "physics": physics,
        "both": moved.mean(),
        "ceiling": (reward.max(-1) - reward.mean(-1)).mean(),
        "checks": data["checks"].max(0),
    }


def summary(root=ROOT):
    rng = np.random.default_rng(2383000)
    panels = [_panel(m, read(m, root), rng) for m in MOTORS]
    models = {
        case: {key: np.mean([p["model"][key][:, i] for p in panels]) for key in panels[0]["model"]}
        for i, case in enumerate(CASES)
    }
    physics = [
        {
            "amplitude": k[0],
            "ms": k[1],
            **{field: np.mean([p["physics"][k][field] for p in panels]) for field in row},
        }
        for k, row in panels[0]["physics"].items()
    ]
    gaps = {}
    for left, right in CONTRASTS:
        i, j = CASES.index(left), CASES.index(right)
        for key in panels[0]["draws"]:
            v = np.stack([p["draws"][key] for p in panels])
            diff = v[..., i] - v[..., j]
            point = diff.mean((0, 2))
            gaps.setdefault(left, {}).setdefault(right, {})[key] = [
                point[0],
                *np.quantile(point[1:], [0.025, 0.975]),
                int((diff[:, 0] > 0).sum()),
            ]
    return {
        "models": models,
        "gaps": gaps,
        "physics": physics,
        "checks": np.max([p["checks"] for p in panels], 0).tolist(),
        "both": np.mean([p["both"] for p in panels]),
        "ceiling": np.mean([p["ceiling"] for p in panels]),
        "layout": [p["model"]["direction"].tolist() for p in panels],
    }


def results(data):
    models = data["models"]
    base, best, finer = (models[k] for k in ("longer", "keep_motion", "finer"))
    lines = [
        "# Can the model predict a hand movement driven by two motors?",
        "",
        "[Round 12](README.md) · [Physics checkpoints](pretrain-probe.md) · [Paired records](local-study/pairs/)",
        "",
        (
            f"On arms with three or five joints, the physics checkpoints scored **{base['direction']:.2%}** "
            "on hand direction at 40 ms, weighting each coordinate by how much it moved. After goal practice the best score was "
            f"**{best['direction']:.2%}** (`keep_motion`). The whole sensor packet can hide this gap. "
            f"With `finer`, packet direction was {finer['packet']:.2%} and hand direction was {finer['direction']:.2%}."
        ),
        "",
        (
            f"Two joints changed angle relative to coasting in {data['both']:.0%} of the full-strength 40 ms tests. "
            "We supplied the motor pair and tried all four sign combinations. The model never had to select a pair, "
            "adjust its movement from feedback or finish a reach. These tests establish how well a forecast describes "
            "two simultaneous commands. They leave coordinated control untested."
        ),
        "",
        "## Immediate commands at full strength",
        "",
        (
            "The hand coordinates measure target minus fingertip. Each paired effect compares a sign combination with "
            "zero command from the same moving state. A single effect takes half the difference between positive and "
            "negative commands on one port. Direction weights each coordinate by its absolute true effect and gives "
            "ties half credit. Skill is one minus squared error divided by squared true effect, summed before division. "
            "Zero skill matches predicting no effect. Gain compares predicted and true root mean square (RMS) effects."
        ),
        "",
        "| Checkpoint | Single hand direction | Paired packet direction | Paired hand direction | Hand skill | Hand gain | Reward advantage captured | Best sign pair |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in CASES:
        row = models[name]
        lines.append(
            f"| `{name}` | {row['single']:.2%} | {row['packet']:.2%} | {row['direction']:.2%} | "
            f"{row['skill']:.3f} | {row['gain']:.3f} | {row['capture']:.2%} | {row['hits']:.2%} |"
        )
    lines += [
        "",
        (
            "For each pair and start, rank the four signs by predicted reward. Choosing the actual best over "
            f"choosing uniformly at random would gain {data['ceiling']:.5f} reward on average. Capture divides the summed actual "
            "improvement of the forecast choice by that available improvement. Best sign pair counts choices within "
            "10⁻¹² of the maximum. Reward averages the final two 20 ms integration steps. The motion lessons supplied "
            "no direct reward forecast loss. This ranking uses that output once and never measures policy return."
        ),
        "",
        (
            "Each score weights six ratios equally, one per layout and training fit. "
            f"The physics parents averaged {np.mean(np.asarray(data['layout'][0])[:, 0]):.2%} on three joints and "
            f"{np.mean(np.asarray(data['layout'][1])[:, 0]):.2%} on five. Parent comparisons change the entire goal-training stage. "
            "The narrower comparison rotates signed motion labels between training lives while keeping the "
            "compression and loss weight fixed. Correct pairing helped predict movement without a clear gain in choice."
        ),
        "",
        "| Difference | Hand direction (points) | Hand skill | Reward capture (points) |",
        "|---|---:|---:|---:|",
    ]
    for a, b in CONTRASTS:
        cells = []
        for key in ("direction", "skill", "capture"):
            value, low, high, wins = data["gaps"][a][b][key]
            scale = 1 if key == "skill" else 100
            cells.append(f"{scale * value:+.3f} [{scale * low:+.3f}, {scale * high:+.3f}] · {wins}/6")
        lines.append(f"| `{a}` minus `{b}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        (
            "Pointwise 95% percentile intervals use 4,096 resamples of the 56 starts within each layout, seed 2383000. "
            "All commands and checkpoints stay paired within each start. Counts show how often the first checkpoint scored higher across the six comparisons. The intervals condition on these three fits "
            "and omit uncertainty from comparing several lessons or training again."
        ),
        "",
        "## How much did the two motors interact?",
        "",
        (
            "Each private query pools the old recurrent state before inserting the new commands. Each motor column then "
            "sees only its own command. Averaging the columns makes the predicted effect exactly additive in real arithmetic. "
            "This restriction applies to the single forecast call. Later recurrent updates can exchange information."
        ),
        "",
        (
            "The physical test compares two calculations. The sum adds the two isolated effects with their signs intact. "
            "The interaction is (D++ − D+− − D−+ + D−−) / 4, where D is change relative to coasting. "
            "Each error or interaction below is an RMS divided by the RMS paired effect. The different joints "
            "evolve independently. Rotating the links and scoring distance introduce interactions."
        ),
        "",
        "| Strength | Held for | Hand sum error | Hand interaction | Reward sum error | Reward interaction | Capture by sum | Capture by fit |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in data["physics"]:
        amplitude, ms = row["amplitude"], row["ms"]
        lines.append(
            f"| {amplitude:g} | {ms} ms | {row['xy_sum']:.2%} | {row['xy_mixed']:.2%} | "
            f"{row['reward_sum']:.2%} | {row['reward_mixed']:.2%} | "
            f"{row['sum_capture']:.3%} | {row['project_capture']:.3%} |"
        )
    lines += [
        "",
        (
            "At 40 ms the physical effects nearly add, so getting individual effects wrong can dominate the hand error. "
            "At 320 ms summation misses more. The last column subtracts the interaction times the sign product "
            "from each true reward, fitting an additive model to those same four outcomes. Both capture columns "
            "use privileged physics. Neither measures learned performance or bounds the best possible choice."
        ),
        "",
        "## History, strength and transport delay",
        "",
        (
            "Swapping the entire recurrent state with the preceding life in each block of eight preserves the current "
            "packet and noise but can assign unrelated histories to wires. With 40 ms delivery delay, every tested "
            "command has zero effect at 40 ms, so normalized scores are undefined. The false RMS column shows the "
            "predicted hand displacement in arm lengths. At 80 ms the physical effects exactly match the immediate "
            "40 ms effects. The last column scores the same delayed-state forecast there. It received no horizon input."
        ),
        "",
        "| Checkpoint | Quarter strength | Swapped memory | False RMS at 40 ms | Delayed direction at 80 ms |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("longer", "keep_motion", "finer", "finer_shuffled"):
        row = models[name]
        lines.append(
            f"| `{name}` | {row['quarter']:.2%} | {row['switched']:.2%} | {row['false']:.5f} | {row['later']:.2%} |"
        )
    lines += [
        "",
        "## Reproduction",
        "",
        (
            "This exploratory extension of the public speed servo has equal links of total length one. "
            "Joint zero and the middle joint retain the original shoulder and elbow. Added hinges start straight "
            "with ±1.4 radian limits. Seeds 2382000–2382111 alternate layouts in blocks of eight. Each start has "
            "a reachable target drawn from uniform joint angles, signed and permuted ports, and 20 random command "
            "ticks before the fork. The target need not require two joints to reach. All untested motors receive zero."
        ),
        "",
        (
            "The two records bind the three 8,192-update physics parents (1240–1242) and 24 goal endpoints "
            "(1,024 further updates) to the [precision screens](local-study/screens/). They store the signed "
            "single-motor contributions before summation, decoded only for analysis, and matched physical differences. "
            "A direct query check covers every singleton and the first pair in the first block of each layout "
            f"at both strengths. Maximum disagreement was {data['checks'][0]:.3g} and maximum apparent interaction "
            f"was {data['checks'][1]:.3g}, consistent with float32 rounding."
        ),
        "",
        (
            "Run the first command offline with NumPy. The second compares every stored array with a fresh CPU "
            "measurement and requires the original training environment and local `sprint/precision-{a,b,c}` weights."
        ),
        "",
        "```sh",
        "python -m lab.continual.loop.pair_probe",
        "python -m lab.continual.loop.pair_probe --replay",
        "```",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--replay", action="store_true", help="compare with the original local models")
    mode.add_argument("--write", action="store_true", help="measure the local models into a fresh output directory")
    args = parser.parse_args()
    if args.write and any(path(m, args.out).exists() for m in MOTORS):
        parser.error("Choose a fresh output directory")
    if args.replay or args.write:
        _run(args.out, args.replay)
    else:
        print(results(summary(args.out)), end="")


if __name__ == "__main__":
    main()
