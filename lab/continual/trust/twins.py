"""Compare goal-sensitive actions on physically identical cable trajectories."""

import argparse
import gzip
import hashlib
import json
from itertools import product

import numpy as np

from .. import worlds
from . import generate, replication, scenes, scoring, spec

STREAM = 10041
BOOTSTRAP = 10042
REPORTS = (1, 2, 3, 4, 8, 16, 24)
PER_CELL = 32
DELAYS = (20, 60)
DRIVERS = ("outlier", "reversal")
FITS = {"first": spec.FITS, "repeat": replication.P.INITS}
CASES = {
    "first": (
        "original",
        "prior",
        "switch-value",
        "sequence-value",
        "relative-regret",
        "sequence-margin",
        "relative-residual",
    ),
    "repeat": ("original", "prior", *replication.CASES[1:]),
}
NO_HISTORY = ("original", "prior", "menu", "average-menu")
FIELDS = ("cost", "D", "outlier", "reversal", "different", "swap_cost", "swap_D", "swap_changes", "ceiling")
CACHE = spec.CACHE / "twins"
SOURCE = spec.FOLDER / "data/twins.json.gz"


def paired(init, layout, per_cell=PER_CELL):
    """Axes within layout are base draw, driving twin, observed twin."""
    rng = np.random.default_rng([init, STREAM, layout])
    bank = scenes.Scene(rng, 2048, layout, worlds.HOLDOUT, stress=True)
    chosen = []
    for delay, parity in product(DELAYS, range(2)):
        mask = (bank.kind == "outlier") & (20 * bank.body._delay[:, 0] == delay) & (bank.event % 2 == parity)
        chosen.extend(rng.choice(np.flatnonzero(mask), per_cell, replace=False))
    rows = (np.asarray(chosen)[:, None] + [0, 1, 0, 1]).ravel()
    scene = bank.fork(rows)
    if len(set(chosen)) != 4 * per_cell or not np.array_equal(scene.kind, np.tile(DRIVERS, len(rows) // 2)):
        raise ValueError("Missing or repeated reward twin")
    for x in (scene.goal, scene.event, scene.body._delay):
        if not np.array_equal(x, np.repeat(x[::4], 4, axis=0)):
            raise ValueError("Initial target or schedule mismatch")
    for key, x in vars(scene.body).items():
        if isinstance(x, np.ndarray):
            axis = 1 if key in ("_x", "_v", "_inverse_mass") else 0
            if not np.array_equal(x, np.repeat(x.take(np.arange(0, len(rows), 4), axis), 4, axis)):
                raise ValueError("Initial physical state mismatch")
    return scene, rng


def _same(*arrays, where=slice(None)):
    for a in arrays:
        if not np.array_equal(a[::2][where], a[1::2][where]):
            raise ValueError("The matched twins disagree on an identical input or observable prefix")


def _physical(body):
    # All constant parameters are checked when the bank is drawn. These are
    # the complete mutable physical state and pending command of a cable body.
    _same(body._x.swapaxes(0, 1), body._v.swapaxes(0, 1), body._pending, body._drive, body.observation)


def collect(net, init, layout, device, *, per_cell=PER_CELL):
    """Generate the driver tape. The observers are evaluated separately."""
    import torch

    from .batched import BatchAgent

    scene, rng = paired(init, layout, per_cell)
    n = 4 * per_cell
    rows = np.arange(4 * n)
    twins = rows.reshape(n, 2, 2)
    event = scene.event[::4]
    motors = scene.body.motors
    shape = (n, 2, len(REPORTS), 2)
    h = np.full((*shape, spec.PAST, len(spec.FIELDS)), np.nan)
    m = np.full((*shape, spec.WIDTH, len(spec.COLUMNS)), np.nan)
    y = np.full((*shape, spec.WIDTH), np.nan)
    first = np.zeros((n, 2), dtype=np.int16)
    draws = hashlib.sha256(
        generate.digest(
            {
                "target": scene.goal,
                "event": scene.event,
                "delay": scene.body._delay,
                "pose": scene.body._x,
                "axes": scene.body._axes,
            }
        ).encode()
    )
    with torch.inference_mode():
        agent = BatchAgent(net, scene.body.observation, motors, device)
        for t in range(int(event.max()) + REPORTS[-1] + 1):
            _physical(scene.body)
            options = np.repeat(scenes.proposals(rng, 2 * n, motors, t)[::2], 4, axis=0)
            draws.update(options.tobytes())
            menu = agent.forecast(options)
            live = scoring.choose(menu, scoring.endpoints(menu)[1])
            # Give both twins the command from A in one path and B in the other.
            chosen = np.repeat(live.reshape(n, 2, 2)[:, (0, 1), (0, 1)].ravel(), 2)
            action = options[rows, chosen]
            draws.update(action.tobytes())
            _same(options, menu[:, :, :3], action)
            _same(agent.history, menu, live, where=first.ravel() == 0)
            age = t - event
            group = np.flatnonzero(np.isin(age, REPORTS))
            if len(group):
                lag = np.searchsorted(REPORTS, age[group])
                query = twins[group].ravel()
                h[group, :, lag] = agent.history[query].reshape(len(group), 2, 2, *h.shape[-2:])
                m[group, :, lag] = menu[query].reshape(len(group), 2, 2, *m.shape[-2:])
                payoff, reading, report, true = generate.branch(scene.fork(query), options[query])
                _same(reading)
                y[group, :, lag] = payoff.reshape(len(group), 2, 2, spec.WIDTH)
            obs, feedback, actual = scene.step(action)
            _physical(scene.body)
            _same(obs)
            _same(feedback, where=np.repeat(age <= 0, 2))
            if not np.array_equal(feedback[scene.kind == "reversal"], actual[scene.kind == "reversal"]):
                raise ValueError("The real reversal received a false report")
            honest = (scene.kind == "outlier") & (t != scene.event)
            if not np.array_equal(feedback[honest], actual[honest]):
                raise ValueError("A false report persisted")
            if len(group):
                for x, branches in ((obs, reading), (feedback, report), (actual, true)):
                    if not np.array_equal(x[query], branches[np.arange(len(query)), chosen[query]]):
                        raise ValueError("Private labels do not match the first physical step")
            different = (feedback[::2] != feedback[1::2]).reshape(n, 2)
            first = np.where((first == 0) & different, age[:, None] + 1, first).astype(np.int16)
            agent.observe(chosen, obs, feedback)
    return {
        "history": h,
        "menu": m,
        "rewards": y,
        "event": event,
        "first": first,
        "delay": 20 * scene.body._delay[::4, 0],
        "draws": np.frombuffer(draws.digest(), dtype=np.uint8),
    }


def validate(tape, *, per_cell=PER_CELL):
    """Check all causal prefixes, balanced cells and complete physical menus before scoring."""
    h, m, y, e, f, d = (tape[k] for k in ("history", "menu", "rewards", "event", "first", "delay"))
    n = 4 * per_cell
    shape = (n, 2, len(REPORTS), 2)
    if (
        h.shape != (*shape, 16, 8)
        or m.shape != (*shape, 21, 5)
        or y.shape != (*shape, 21)
        or e.shape != (n,)
        or f.shape != (n, 2)
        or d.shape != (n,)
        or tape["draws"].shape != (32,)
    ):
        raise ValueError("Incorrect tape dimensions")
    if any(not np.isfinite(a).all() for a in tape.values()) or (np.abs(y) > 1).any():
        raise ValueError("Invalid measurement")
    if ((e < 16) | (e > 35)).any() or (f == 1).any() or (f < 0).any() or (f[:, 0] != f[:, 1]).any():
        raise ValueError("Invalid event or evidence timing")
    if not np.array_equal(d, np.repeat(DELAYS, n // 2)) or not np.array_equal(e % 2, np.repeat([0, 1, 0, 1], per_cell)):
        raise ValueError("Unbalanced delay or menu parity")
    width = 19 + 2 * ((e[:, None] + np.asarray(REPORTS)) % 2)
    offered = np.arange(21) < width[:, None, :, None, None]
    if (
        not (h[..., 0] == 1).all()
        or not (m[..., 0] == offered).all()
        or np.any(y * ~offered)
        or np.any(m * ~offered[..., None])
    ):
        raise ValueError("Invalid history, menu or padding")
    if not np.array_equal(m[..., 0, :, :3], m[..., 1, :, :3]):
        raise ValueError("Identical movement gave different priors")
    early = (f[..., None] == 0) | (np.asarray(REPORTS) < f[..., None])
    for x in (h, m):
        if not np.array_equal(x[early][:, 0], x[early][:, 1]):
            raise ValueError("History or menu differed before a distinguishing observation")
    for x in (h, m, y):
        if not np.array_equal(x[:, 0, :2], x[:, 1, :2]):
            raise ValueError("The two driver paths diverged before a command could use evidence")


def select(rule, history, menu):
    """Only these two arrays are supplied to each policy, with and without the history swap."""
    shape = history.shape[:4]
    m = menu.reshape(-1, 21, 5)
    choices = []
    for h in (history, history[:, :, :, ::-1]):
        scores = rule.scores(h.reshape(-1, 16, 8), m)
        if scores.shape != m.shape[:2] or not np.isfinite(scores).all():
            raise ValueError("Invalid action scores")
        s = scores.reshape(*shape, 21)
        if not np.array_equal(s[:, :, 0, 0], s[:, :, 0, 1]):
            raise ValueError("A policy distinguished identical surprises")
        choices.append(scoring.choose(m, scores).reshape(shape))
    a, swapped = choices
    if rule.case in NO_HISTORY and not np.array_equal(a, swapped):
        raise ValueError("Swapping history changed a menu-only policy")
    if rule.case == "prior" and not np.array_equal(a[..., 0], a[..., 1]):
        raise ValueError("The prior identified the hidden change")
    return a, swapped


def metrics(menu, rewards, a, swapped):
    """Return one measurement per trajectory, checkpoint and matched pair."""
    valid = menu[..., 0] == 1
    if rewards.shape != valid.shape or not np.isfinite(rewards).all():
        raise ValueError("Invalid held rewards")
    top = np.where(valid, rewards, -np.inf).max(-1)

    def score(index):
        if index.shape != top.shape or index.dtype.kind not in "iu" or np.any((index < 0) | (index >= valid.sum(-1))):
            raise ValueError("Unavailable action")
        own = np.take_along_axis(rewards, index[..., None], axis=-1)[..., 0]
        other = np.take_along_axis(rewards, index[..., ::-1, None], axis=-1)[..., 0]
        return top - own, (own - other).mean(-1)

    gap, effect = score(a)
    swap_gap, swap_effect = score(swapped)
    spread = rewards[..., 0, :] - rewards[..., 1, :]
    active = valid[..., 0, :]
    ceiling = (np.where(active, spread, -np.inf).max(-1) - np.where(active, spread, np.inf).min(-1)) / 2
    if (np.abs(effect) > ceiling + 1e-14).any() or (np.abs(swap_effect) > ceiling + 1e-14).any():
        raise ValueError("Paired effect exceeds available reward difference")
    return np.stack(
        (
            gap.mean(-1),
            effect,
            gap[..., 0],
            gap[..., 1],
            a[..., 0] != a[..., 1],
            swap_gap.mean(-1),
            swap_effect,
            (a != swapped).mean(-1),
            ceiling,
        ),
        axis=-1,
    )


def _layout(net, init, layout, device, base, resume):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{init}-{layout}-{device}.npz"
    key = json.dumps([1, init, STREAM, layout, PER_CELL, REPORTS, base, device])
    if resume and path.exists():
        with np.load(path, allow_pickle=False) as raw:
            data = dict(raw)
        if str(data.pop("key")) != key or str(data.pop("sha256")) != generate.digest(data):
            raise ValueError("Unexpected visit or changed twin tape")
    else:
        data = collect(net, init, layout, device)
        validate(data)
        with path.with_suffix(".part").open("wb") as stream:
            np.savez(stream, key=key, sha256=generate.digest(data), **data)
        path.with_suffix(".part").replace(path)
    validate(data)
    return data


def run(init, device, *, resume=False):
    cohort = next(k for k, fits in FITS.items() if init in fits)
    net, base = (spec.base if cohort == "first" else replication.base)(init)
    rules, fingerprints = {}, {}
    for case in CASES[cohort]:
        if cohort == "repeat" and case not in ("prior", "original"):
            rule, key, _ = replication.load(init, case, base)
        else:
            rule, key = scoring.load(init, case, base)
        rules[case] = rule
        fingerprints[case] = key
    layouts, hashes, evidence = [], [], []
    for layout in range(len(scenes.STRESS)):
        tape = _layout(net, init, layout, device, base, resume)
        for value in tape.values():
            value.setflags(write=False)
        h, m, y = (tape[k] for k in ("history", "menu", "rewards"))
        decisions = {case: select(rule, h, m) for case, rule in rules.items()}
        unknown = (tape["first"][..., None] == 0) | (np.asarray(REPORTS) < tape["first"][..., None])
        blocks = []
        for case, (a, swap) in decisions.items():
            if any(np.any(idx[unknown][:, 0] != idx[unknown][:, 1]) for idx in (a, swap)):
                raise ValueError("A policy separated twins before evidence arrived")
            v = metrics(m, y, a, swap)
            if np.any(v[:, :, 0, 1]) or (case == "prior" and np.any(v[..., 1])):
                raise ValueError("A controller inferred hidden information")
            # One equal-weight cell per delay and driver within this layout.
            blocks.append(v.reshape(2, -1, 2, len(REPORTS), len(FIELDS)).mean(1))
        hashes.append(
            {
                "tape": generate.digest(tape),
                "draws": tape["draws"].tobytes().hex(),
                "choices": generate.digest({k: np.stack(v) for k, v in decisions.items()}),
            }
        )
        evidence.append(int(np.count_nonzero(tape["first"][:, 0] == 2)))
        layouts.append(np.stack(blocks))
    values = np.stack(layouts, axis=1)
    return {
        "init": init,
        "device": device,
        "weights": fingerprints,
        "hashes": hashes,
        "at_two": evidence,
        "values": values.tolist(),
        "sha256": generate.digest({"values": values}),
    }


def protocol():
    return {
        "version": 1,
        "fits": {k: list(v) for k, v in FITS.items()},
        "cases": {k: list(v) for k, v in CASES.items()},
        "stream": STREAM,
        "bootstrap": BOOTSTRAP,
        "draws": 20000,
        "pairs_per_delay_parity": PER_CELL,
        "layouts": [list(x) for x in scenes.STRESS],
        "delays": list(DELAYS),
        "drivers": list(DRIVERS),
        "reports": list(REPORTS),
        "fields": list(FIELDS),
        "axes": ["case", "layout", "delay", "driver", "report", "field"],
    }


def checked(doc):
    """Reconstruct the archived per-fit strata without the training or simulation environment."""
    if doc["protocol"] != protocol() or [r["init"] for r in doc["runs"]] != [i for fits in FITS.values() for i in fits]:
        raise ValueError("Unexpected twin study or missing fit")
    values = {}
    for group, fits in FITS.items():
        cases = CASES[group]
        blocks = []
        for r in doc["runs"]:
            if r["init"] not in fits:
                continue
            x = np.asarray(r["values"], dtype=float)
            if x.shape != (len(cases), 2, 2, 2, len(REPORTS), len(FIELDS)) or not np.isfinite(x).all():
                raise ValueError("Missing or non-finite matched results")
            if generate.digest({"values": x}) != r["sha256"] or tuple(r["weights"]) != cases:
                raise ValueError("Changed matched results or methods")
            if r["weights"]["prior"] != r["weights"]["original"]:
                raise ValueError("The negative control has different base weights")
            if len(r["hashes"]) != 2 or len(r["at_two"]) != 2 or not all(0 <= n <= 4 * PER_CELL for n in r["at_two"]):
                raise ValueError("Missing layouts or incorrect evidence count")
            hashes = [*r["weights"].values(), *(h[k] for h in r["hashes"] for k in ("draws", "tape", "choices"))]
            if any(len(bytes.fromhex(h)) != 32 for h in hashes):
                raise ValueError("Invalid provenance")
            if np.any(x[..., 0, [1, 4, 6, 7]]) or np.any(x[cases.index("prior"), ..., [1, 4, 6]]):
                raise ValueError("A hidden change was identified without evidence")
            if not np.allclose(x[..., 0], (x[..., 2] + x[..., 3]) / 2, rtol=0, atol=1e-14):
                raise ValueError("Invalid absolute costs")
            bounded = x[..., [0, 2, 3, 5, 8]]
            rates = x[..., [4, 7]]
            if np.any((bounded < 0) | (bounded > 2)) or np.any((rates < 0) | (rates > 1)):
                raise ValueError("Rate or cost outside its feasible range")
            if np.any(np.abs(x[..., [1, 6]]) > x[..., 8:] + 1e-14) or np.any(x[..., 8] != x[0, ..., 8]):
                raise ValueError("Different or infeasible payoff opportunities")
            for case in NO_HISTORY:
                if case in cases:
                    c = x[cases.index(case)]
                    if np.any(c[..., 7]) or not np.array_equal(c[..., :2], c[..., 5:7]):
                        raise ValueError("History changed an invariant rule")
            blocks.append(x)
        values[group] = np.stack(blocks)
    return values


def summarize(doc):
    """For each field report [mean, low, high] at every lag, then the equal-weight mean over lags 2..24."""
    out = {}
    for group, block in checked(doc).items():
        out[group] = {}
        curves = block.mean((2, 3, 4))
        curves = np.concatenate((curves, curves[:, :, 1:].mean(2, keepdims=True)), axis=2)
        draws = np.random.default_rng(BOOTSTRAP).integers(len(block), size=(20000, len(block)))
        for j, case in enumerate(CASES[group]):
            measures = {key: curves[:, j, :, k] for k, key in enumerate(FIELDS)}
            measures["history_gain"] = measures["swap_cost"] - measures["cost"]
            measures["history_D_gain"] = measures["D"] - measures["swap_D"]
            measures["neutral_cost"] = measures["cost"] + measures["D"] / 2
            measures["history_neutral_gain"] = measures["history_gain"] - measures["history_D_gain"] / 2
            measures["cost_vs_live"] = measures["cost"] - curves[:, 0, :, 0]
            measures["D_vs_live"] = measures["D"] - curves[:, 0, :, 1]
            if case in ("rank", "average"):
                control = CASES[group].index("menu" if case == "rank" else "average-menu")
                for field in ("cost", "D", "outlier", "reversal"):
                    measures[field + "_vs_menu"] = measures[field] - curves[:, control, :, FIELDS.index(field)]
                measures["neutral_vs_menu"] = measures["cost_vs_menu"] + measures["D_vs_menu"] / 2
            table = {}
            for key, x in measures.items():
                intervals = np.quantile(x[draws].mean(1), [0.025, 0.975], axis=0)
                table[key] = np.column_stack((x.mean(0), intervals.T)).tolist()
            out[group][case] = table
    return out


def read(path=SOURCE):
    doc = json.loads(gzip.decompress(path.read_bytes()))
    checked(doc)
    return doc


def publish(doc, path=SOURCE):
    checked(doc)
    tmp = path.with_suffix(".part")
    encoded = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    tmp.write_bytes(gzip.compress(encoded, compresslevel=6, mtime=0))
    if read(tmp) != doc:
        raise ValueError("Archive round trip changed the study")
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--publish", action="store_true", help="Run all fits and replace the checked archive")
    args = parser.parse_args()
    if args.publish:
        import torch

        torch.set_num_threads(1)
        runs = []
        for group_fits in FITS.values():
            for seed in group_fits:
                runs.append(run(seed, args.device, resume=args.resume))
                print(seed, runs[-1]["sha256"], flush=True)
        publish({"protocol": protocol(), "runs": runs})
    for cohort, table in summarize(read()).items():
        for name, row in table.items():
            print(cohort, name, {k: row[k][-1] for k in ("D", "cost", "history_gain", "cost_vs_live")})
