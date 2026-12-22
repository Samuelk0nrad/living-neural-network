"""Self-driven cable visits with a clean copy of each world and paired surprises."""

import argparse
import hashlib
import json
from functools import lru_cache
from itertools import product
from time import perf_counter

import numpy as np

from .. import worlds
from . import generate, replication, scenes, scoring, spec

FOLDER = spec.CACHE / "stress"
CASES = (*scoring.RULES, "fit-cross")
STEPS = 128
COUNT = 128
STREAM = 10021
SMOKE_COUNT = 16
SMOKE_STREAM = 10022
TWINS = ("outlier", "sensor-blip")
SHAMS = ("center", "shifted")
DELAYS = (20, 60)
NAMES = scenes.NAMES
TRACKS = ("true", "reported", "clean", "action", "clean_action")
LABELS = ("layout", "kind", "delay", "event", "signal", "evidence")


def paired(init, layout, *, smoke=False):
    """Make clean copies by delaying each scheduled change until after the visit."""
    n = SMOKE_COUNT if smoke else COUNT
    rng = np.random.default_rng([init, SMOKE_STREAM if smoke else STREAM, layout])
    scene = scenes.Scene(rng, n, layout, worlds.HOLDOUT, stress=True)
    paired_scene = scene.fork(np.tile(np.arange(n), 2))
    paired_scene.event[n:] = STEPS + 1
    return paired_scene, rng


def _draws(scene):
    """Fingerprint exogenous state and append each proposed menu during the visit."""
    arrays = {
        prefix + key: value
        for prefix, obj in (("scene", scene), ("cable", scene.body))
        for key, value in vars(obj).items()
        if isinstance(value, np.ndarray)
    }
    return hashlib.sha256(generate.digest(arrays).encode())


@lru_cache(maxsize=64)
def _schedule(init, layout, smoke):
    """Regenerate the expected world and proposal fingerprints without a controller."""
    scene, rng = paired(init, layout, smoke=smoke)
    n = scene.body.count // 2
    digest = _draws(scene)
    for t in range(STEPS):
        digest.update(scenes.proposals(rng, n, scene.body.motors, t).tobytes())
    return digest.hexdigest(), scene.kind[:n], 20 * scene.body._delay[:n, 0], scene.event[:n]


def _witness(i, j, *values):
    """An identical observable prefix must lead to identical forecasts and actions."""
    for data in values:
        if not np.array_equal(data[i], data[j]):
            raise ValueError("A controller distinguished worlds before its observations differed")


def rollout(net, rule, init, layout, *, device, smoke=False):
    """Run both copies under the same controller. Timing and labels stay outside the agent."""
    import torch

    from .batched import BatchAgent

    scene, rng = paired(init, layout, smoke=smoke)
    draws = _draws(scene)
    n = scene.body.count // 2
    rows = np.arange(2 * n)
    event = scene.event[:n]
    twin = 2 * np.flatnonzero(np.isin(scene.kind[:n:2], TWINS))
    # First action that can see a difference. STEPS marks no evidence in time to act.
    compared = np.concatenate((np.arange(n), twin))
    control = np.concatenate((np.arange(n, 2 * n), twin + 1))
    first = np.full(len(compared), STEPS, dtype=np.int16)
    true = np.empty((n, STEPS))
    reported = np.empty_like(true)
    clean = np.empty_like(true)
    action = np.empty((2 * n, STEPS), dtype=np.int8)
    _witness(compared, control, scene.body.observation)
    with torch.inference_mode():
        agent = BatchAgent(net, scene.body.observation, scene.body.motors, device)
        for t in range(STEPS):
            options = scenes.proposals(rng, n, scene.body.motors, t)
            draws.update(options.tobytes())
            proposals = np.concatenate((options, options))
            menu = agent.forecast(proposals)
            scores = rule.scores(agent.history, menu)
            if not np.isfinite(scores[menu[:, :, 0] > 0]).all():
                raise ValueError("Non-finite score for an available command")
            idx = scoring.choose(menu, scores)
            still_same = first > t
            i, j = compared[still_same], control[still_same]
            _witness(i, j, proposals, agent.history, menu, scores, idx)
            action[:, t] = idx
            obs, report, reward = scene.step(proposals[rows, idx])
            if not np.array_equal(report[n:], reward[n:]):
                raise ValueError("An unperturbed copy supplied false feedback")
            true[:, t], reported[:, t], clean[:, t] = reward[:n], report[:n], reward[n:]
            different = (report[i] != report[j]) | (obs[i] != obs[j]).any(1)
            first[np.flatnonzero(still_same)[different]] = t + 1
            agent.observe(idx, obs, report)

    # Reward and sensor twins have one identical surprise before they can diverge.
    # Other interventions are compared with the first evidence versus the clean copy.
    signal = first[:n]
    evidence = signal.copy()
    evidence[twin] = evidence[twin + 1] = first[n:]
    return {
        "layout": np.full(n, layout, dtype=np.int8),
        "kind": np.array([NAMES.index(k) for k in scene.kind[:n]], dtype=np.int8),
        "delay": (20 * scene.body._delay[:n, 0]).astype(np.int8),
        "event": event.astype(np.int16),
        "signal": signal,
        "evidence": evidence,
        "true": true,
        "reported": reported,
        "clean": clean,
        "action": action[:n],
        "clean_action": action[n:],
    }, draws.hexdigest()


def validate(data, *, smoke=False):
    """Check observable timing, agreement, padding, corruption windows and coverage offline."""
    n = SMOKE_COUNT if smoke else COUNT
    rows = n * len(scenes.STRESS)
    if set(data) != set(TRACKS + LABELS):
        raise ValueError("Unexpected stress record fields")
    for key, a in data.items():
        shape = (rows, STEPS) if key in TRACKS else (rows,)
        numeric = "f" if key in ("true", "reported", "clean") else "iu"
        if a.shape != shape or a.dtype.kind not in numeric or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} in stress record")
    if not np.array_equal(data["layout"], np.repeat(np.arange(len(scenes.STRESS)), n)):
        raise ValueError("Unexpected port layout coverage")
    if not np.isin(data["delay"], DELAYS).all() or not np.isin(data["kind"], np.arange(len(NAMES))).all():
        raise ValueError("Unknown motor delay or intervention")
    names = np.array(NAMES)[data["kind"]]
    pairs = sorted(scenes.PAIRS * (n // (2 * len(scenes.PAIRS))))
    for group in names.reshape(-1, n):
        if sorted(zip(group[::2], group[1::2], strict=True)) != pairs:
            raise ValueError("Unbalanced intervention pairs")
    event, signal, evidence = (data[key] for key in ("event", "signal", "evidence"))
    if not np.isin(event, np.arange(16, 36)).all() or any(
        not np.array_equal(z[::2], z[1::2]) for z in (event, data["delay"])
    ):
        raise ValueError("Unpaired or invalid event schedule")
    if any(((a <= event) | (a > STEPS)).any() for a in (signal, evidence)):
        raise ValueError("An observation preceded the change")
    t = np.arange(STEPS)
    for key in ("action", "clean_action"):
        if ((data[key] < 0) | (data[key] >= 19 + 2 * (t % 2))).any():
            raise ValueError("Command outside the offered menu")
    sham = np.isin(names, SHAMS)
    if (signal[sham] != STEPS).any() or np.any((data["action"] != data["clean_action"]) & (t < signal[:, None])):
        raise ValueError("Different actions before an observable intervention")
    same_truth = (t < event[:, None]) | sham[:, None]
    same_actions = np.logical_and.accumulate(data["action"] == data["clean_action"], axis=1)
    corrupted = np.isin(names, ("outlier", "noise", "sensor-blip", "sensor-shift"))
    same_truth |= same_actions & corrupted[:, None]
    if np.any((data["true"] != data["clean"]) & same_truth):
        raise ValueError("Clean baseline did not match before the intervention")
    age = t - event[:, None]
    corrupt = ((names == "outlier")[:, None] & (age == 0)) | ((names == "noise")[:, None] & (age >= 0) & (age < 12))
    if np.any((data["true"] != data["reported"]) & ~corrupt):
        raise ValueError("Incorrect reward outside a reporting intervention")
    if any((np.abs(data[k]) > 1).any() for k in ("true", "clean", "reported")):
        raise ValueError("Reward outside the simulator range")
    twin = 2 * np.flatnonzero(np.isin(names[::2], TWINS))
    if (evidence[twin] < event[twin] + 2).any() or not np.array_equal(evidence[twin], evidence[twin + 1]):
        raise ValueError("Different evidence before the second observation")
    other = np.ones(rows, dtype=bool)
    other[twin] = other[twin + 1] = False
    if not np.array_equal(signal[other], evidence[other]):
        raise ValueError("Unexpected evidence reference")
    for key, lag in (("action", 0), ("reported", 1)):
        if np.any((data[key][twin] != data[key][twin + 1]) & (t + lag < evidence[twin, None])):
            raise ValueError("Twin histories diverged before distinguishing evidence")


def coverage(data):
    names = np.array(NAMES)[data["kind"]]
    pairs = np.isin(names, TWINS)
    return {
        "visits": len(names),
        "controls": len(names),
        "decisions": len(names) * STEPS,
        "proposals": len(names) * STEPS * 20,
        "twins": int(pairs.sum()),
        "uninformative_twins": int((pairs & (data["evidence"] == STEPS)).sum()),
        "twin_checks": int(data["evidence"][pairs].sum()),
        "clean_checks": int(data["signal"].sum()),
        "by_kind": {k: int((names == k).sum()) for k in NAMES},
        "by_delay": {str(k): int((data["delay"] == k).sum()) for k in DELAYS},
    }


def summarize(data, *, kind=None, layout=None, delay=None):
    """Average visits equally, even if the change occurs at different times."""
    select = np.ones(len(data["kind"]), dtype=bool)
    if kind is not None:
        select &= data["kind"] == NAMES.index(kind)
    if layout is not None:
        select &= data["layout"] == layout
    if delay is not None:
        select &= data["delay"] == delay
    if not select.any():
        raise ValueError("Empty group of stress visits")
    event, signal, evidence = (data[k][select] for k in ("event", "signal", "evidence"))
    true, clean, reported = (data[k][select] for k in ("true", "clean", "reported"))
    changed = data["action"][select] != data["clean_action"][select]
    rows = np.arange(len(event))

    def window(series, start, length):
        return series[rows[:, None], start[:, None] + np.arange(length)].mean(1)

    # A lag of 1 is the first action after the event. The change itself
    # happened during action 0, already committed before observing anything.
    first = event + 1
    effect1 = clean[rows, first] - true[rows, first]
    effect8 = window(clean - true, first, 8)
    response8 = window(changed, first, 8)
    late = window(true, event + 32, 32)
    late_clean = window(clean, event + 32, 32)
    complete = evidence + 8 <= event + 32

    def after(series):
        return series[rows[complete, None], evidence[complete, None] + np.arange(8)].mean(1)

    def avg(a):
        return float(a.mean()) if a.size else None

    early, early_clean = after(true), after(clean)
    return {
        "n": len(rows),
        "informative": int((evidence < STEPS).sum()),
        "early_n": int(complete.sum()),
        "signal_n": int((signal < STEPS).sum()),
        "visible1": int((signal == first).sum()),
        "true": avg(true),
        "reported": avg(reported),
        "clean": avg(clean),
        "pre": avg(window(true, event - 8, 8)),
        "report_error": avg(window(np.abs(reported - true), event, 12)),
        "post": avg(window(true, first, 64)),
        "post_reported": avg(window(reported, first, 64)),
        "post_clean": avg(window(clean, first, 64)),
        "early": avg(early),
        "early_clean": avg(early_clean),
        "late": avg(late),
        "late_clean": avg(late_clean),
        "late_paired": avg(late[complete]),
        "late_paired_clean": avg(late_clean[complete]),
        "recovery": avg(late[complete] - early),
        "recovery_clean": avg(late_clean[complete] - early_clean),
        "change1": avg(changed[rows, first]),
        "cost1": avg(effect1),
        "harmed1": avg(changed[rows, first] & (effect1 > 0)),
        "change8": avg(response8),
        "cost8": avg(effect8),
        "harmed8": avg((response8 > 0) & (effect8 > 0)),
    }


def summary(data):
    return {
        "all": summarize(data),
        "by_kind": {k: summarize(data, kind=k) for k in NAMES},
        "by_layout": {str(k): summarize(data, layout=k) for k in range(len(scenes.STRESS))},
        "by_delay": {str(k): summarize(data, delay=k) for k in DELAYS},
    }


def path(init, case, *, device="cuda", smoke=False):
    repeat = init in replication.P.INITS
    valid = case in replication.CASES if repeat else (init in spec.FITS and case in CASES)
    if not valid or device not in ("cpu", "cuda"):
        raise ValueError("Unregistered fit, controller or device")
    root = replication.CACHE / "stress" if repeat else FOLDER
    folder = root / f"smoke-{device}" if smoke else root
    return folder / str(init) / (case + ".npz")


def _controller(init, case):
    if init in replication.P.INITS:
        net, digest = replication.base(init)
        if case == "original":
            return net, scoring.Rule(case, {}), digest, digest
        rule, key, _ = replication.load(init, case, digest)
        return net, rule, digest, key
    net, digest = spec.base(init, "fit-cross" if case == "fit-cross" else "original")
    rule, key = scoring.load(init, "original" if case == "fit-cross" else case, digest)
    return net, rule, digest, key


def _settings(init, case, smoke, device, base, key):
    return {
        "version": 1,
        "init": init,
        "case": case,
        "base": base,
        "controller": key,
        "device": device,
        "smoke": smoke,
        "stream": SMOKE_STREAM if smoke else STREAM,
        "count": SMOKE_COUNT if smoke else COUNT,
        "steps": STEPS,
        "family": worlds.HOLDOUT,
        "layouts": [list(x) for x in scenes.STRESS],
        "names": list(NAMES),
    }


def load(init, case, *, device="cuda", smoke=False):
    """Verify controller, raw arrays and recomputed summary, without loading PyTorch."""
    file = path(init, case, device=device, smoke=smoke)
    metadata = json.loads(file.with_suffix(".json").read_text())
    _, _, base, key = _controller(init, case)
    if metadata["settings"] != _settings(init, case, smoke, device, base, key):
        raise ValueError("Different controller, device or stress protocol")
    with np.load(file, allow_pickle=False) as archive:
        data = dict(archive)
    if generate.digest(data) != metadata["sha256"]:
        raise ValueError("Changed stress record")
    validate(data, smoke=smoke)
    names = np.array(NAMES)[data["kind"]]
    for j in range(len(scenes.STRESS)):
        digest, expected, delays, events = _schedule(init, j, smoke)
        subset = data["layout"] == j
        if metadata["draws"][j] != digest or any(
            not np.array_equal(a[subset], b)
            for a, b in ((names, expected), (data["delay"], delays), (data["event"], events))
        ):
            raise ValueError("Stress visit used different draws or mislabeled events")
    if case == "prior":
        fixed = np.isin(names, ("outlier", "reversal", "noise", "drift"))
        if not np.array_equal(data["action"][fixed], data["clean_action"][fixed]):
            raise ValueError("The prior-only method used reported reward")
    if metadata["coverage"] != coverage(data) or metadata["summary"] != summary(data):
        raise ValueError("Inconsistent stress summary")
    return data, metadata


def run(init, case, *, device="cuda", smoke=False, resume=False):
    file = path(init, case, smoke=smoke, device=device)
    if resume and file.exists() and file.with_suffix(".json").exists():
        return load(init, case, device=device, smoke=smoke)[1]
    start = perf_counter()
    net, rule, base, key = _controller(init, case)
    layouts, draws = zip(
        *(rollout(net, rule, init, j, device=device, smoke=smoke) for j in range(len(scenes.STRESS))), strict=True
    )
    data = {k: np.concatenate([d[k] for d in layouts]) for k in layouts[0]}
    validate(data, smoke=smoke)
    meta = {
        "settings": _settings(init, case, smoke, device, base, key),
        "draws": list(draws),
        "sha256": generate.digest(data),
        "coverage": coverage(data),
        "summary": summary(data),
        "seconds": perf_counter() - start,
    }
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(file)
    tmp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(file.with_suffix(".json"))
    return load(init, case, device=device, smoke=smoke)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Use the independent replication")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--inits", nargs="+", type=int)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Separate test draws and cache at one eighth size")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    schedules = {}
    cohort, methods = (replication.P.INITS, replication.CASES) if args.repeat else (spec.FITS, CASES)
    if not set(args.inits or cohort) <= set(cohort) or not set(args.cases or methods) <= set(methods):
        parser.error("Use only models and starts from one cohort")
    for seed, name in product(args.inits or cohort, args.cases or methods):
        record = run(seed, name, device=args.device, smoke=args.smoke, resume=args.resume)
        if schedules.setdefault(seed, record["draws"]) != record["draws"]:
            raise ValueError("Different worlds or proposals across controllers")
        print(seed, name, record["sha256"], round(record["seconds"], 2), "s", flush=True)
