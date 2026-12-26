"""Portable development screens from local_compare --raw. Checking a file never replays a model."""

import argparse
import gzip
import hashlib
import io
import json
import math
import re
import zlib
from pathlib import Path

FORMAT = "loop-local-screen-v1"
# Freeze the CLI validation panel independently of the evolving Torch training classes.
SHAPES = [
    {"family": family, "sensors": sensors, "motors": motors}
    for family, sensors, motors in (
        ("base", 7, 3),
        ("mechanism", 5, 2),
        ("arm", 9, 3),
        ("flight", 8, 2),
        ("thrust", 14, 4),
    )
]
FAMILIES = [s["family"] for s in SHAPES]
REWARDS = ("mean", "first", "last")
METRICS = REWARDS + ("power", "first_power", "last_power", "roughness", "first_roughness", "last_roughness")
TESTS = ("single", "multi", "change")
PULSE = {
    "pattern": "white",
    "single": "+/-0.7 on each motor separately, others zero",
    "multi": "next stream command versus its negative, bodies with at least two motors",
    "change": "sensor change under the next stream command relative to the current reading",
    "timing": "after history transitions, hold each branch for horizon 40 ms steps",
    "pooling": "pool scalar readings, weight direction by absolute effect, give ties half credit",
    "skill": "1 - squared error / squared target, null for zero target energy",
    "gain": "predicted RMS / actual RMS",
}
CONTROL = {
    "step_ms": 40,
    "pooling": "equal weight per start, in shape order then batch order",
    "reward": "mean physical reward over the whole life, first quarter and last quarter",
    "power": "mean squared command across motors and steps",
    "roughness": "mean squared change from the previous command, starting from zero",
    "no_action": "zero commands from the same starts with the same exogenous draws",
}


def course(families, windows, coaching, *, steps, goals, augmented, unrelated, restart=False, event="none"):
    """Check the visit schedule without importing training code or allocating one entry per step."""
    n = len(families)
    if not all(isinstance(v, (list, tuple)) and (not v or len(v) == n) for v in (windows, coaching)):
        raise ValueError("Provide one visit length and teaching flag per goal training shape")
    if any(type(x) is not int or x < 1 or x > goals for x in windows):
        raise ValueError("Invalid number of training windows")
    if any(type(x) is not bool for x in coaching):
        raise ValueError("The teaching mask must contain booleans")
    if type(restart) is not bool or (restart and (not any(x > 1 for x in windows) or event != "none")):
        raise ValueError("Restart comparison requires a multi-window visit with fixed wiring")
    layout = zip(families, windows or (1,) * n, coaching or (True,) * n, strict=True)
    pattern = []
    for i, (family, size, coach) in enumerate(layout):
        if size > 1:
            if family not in ("flight", "cold", "cold_clutter", "arm"):
                raise ValueError("This simulator does not support continuing an interrupted visit")
            if steps % 2 or augmented or unrelated:
                raise ValueError(
                    "Continued visits require even windows and uninterrupted sensor, motor and state history"
                )
        pattern.append((i, size, coach))
    return tuple(pattern)


def _require(ok, label):
    if not ok:
        raise ValueError(f"Invalid screen {label}")


def _keys(data, expected, label):
    _require(isinstance(data, dict) and data.keys() == set(expected), label)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _close(value, expected, label):
    _require(_number(value) and math.isclose(value, expected, rel_tol=1e-11, abs_tol=1e-13), label)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _original(data):
    """Reconstruct the bytes emitted by local_study.write, including the final LF."""
    return (json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()


def _pairs(items):
    result = dict(items)
    _require(len(result) == len(items), "duplicate JSON key")
    return result


def _parse(data):
    return json.loads(data, object_pairs_hook=_pairs)


def replay_boundary(goals, windows):
    """Stop only between complete visits. The selection used the full visit score."""
    remaining = goals % sum(windows)
    for n in windows:
        if remaining == 0:
            return True
        remaining -= n
    return False


def replay_receipt(seed, shape, steps, returns, tape_sha256):
    left, right = returns
    selected = [int(a < b or (a == b and i % 2)) for i, (a, b) in enumerate(zip(left, right, strict=True))]
    record = {
        "seed": seed,
        "shape": shape,
        "steps": steps,
        "returns": returns,
        "source_means": [math.fsum(row) / len(row) for row in returns],
        "older": selected.count(0),
        "ties": sum(a == b for a, b in zip(left, right, strict=True)),
        "tape_sha256": tape_sha256,
    }
    # The digest covers all packet bytes through their own digest and also the
    # last return, which is not part of any packet, and the actual selection.
    return record | {"sha256": _sha(_original(record) + bytes(selected))}


def _replay(manifest, cfg):
    count = cfg.get("replay_count", 0)
    _require(_integer(count) and bool(count) == any(lesson.get("replay") for lesson in cfg["lessons"]), "replay count")
    for lesson in cfg["lessons"]:
        weight = lesson.get("replay", 0)
        _require(
            _number(weight)
            and weight >= 0
            and lesson.get("replay_source", "better") in ("better", "older", "recent", "either", "shifted", "pooled"),
            "history replay lesson",
        )
    if not count:
        _require("replay" not in manifest, "unexpected replay receipt")
        return
    _require(
        not (
            count % 2
            or count % cfg["batch"]
            or cfg["pre"]
            or cfg.get("restart_windows")
            or any(cfg.get("extra_readings", []))
        )
        and cfg["goals"]
        and manifest["parent"] is not None,
        "replay schedule",
    )
    info = manifest.get("replay")
    _require(isinstance(info, dict), "replay receipt")
    _keys(info, ("previous", "records"), "replay receipt")
    older = info["previous"]
    _keys(older, ("sha256", "seed", "step"), "previous checkpoint")
    _require(
        _integer(older["seed"])
        and _integer(older["step"])
        and re.fullmatch("[0-9a-f]{64}", older["sha256"])
        and older["sha256"] != manifest["parent"]["sha256"],
        "previous checkpoint",
    )
    shapes = cfg.get("goal_shapes") or cfg["shapes"]
    windows = cfg.get("windows") or [1] * len(shapes)
    _require(replay_boundary(cfg["goals"], windows), "complete replay visits")
    unique = dict.fromkeys((s["family"], s["sensors"], s["motors"], n) for s, n in zip(shapes, windows, strict=True))
    _require(isinstance(info["records"], list) and len(info["records"]) == len(unique), "replay inventory")
    for i, ((family, sensors, motors, windows), row) in enumerate(zip(unique, info["records"], strict=True)):
        _keys(
            row,
            ("seed", "shape", "steps", "source_means", "returns", "older", "ties", "tape_sha256", "sha256"),
            "replay record",
        )
        values = row["returns"]
        _require(
            isinstance(values, list)
            and len(values) == 2
            and all(isinstance(v, list) and len(v) == count and all(_number(x) for x in v) for v in values)
            and isinstance(row["tape_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", row["tape_sha256"]),
            "replay values",
        )
        expected = replay_receipt(
            cfg["seed"] + 50_000_000 + i, [family, sensors, motors], cfg["steps"] * windows, values, row["tape_sha256"]
        )
        _require(_original(row) == _original(expected), "replay record")


def _study(manifest):
    cfg = manifest["study"]
    # Check shared invariants while retaining the exact fields recorded in each run.
    # Constructing today's Study or Lesson would silently insert newer defaults.
    for key, lower in (
        ("seed", 0),
        ("pre", 0),
        ("goals", 0),
        ("width", 1),
        ("batch", 2),
        ("steps", 4),
        ("stride", 1),
        ("horizon", 1),
        ("tape_extra", 0),
    ):
        _require(_integer(cfg[key], lower), f"training {key}")
    schedule, ramp = cfg.get("schedule", 0), cfg.get("ramp", 0)
    _require(isinstance(cfg.get("factored", False), bool), "training arithmetic")
    attention = cfg.get("attention", 1)
    _require(_integer(attention) and attention in (1, 2), "attention mode")
    _require(_integer(schedule) and _integer(ramp), "goal schedule")
    _require(not schedule or 0 < cfg["goals"] <= schedule, "goal prefix")
    _require(not ramp or 2 <= ramp <= (schedule or cfg["goals"]), "rate ramp")
    event = cfg.get("event", "none")
    _require(
        event == "none"
        or (
            cfg["batch"] % 2 == 0
            and re.fullmatch(
                "sensor-(steady|swap|reverse|gain)|motor-(steady|swap|reverse|strength)|change-(steady|reverse|delay|gain|mixed)",
                event,
            )
        ),
        "physical change",
    )
    extras = cfg.get("extra_readings", [0, 0, 0])
    _require(
        isinstance(extras, list)
        and len(extras) in (3, 4, 5)
        and (len(extras) < 5 or extras[4] in (0, 4, 12, 26))
        and all(_integer(v) for v in extras)
        and (not extras[0] or cfg["batch"] >= (2 if event == "none" else 4))
        and _integer(cfg.get("extra_period", 1), 1),
        "extra readings",
    )
    teacher_horizon, teacher_stride = cfg.get("teacher_horizon", 16), cfg.get("teacher_stride", 8)
    _require(_integer(teacher_horizon, 1) and _integer(teacher_stride, 1), "teaching times")
    _require(_integer(cfg.get("teacher_iterations", 1), 1), "number of teaching updates")
    refresh = cfg.get("refresh_horizon", 0)
    ticks = cfg.get("held_ticks", [])
    _require(
        isinstance(ticks, list) and all(_integer(t, 1) for t in ticks) and ticks == sorted(set(ticks)), "durations"
    )
    if ticks:
        _require(ticks[-1] <= cfg["tape_extra"] + 1 and cfg["horizon"] == 1 and refresh in (0, 1), "duration limits")
    _require(_integer(refresh) and refresh <= cfg["tape_extra"] + 1, "refresh horizon")
    _require(cfg["horizon"] <= cfg["tape_extra"] + 1 and cfg["stride"] <= cfg["steps"], "training horizon or stride")
    _require(cfg["pattern"] in ("white", "balanced", "mixed", "smooth", "hold", "renew"), "training pattern")
    for key in ("pre_rate", "goal_rate", "clip", "bound"):
        _require(_number(cfg[key]) and cfg[key] > 0, f"training {key}")
    _require(isinstance(cfg["shapes"], list) and cfg["shapes"], "training shapes")
    for shape in cfg["shapes"] + cfg.get("goal_shapes", []):
        _require(
            shape["family"] in (*FAMILIES, "hidden", "rotor", "ranges", "station", "cold", "cold_clutter")
            and all(_integer(shape[k], 1) for k in ("sensors", "motors")),
            "training shape",
        )
        if shape["family"] in ("cold", "cold_clutter"):
            _require(shape["sensors"] in (12, 38) and shape["motors"] == 4, "cold launch shape")
        if shape["family"] == "flight":
            _require((shape["sensors"], shape["motors"]) == (8, 2), "flight shape")
        if shape["family"] in ("base", "hidden"):
            _require(shape["sensors"] <= 12, "planar sensor count")
        if shape["family"] in ("rotor", "ranges", "station"):
            low = 14 if shape["family"] in ("ranges", "station") else 12
            _require(low <= shape["sensors"] <= 38 and 4 <= shape["motors"] <= 6, "rotor shape")
    readout = {}
    if any(lesson.get("event_credit", "") for lesson in cfg["lessons"]):
        excluded = (
            "refresh",
            "power",
            "smooth",
            "packet",
            "wrong_history",
            "prefix",
            "differential",
            "teacher",
            "jitter",
            "imitate",
            "recovery",
            "replay",
        )
        _require(
            event != "none" and cfg["goals"] and not any(lane.get(k) for lane in cfg["lessons"] for k in excluded),
            "event credit comparison",
        )
    four = any(lesson.get("corners", False) for lesson in cfg["lessons"])
    if four:
        _require(
            cfg["pre"]
            and cfg.get("held_ticks")
            and all(s["motors"] >= 2 for s in cfg["shapes"])
            and manifest["metrics"]["physics"]
            == ["loss", "mean_error", "main_error", "mixed_objective", "gradient_norm"],
            "four-command schedule",
        )
    for lesson in cfg["lessons"]:
        name = lesson["name"]
        _require(name.replace("_", "").isalnum() and name not in readout, "lesson name")
        _require(all(isinstance(lesson[k], bool) for k in ("couple", "exchange")), "lesson controls")
        for key in ("scale", "twin", "effect", "relative", "feedback", "power", "smooth", "late", "refresh"):
            _require(_number(lesson[key]) and lesson[key] >= 0, f"lesson {key}")
        for key in ("imitate", "recovery"):
            weight = lesson.get(key, 0)
            _require(_number(weight) and weight >= 0, f"lesson {key}")
            if weight:
                _require(
                    event in ("motor-steady", "motor-reverse", "motor-swap") and not any(extras) and cfg["goals"],
                    "command copying requires paired reversible motor coordinates",
                )
        _require(max(lesson[k] for k in ("twin", "relative", "late")) <= 1, "lesson mixture")
        _require(lesson.get("event_credit", "") in ("", "early", "later", "uniform"), "event credit window")
        mixed = lesson.get("interaction", 1.0)
        balanced = lesson.get("balanced", False)
        _require(
            lesson.get("corners", False) is four
            and type(balanced) is bool
            and _number(mixed)
            and mixed >= 0
            and (four or (not balanced and mixed == 1))
            and (not four or not any(lesson.get(k) for k in ("exchange", "twin", "feedback", "compress", "read_only"))),
            "four-command loss",
        )
        probe = lesson.get("read_only", False)
        compression = lesson.get("compress", 0)
        wrong = lesson.get("wrong_history", 0)
        _require(_number(wrong) and 0 <= wrong <= 1 and (not wrong or cfg["batch"] % 4 == 0), "history mixture")
        prefix = lesson.get("prefix", 0)
        _require(_number(prefix) and 0 <= prefix <= 1, "random action prefix")
        packet = lesson.get("packet", 0)
        _require(_number(packet) and packet >= 0, "packet cost")
        _require(
            lesson.get("priority", "") in ("", "delay", "shifted_delay", "difficulty", "shifted_difficulty"),
            "training priority",
        )
        differential = lesson.get("differential", 0)
        _require(_number(differential) and differential >= 0, "differential weight")
        weight, jitter = lesson.get("teacher", 0), lesson.get("jitter", 0)
        _require(_number(jitter) and 0 <= jitter <= 1, "training command jitter")
        _require(_number(weight) and weight >= 0, "teaching weight")
        taper = lesson.get("fade_teacher", 0)
        _require(_number(taper) and 0 <= taper <= 1 and (not taper or weight > 0), "teaching schedule")
        _require(
            not weight or (cfg["goals"] and teacher_horizon + teacher_stride - 1 <= cfg["steps"]), "teaching window"
        )
        for control in ("rotate_teacher", "center_teacher"):
            flag = lesson.get(control, False)
            _require(isinstance(flag, bool) and (not flag or weight), "teacher control")
        _require(isinstance(probe, bool) and (not probe or lesson["refresh"]), "read control")
        _require(_number(compression) and compression >= 0 and (not compression or lesson["effect"]), "compression")
        readout[name] = "joint" if lesson["couple"] else "single"
    course(
        [s["family"] for s in cfg.get("goal_shapes") or cfg["shapes"]],
        cfg.get("windows", []),
        cfg.get("coached", []),
        steps=cfg["steps"],
        goals=cfg["goals"],
        augmented=any(extras),
        unrelated=any(lesson.get("wrong_history", 0) for lesson in cfg["lessons"]),
        restart=cfg.get("restart_windows", False),
        event=event,
    )
    stages = [s for s, n in (("physics", cfg["pre"]), ("control", cfg["goals"])) if n]
    _require(stages and readout, "empty study")
    _require(_integer(manifest["report"], 1) and isinstance(manifest["graph"], bool), "training schedule")
    _require(
        manifest["device"] in ("cpu", "cuda") and (not manifest["graph"] or manifest["device"] == "cuda"),
        "training device",
    )
    _require(all(isinstance(manifest[k], str) and manifest[k] for k in ("torch", "optimizer")), "training provenance")
    for stage in stages:
        metrics = manifest["metrics"][stage]
        _require(
            isinstance(metrics, list) and len(metrics) == 5 and all(isinstance(m, str) and m for m in metrics),
            "training metrics",
        )
    parent = manifest["parent"]
    if parent is not None:
        _keys(parent, ("sha256", "seed", "step"), "parent")
        _require(
            _integer(parent["seed"]) and _integer(parent["step"]) and re.fullmatch("[0-9a-f]{64}", parent["sha256"]),
            "parent identity",
        )
    _replay(manifest, cfg)
    files = manifest["files"]
    _keys(files, (f"{s}-{name}.npz" for s in stages for name in readout), "endpoint inventory")
    _require(all(re.fullmatch("[0-9a-f]{64}", h) for h in files.values()), "endpoint digest")
    return stages, readout


def _endpoints(folder, manifest, stages, names):
    # Only the writer needs NumPy. Check the same bytes we hash, without constructing a training model.
    from . import policy

    cfg, files = manifest["study"], manifest["files"]
    _require({p.name for p in folder.glob("*.npz")} == files.keys(), "checkpoint inventory")
    _require((folder / "plan.json").read_bytes() == _original(manifest | {"files": {}}), "training plan")
    expected = {k: cfg[k] for k in ("seed", "width", "batch", "steps", "bound")}
    expected.update(
        pretrain=cfg["pre"],
        updates=cfg["goals"],
        lr=cfg["goal_rate"],
        attention=cfg.get("attention", 1),
        change=40,
        fast=1,
        sensors=cfg["shapes"][0]["sensors"],
        motors=cfg["shapes"][0]["motors"],
    )
    seen, boundaries = {}, []
    for stage, count, offset in (("physics", cfg["pre"], 0), ("control", cfg["goals"], cfg["pre"])):
        path = folder / f"{stage}.json"
        if stage not in stages:
            _require(not path.exists(), "unscheduled endpoint")
            continue
        interval = manifest["report"]
        boundaries.extend(range(offset + interval, offset + count, interval))
        boundaries.append(offset + count)
        for name in names:
            key = f"{stage}-{name}.npz"
            data = (folder / key).read_bytes()
            seen[key] = _sha(data)
            _require(seen[key] == files[key], f"checkpoint digest for {key}")
            _, meta = policy.load(io.BytesIO(data))
            _require(all(meta["recipe"][k] == v for k, v in expected.items()), f"checkpoint recipe for {key}")
            _require(meta.get("source") == manifest["parent"] and meta["step"] == boundaries[-1], f"lineage for {key}")
            history = meta["history"]
            _require(
                [r[0] for r in history] == boundaries and all(len(r) == 6 and all(map(_number, r)) for r in history),
                f"history for {key}",
            )
        _require(path.read_bytes() == _original(manifest | {"files": seen}), f"{stage} manifest")


def _panel(data, names):
    _keys(data["by_lesson"], names, "lesson inventory")
    _keys(data["by_family"], FAMILIES, "family inventory")
    for family in FAMILIES:
        _keys(data["by_family"][family], names, f"{family} lessons")


def _control(act, names, batch):
    _keys(act, ("protocol", "by_lesson", "by_family", "no_action", "raw"), "control results with --raw")
    _panel(act, names)
    raw, zero = act["raw"], act["no_action"]
    _keys(raw, ("by_lesson", "no_action"), "raw results")
    _keys(raw["by_lesson"], names, "raw lessons")
    _keys(zero, ("overall", "by_family"), "reference summaries")
    _keys(zero["by_family"], FAMILIES, "reference families")
    n = batch * len(FAMILIES)

    def verify(columns, overall, families, metrics):
        _keys(columns, metrics, "raw columns")
        for key, values in columns.items():
            _require(isinstance(values, list) and len(values) == n and all(map(_number, values)), f"raw {key}")
            if key not in REWARDS:
                _require(min(values) >= 0 and max(values) <= (1 if key.endswith("power") else 4), f"raw {key} range")

        def summary(row, start, count):
            _keys(row, ("finite", "starts", *METRICS), "control summary")
            _require(row["finite"] is True and _integer(row["starts"]) and row["starts"] == count, "control starts")
            for key in METRICS:
                # The reference omits its identically zero power and roughness columns.
                mean = math.fsum(columns[key][start : start + count]) / count if key in columns else 0
                _close(row[key], mean, f"control rollup for {key}")

        summary(overall, 0, n)
        for i, family in enumerate(FAMILIES):
            summary(families[family], i * batch, batch)

    verify(raw["no_action"], zero["overall"], zero["by_family"], REWARDS)
    for name in names:
        verify(
            raw["by_lesson"][name], act["by_lesson"][name], {f: act["by_family"][f][name] for f in FAMILIES}, METRICS
        )


def _score(row, count):
    _keys(
        row, ("count", "nonzero", "finite", "actual_rms", "predicted_rms", "direction", "skill", "gain"), "pulse score"
    )
    _require(row["finite"] is True and _integer(row["count"]) and row["count"] == count, "pulse count")
    _require(_integer(row["nonzero"]) and row["nonzero"] <= count, "pulse nonzero")
    actual, predicted = row["actual_rms"], row["predicted_rms"]
    _require(all(_number(x) and x >= 0 for x in (actual, predicted)), "pulse RMS")
    _require(bool(row["nonzero"]) == bool(actual), "pulse target energy")
    if actual:
        _require(_number(row["direction"]) and 0 <= row["direction"] <= 1, "pulse direction")
        _require(_number(row["skill"]) and row["skill"] <= 1, "pulse skill")
        _close(row["gain"], predicted / actual, "pulse gain")
        # Cauchy-Schwarz bounds the skill even without per-sensor predictions.
        gain = predicted / actual
        _require(abs(row["skill"] + gain**2) <= 2 * gain + 1e-12 * (1 + gain**2), "infeasible pulse skill")
    else:
        _require(all(row[k] is None for k in ("direction", "skill", "gain")), "undefined pulse ratios")


def _pooled(row, parts):
    _require(row["nonzero"] == sum(p["nonzero"] for p in parts), "pooled nonzero")
    for field in ("actual_rms", "predicted_rms"):
        energy = math.fsum(p["count"] * p[field] ** 2 for p in parts)
        _close(row[field], math.sqrt(energy / row["count"]), f"pooled {field}")
    if row["nonzero"]:
        # For a zero target, the squared prediction itself is the entire squared error.
        error = math.fsum(
            p["count"] * (p["actual_rms"] ** 2 * (1 - p["skill"]) if p["nonzero"] else p["predicted_rms"] ** 2)
            for p in parts
        )
        _close(row["skill"], 1 - error / (row["count"] * row["actual_rms"] ** 2), "pooled skill")
        # Absolute-effect weights are not reported, so only bounds are recoverable.
        directions = [p["direction"] for p in parts if p["nonzero"]]
        _require(min(directions) - 1e-13 <= row["direction"] <= max(directions) + 1e-13, "pooled direction")


def _pulse(data, names, batch, targets):
    _keys(data, ("protocol", "by_lesson", "by_family"), "pulse results")
    _panel(data, names)
    for name in names:
        families = [data["by_family"][family][name] for family in FAMILIES]
        rows = [*families, data["by_lesson"][name]]
        for row in rows:
            _keys(row, (*TESTS, "permuted"), "pulse tests")
            if batch > 1:
                _keys(row["permuted"], TESTS, "permuted tests")
            else:
                _require(row["permuted"] is None, "single-life permutation")
        for test in TESTS:
            counts = [batch * s["sensors"] * (s["motors"] if test == "single" else 1) for s in SHAPES]
            counts.append(sum(counts))
            for permuted in range(1 + (batch > 1)):
                scores = [(r["permuted"] if permuted else r)[test] for r in rows]
                for i, (score, count) in enumerate(zip(scores, counts, strict=True)):
                    _score(score, count)
                    # All stages, lessons and history controls saw the same physical labels.
                    target = score["nonzero"], score["actual_rms"]
                    previous = targets.setdefault((test, i), target)
                    # The pooled reduction can differ by one rounding step across SIMD lanes.
                    # Never relax the exact physical label checks for the component families.
                    pooled = (
                        i == len(families)
                        and target[0] == previous[0]
                        and abs(target[1] - previous[1]) <= 2 * math.ulp(previous[1])
                    )
                    _require(target == previous or pooled, "paired pulse targets")
                _pooled(scores[-1], scores[:-1])


def _validate(doc, folder=None):
    _keys(doc, ("format", "name", "manifest", "report", "report_sha256", "replay"), "archive fields")
    _require(
        doc["format"] == FORMAT and re.fullmatch(r"[\w.-]+", doc["name"]) and doc["name"] not in (".", ".."),
        "format or run name",
    )
    manifest, report, replay = doc["manifest"], doc["report"], doc["replay"]
    _require(report["source"] == _sha(_original(manifest)), "source manifest digest")
    _require(doc["report_sha256"] == _sha(_original(report)), "raw report digest")
    _require(_original(report["study"]) == _original(manifest["study"]), "study mismatch")
    stages, readout = _study(manifest)
    _keys(report, ("source", "study", *stages), "evaluation stages")
    _keys(replay, ("seed", "batch", "steps", "history", "device", "raw"), "replay arguments")
    seed, batch, steps, history = (replay[k] for k in ("seed", "batch", "steps", "history"))
    _require(_integer(seed) and _integer(batch, 1) and _integer(steps, 4) and _integer(history), "evaluation settings")
    _require(replay["raw"] is True and re.fullmatch(r"cpu|cuda(:[0-9]+)?", replay["device"]), "replay device or raw")
    common = {"device": replay["device"], "dtype": "torch.float32", "batch": batch, "shapes": SHAPES}
    ticks = report["study"].get("held_ticks", [])
    horizons = (1, report["study"]["horizon"], report["study"].get("refresh_horizon") or 1, *ticks)
    longest = max(horizons)
    targets = {h: {} for h in horizons}
    for stage in stages:
        results = report[stage]
        expected = {f"pulse{h}" for h in targets}
        if stage == "control":
            expected.add("act")
        _keys(results, expected, f"{stage} evaluations")
        for horizon, paired in targets.items():
            pulse = results[f"pulse{horizon}"]
            settings = dict(
                common | PULSE,
                seed=seed,
                history=history,
                horizon=horizon,
                readout=readout,
                tape_steps=history + max(8, longest),
                permuted="roll whole final hidden states by one life within each lesson" if batch > 1 else None,
            )
            if ticks and horizon != 1:
                settings["query_ticks"] = horizon
            _require(_original(pulse["protocol"]) == _original(settings), "pulse protocol")
            _pulse(pulse, readout, batch, paired)
        if stage == "control":
            settings = dict(common | CONTROL, seed=seed + 1, steps=steps, quarter=steps // 4)
            _require(_original(results["act"]["protocol"]) == _original(settings), "control protocol")
            _control(results["act"], readout, batch)
    if folder is not None:
        _endpoints(folder, manifest, stages, readout)


def _checked(doc, folder=None):
    try:
        _validate(doc, folder)
        data = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        # Study/Lesson may acquire new fields. Never include a local path in an extension.
        _require(not re.search(rb'"(?:/|[A-Za-z]:[\\/]|\\\\)', data), "absolute path")
        return data
    except (AttributeError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Malformed local screen: {exc}") from exc


def write(folder, raw, out, *, seed, batch, steps, history):
    """Check one completed sprint and its local_compare --raw JSON. Write a new gzip file."""
    folder, raw, out = map(Path, (folder, raw, out))
    manifest = (folder / "manifest.json").read_bytes()
    source = raw.read_bytes()
    report = _parse(source)
    _require(isinstance(report, dict) and report.get("source") == _sha(manifest), "report source")
    try:
        device = report["control" if "control" in report else "physics"]["pulse1"]["protocol"]["device"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing pulse1 evaluation protocol") from exc
    doc = {
        "format": FORMAT,
        "name": folder.name,
        "manifest": _parse(manifest),
        "report": report,
        "report_sha256": _sha(source),
        "replay": {"seed": seed, "batch": batch, "steps": steps, "history": history, "device": device, "raw": True},
    }
    encoded = gzip.compress(_checked(doc, folder), compresslevel=6, mtime=0)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as stream:
        stream.write(encoded)
    return doc


def load(path):
    """Check and return the archived evidence using only the standard library. No weights or replay."""
    try:
        doc = _parse(gzip.decompress(Path(path).read_bytes()))
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise ValueError("Invalid gzip screen archive") from exc
    _checked(doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("write", help="check the original files and archive one screen")
    pack.add_argument("folder", type=Path)
    pack.add_argument("raw", type=Path)
    pack.add_argument("--out", type=Path, required=True)
    for key in ("seed", "batch", "steps", "history"):
        pack.add_argument(f"--{key}", type=int, required=True)
    commands.add_parser("check", help="validate a portable archive offline").add_argument("path", type=Path)
    args = vars(parser.parse_args())
    doc = write(**args) if args.pop("command") == "write" else load(**args)
    print("Checked", doc["name"], doc["report_sha256"], "(no replay)")


if __name__ == "__main__":
    main()
