"""Validate and preserve results from the fixed four-device experiment without executing the payload.

The transport has a training and a score zip per completed job. Only records,
raw scores, launch arrays and selected checkpoints need to be published.
Validation and reporting use NumPy and the standard library, without Torch.
"""

import argparse
import io
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from . import cold_scan, four_duplicates, four_stats, policy, screen_archive
from .four_device import parents, study_plan
from .four_device.queue_four import encode, members, sha

ROOT = parents.ROOT / "four-device"
SOURCE = "04ed896c2c7cc3c267cfea465907996e3ed5a498"
PLAN_DIGEST = "f27d2cf529cede0e36e0a23bc0fa1196987b334c2d85d27e9ef11058ef7426f8"
# Values omitted from at least one plan entry by the released dataclasses.
# Newer defaults (including trajectory replay) must not enter this study.
STUDY = {
    "stride": 4,
    "horizon": 1,
    "tape_extra": 3,
    "refresh_horizon": 0,
    "held_ticks": [],
    "pattern": "white",
    "pre_rate": 0.003,
    "clip": 0.5,
    "bound": 4,
    "goal_shapes": [],
    "event": "none",
    "schedule": 0,
    "attention": 1,
    "extra_readings": [0, 0, 0],
    "extra_period": 1,
    "teacher_iterations": 1,
}
LESSON = {
    "scale": 1.0,
    "twin": 0.0,
    "effect": 0.0,
    "relative": 0.0,
    "feedback": 1.0,
    "couple": False,
    "exchange": False,
    "power": 0.0,
    "smooth": 0.0,
    "late": 0.0,
    "refresh": 0.0,
    "compress": 0.0,
    "read_only": False,
    "packet": 0.0,
    "wrong_history": 0.0,
    "prefix": 0.0,
    "differential": 0.0,
    "teacher": 0.0,
    "fade_teacher": 0.0,
    "rotate_teacher": False,
    "center_teacher": False,
    "jitter": 0.0,
}


def _require(ok, label):
    if not ok:
        raise ValueError(f"Four-device data failed validation ({label})")


def _json(path):
    return screen_archive._parse(path.read_bytes())


def plan():
    """Rebuild the signed-off plan, including the actual bytes of every parent."""
    jobs, queues, sources = {}, [[], [], [], []], {}
    for slot, key, path, config in study_plan.assignments():
        if path not in sources:
            sources[path] = sha((parents.ROOT / path).read_bytes())
        digest = sources[path]
        jobs[key] = {"parent": digest + ".npz", "parent_sha256": digest, "study": config}
        queues[slot].append(key)
    value = {"source": SOURCE, "parents": sources, "jobs": jobs, "queues": queues}
    _require(sha(screen_archive._original(value)) == PLAN_DIGEST, "release plan")
    return value


def _config(job):
    spec = STUDY | job["study"]
    return spec | {"lessons": [LESSON | x for x in spec["lessons"]]}


def _manifest(job, manifest):
    _require(encode(manifest["study"]) == encode(_config(job)), "treatment or training draws")
    _require(manifest["parent"]["sha256"] == job["parent_sha256"], "parent")
    _require(manifest["report"] == 128 and manifest["graph"] is True, "training protocol")
    return [l["name"] for l in job["study"]["lessons"]]


def _record(record, key, job, expected, field):
    _require(record["job"] == key and record["spec"] == sha(encode(job)), "job or specification")
    _require(set(record["digests"]) == set(expected), "bundle inventory")
    for name, digest in expected.items():
        _require(digest == record["digests"][name] and re.fullmatch("[0-9a-f]{64}", digest), name)
    value = record[field]
    _require(type(value) in (float, int) and math.isfinite(value) and value > 0, "duration")


def _lineage(key, job, train, score, doc, launches, flight_digest):
    """Recompute every stored payload digest except individually discarded checkpoints."""
    manifest = doc["manifest"]
    names = _manifest(job, manifest)
    _require(doc["name"] == key and doc["replay"] == {**parents.TRANSFER, "device": "cpu", "raw": True}, "screen")
    models = manifest["files"]
    expected = dict(models)
    original = screen_archive._original
    expected["manifest.json"] = expected["control.json"] = sha(original(manifest))
    expected["plan.json"] = sha(original(manifest | {"files": {}}))
    if job["study"]["pre"]:
        physics = {k: v for k, v in models.items() if k.startswith("physics-")}
        expected["physics.json"] = sha(original(manifest | {"files": physics}))
    _record(train, key, job, expected, "training_s")
    _require(manifest["torch"] == train["torch"], "training version")
    _require(score["training_record"] == sha(encode(train)) and score["models"] == models, "score lineage")
    meta = cold_scan.validate(launches)
    expected_panel = {
        **parents.FLIGHT,
        "models": names,
        "weights": [models["control-" + n + ".npz"] for n in names],
        "metrics": list(cold_scan.METRICS),
        "modes": ["own"],
        "channels": [12, 38],
        "torch": meta["torch"],
    }
    del expected_panel["tied"]
    _require(meta == expected_panel, "launch protocol or model order")
    scores = {
        "flight.npz": flight_digest,
        "flight.json": sha(original(list(cold_scan.summary(launches)))),
        "transfer.json": doc["report_sha256"],
    }
    _record(score, key, job, scores, "scoring_s")


def _panel(path):
    data = path.read_bytes()
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        _require(sorted(archive.files) == ["panel", "values", "wiring"], "launch members")
        return dict(archive), sha(data)


def _expected_pairs(a):
    """Check physical draws independently of predictions from any control policy."""
    pulse = a["pulse1"]
    protocol = pulse["protocol"]
    for field in ("seed", "batch", "history"):
        _require(protocol[field] == parents.TRANSFER[field], f"pulse {field}")
    _require(protocol["tape_steps"] == 24 and protocol["horizon"] == 1, "response time")
    _require(set(protocol["readout"].values()) == {"single"}, "wrong physical readout")
    act = a["act"]
    _require(act["protocol"]["seed"] == parents.TRANSFER["seed"] + 1, "control draw")
    _require(act["protocol"]["steps"] == parents.TRANSFER["steps"], "control duration")
    # Target counts and energies must agree on each family. Pooled energy
    # can differ by one rounding step across SIMD lanes and is checked in
    # screen_archive against these same per-family components.
    targets = {}
    for family, by_lesson in pulse["by_family"].items():
        row = next(iter(by_lesson.values()))
        targets[family] = {k: [row[k]["nonzero"], row[k]["actual_rms"]] for k in screen_archive.TESTS}
    return encode([act["protocol"], act["raw"]["no_action"], protocol | {"readout": None}, targets])


def _parents(directory, schedule):
    by_digest = {}
    reference = None
    for name, digest in schedule["parents"].items():
        path = parents.ROOT / name
        report = parents.load(directory, path)
        panel, _ = _panel(directory / f"{path.stem}.npz")
        pairing = (_expected_pairs(report["control"]), panel["wiring"].tobytes())
        if reference is None:
            reference = pairing
        _require(reference == pairing and report["weight"] == digest and digest not in by_digest, "parent draws")
        by_digest[digest] = (report["control"]["act"]["by_family"], four_stats.flight_rows(panel))
    return by_digest, reference


def _rows(key, job, report, launches, parent, reference):
    panel, fit = key.rsplit("-", 1)
    control = report["control"]
    _require(
        (_expected_pairs(control), launches["wiring"].tobytes()) == reference, "different launch or transfer draws"
    )
    act = control["act"]["by_family"]
    previous, flights = parent
    scores = four_stats.flight_rows(launches)
    for lesson in job["study"]["lessons"]:
        name = lesson["name"]
        yield {
            "fit": int(fit),
            "panel": panel,
            "lesson": name,
            "arm": act["arm"][name]["mean"],
            "planar": act["flight"][name]["mean"],
            "arm_parent": previous["arm"]["parent"]["mean"],
            "planar_parent": previous["flight"]["parent"]["mean"],
            "flight": scores,
            "flight_parent": flights,
            "transfer": report,
        }


def _ordered(schedule):
    """Interleave queues in their scheduled order. This also fixes the canonical repeat names."""
    for wave in zip(*schedule["queues"], strict=True):
        for key in wave:
            yield key, schedule["jobs"][key]


def _bundle(path, key, job, stage, destination):
    """Bound the inner inventory before queue_four checks digests and expands named files."""
    if stage == "train":
        names = {f"control-{row['name']}.npz" for row in job["study"]["lessons"]}
        names.update(("plan.json", "manifest.json", "control.json"))
        if job["study"]["pre"]:
            names.add("physics.json")
            names.update(f"physics-{row['name']}.npz" for row in job["study"]["lessons"])
    else:
        names = {"flight.json", "flight.npz", "transfer.json"}
    with zipfile.ZipFile(path) as archive:
        _require(sorted(archive.namelist()) == sorted([*names, "record.json"]), f"{key} {stage} members")
        _require(all(f.file_size <= (8 << 20) for f in archive.infolist()), "oversize member")
        receipt = archive.read("record.json")
    record = members(path, key, job, destination)
    _require(encode(record) == receipt, "record encoding")
    return record


def _run_status(path, schedule):
    doc = _json(path / "summary.json")
    _require(doc["plan"] == sha(encode(schedule)) and doc["tiny"] is False, "run plan")
    _require(doc["final"] is True and doc["jobs"] == len(schedule["jobs"]), "unfinished run")
    _require(set(doc["stages"]) == {"train", "score"}, "stages")
    for stage, status in doc["stages"].items():
        _require(set(status) <= schedule["jobs"].keys(), "foreign job")
        _require(set(status.values()) <= {"done", "failed", "deferred"}, "unfinished status")
        counts = {s: list(status.values()).count(s) for s in ("done", "failed", "deferred", "running")}
        _require(counts == doc["counts"][stage], "outcome counts")
        failed = sorted(k for k, s in status.items() if s == "failed")
        _require(failed == sorted(doc["failed"][stage]), "omitted failures")
        files = sorted(p.name for p in (path / stage).glob("*.zip"))
        _require(files == sorted(k + ".zip" for k, s in status.items() if s == "done"), "missing or extra bundle")
    completed = {k for k, s in doc["stages"]["train"].items() if s == "done"}
    _require(doc["stages"]["score"].keys() <= completed, "score without training")
    return {k: doc[k] for k in ("plan", "started", "elapsed_s", "counts", "stages")}


def _one(root, out, key, job, scored, repeated, weights):
    with tempfile.TemporaryDirectory() as work:
        train = Path(work) / key
        train.mkdir()
        record = _bundle(root / "train" / f"{key}.zip", key, job, "train", train)
        manifest = _json(train / "manifest.json")
        names = _manifest(job, manifest)
        stages, readout = screen_archive._study(manifest)
        for name in names:
            if (key, name) in repeated:
                net, _ = policy.load(train / f"control-{name}.npz")
                weights[key, name] = dict(zip(four_duplicates.PARAMETERS, net.arrays, strict=True))
        if not scored:
            screen_archive._endpoints(train, manifest, stages, readout)
            return {"train": record, "manifest": manifest}
        score = _bundle(root / "score" / f"{key}.zip", key, job, "score", Path(work))
        panel, digest = _panel(Path(work) / "flight.npz")
        doc = screen_archive.write(
            train, Path(work) / "transfer.json", out / "screens" / f"{key}.json.gz", **parents.TRANSFER
        )
        _lineage(key, job, record, score, doc, panel, digest)
        shutil.copyfile(Path(work) / "flight.npz", out / "launches" / f"{key}.npz")
        return {"train": record, "score": score}


def ingest(root, parent_dir, out):
    """Validate all training endpoints. Retain compact reports and a parameter audit of repeated controls."""
    root, parent_dir, out = map(Path, (root, parent_dir, out))
    _require(not out.exists(), "choose a fresh output directory")
    schedule = plan()
    summary = _run_status(root, schedule)
    _parents(parent_dir, schedule)
    canonical = four_duplicates.groups(list(_ordered(schedule)))
    repeated = {slot for slot, group in canonical.items() if group != slot}
    repeated.update(canonical[k] for k in tuple(repeated))
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / "results"
        (target / "launches").mkdir(parents=True)
        for path in parents.files():
            for suffix in (".npz", ".json.gz"):
                file = Path(path).stem + suffix
                (target / "parents").mkdir(exist_ok=True)
                shutil.copyfile(parent_dir / file, target / "parents" / file)
        weights, records = {}, {}
        for key, job in _ordered(schedule):
            if summary["stages"]["train"].get(key) == "done":
                scored = summary["stages"]["score"].get(key) == "done"
                records[key] = _one(root, target, key, job, scored, repeated, weights)
        weight_checks = four_duplicates.report(list(_ordered(schedule)), weights=weights)["weights"]
        for file, value in (("summary", summary), ("records", records), ("parameter-checks", weight_checks)):
            (target / f"{file}.json").write_bytes(encode(value))
        read(target)
        target.rename(out)


def read(directory=ROOT):
    """Recheck the compact evidence without network access or the original training cache."""
    directory = Path(directory)
    schedule = plan()
    summary = _json(directory / "summary.json")
    _require(summary["plan"] == sha(encode(schedule)), "release identity")
    records = _json(directory / "records.json")
    expected = {}
    for stage in ("train", "score"):
        statuses = summary["stages"][stage]
        _require(set(statuses) <= schedule["jobs"].keys(), "foreign job")
        _require(set(statuses.values()) <= {"done", "failed", "deferred"}, "status")
        counts = {s: list(statuses.values()).count(s) for s in ("done", "failed", "deferred", "running")}
        _require(counts == summary["counts"][stage], "status totals")
        expected[stage] = {k for k, s in statuses.items() if s == "done"}
    _require(
        set(records) == expected["train"] and summary["stages"]["score"].keys() <= records.keys(), "training coverage"
    )
    for folder, suffix in (("screens", ".json.gz"), ("launches", ".npz")):
        files = {f.name for f in (directory / folder).iterdir()}
        _require(files == {k + suffix for k in expected["score"]}, folder)
    by_digest, reference = _parents(directory / "parents", schedule)
    rows, act, launches = [], {}, {}
    for key, job in _ordered(schedule):
        if key not in records:
            continue
        entry = records[key]
        try:
            if key not in expected["score"]:
                _require(set(entry) == {"train", "manifest"}, "unscored inventory")
                document = entry["manifest"]
                _manifest(job, document)
                screen_archive._study(document)
                record = entry["train"]
                _require(record["job"] == key and record["spec"] == sha(encode(job)), "unscored job")
                _require(
                    sha(screen_archive._original(document)) == record["digests"]["manifest.json"], "unscored digest"
                )
                _require(document["files"].items() <= record["digests"].items(), "unscored models")
                continue
            _require(set(entry) == {"train", "score"}, "score inventory")
            doc = screen_archive.load(directory / "screens" / f"{key}.json.gz")
            panel, digest = _panel(directory / "launches" / f"{key}.npz")
            _lineage(key, job, entry["train"], entry["score"], doc, panel, digest)
            rows.extend(_rows(key, job, doc["report"], panel, by_digest[job["parent_sha256"]], reference))
            act[key] = doc["report"]["control"]["act"]
            launches[key] = panel
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise ValueError(f"{key} — {exc}") from exc
    repeats = four_duplicates.report(list(_ordered(schedule)), act=act, launches=launches)
    # The compact release has digests for every trained row but not all parameter arrays.
    # This part records the import-time parameter comparison with the full training bundles.
    weights = _json(directory / "parameter-checks.json")
    canonical = four_duplicates.groups(list(_ordered(schedule)))
    repeats_set = {slot for slot, group in canonical.items() if slot != group}
    repeats_set.update(canonical[k] for k in tuple(repeats_set))
    available = {slot: {} for slot in repeats_set if slot[0] in records}
    expected_checks = four_duplicates._checks(canonical, available, lambda a, b: {})
    for field in ("available", "nominal", "compared"):
        _require(weights[field] == expected_checks[field], "repeat coverage")
    for actual, ref in zip(weights["checks"], expected_checks["checks"], strict=True):
        _require(actual | {"differences": {}} == ref, "wrong parameter comparison")
        for field, difference in actual["differences"].items():
            _require(field in four_duplicates.PARAMETERS and math.isfinite(difference) and difference > 0, "difference")
    _require(weights["different"] == sum(bool(c["differences"]) for c in weights["checks"]), "repeat count")
    return rows, summary, repeats | {"weights": weights}


def extract(root, key, lesson, path, *, directory=ROOT):
    """Copy one selected control checkpoint after matching the archived model identity."""
    job = plan()["jobs"][key]
    info = _json(Path(directory) / "records.json")[key]
    model = f"control-{lesson}.npz"
    digest = info["score"]["models"][model]
    with tempfile.TemporaryDirectory() as work:
        train = _bundle(Path(root) / "train" / f"{key}.zip", key, job, "train", Path(work))
        data = (Path(work) / model).read_bytes()
        _require(train == info["train"] and sha(data) == digest, "selected weight")
        policy.load(io.BytesIO(data))
        with Path(path).open("xb") as stream:
            stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--ingest", type=Path, help="directory with the original summary and two sets of zip archives")
    parser.add_argument("--parents", type=Path, help="replayed public parent measurements")
    parser.add_argument("--extract", nargs=4, metavar=("ZIP_DIR", "JOB", "LESSON", "PATH"))
    args = parser.parse_args()
    if bool(args.ingest) != bool(args.parents) or (args.ingest and args.extract):
        parser.error("Provide --ingest with --parents, or use --extract separately")
    if args.ingest:
        ingest(args.ingest, args.parents, args.out)
    elif args.extract:
        extract(*args.extract, directory=args.out)
    rows, summary, repeats = read(args.out)
    print(len(rows), "graded students", summary["counts"])
    for kind in ("weights", "act", "launches"):
        check = repeats[kind]
        print(kind, check["different"], "different of", check["compared"], "repeat checks")


if __name__ == "__main__":
    main()
