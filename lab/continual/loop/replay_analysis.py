"""Offline comparison of replay choices from three practice draws of one student."""

import hashlib
import io
from pathlib import Path

import numpy as np

from lab.continual.loop import arm_keep, four_stats, policy, screen_archive
from lab.continual.loop.screen_results import ROOT
from lab.continual.loop.tables import table

RUNS = {2485000: "replay-visits-a", 2486000: "replay-visits2-a", 2487000: "replay-visits3-a"}
ROWS = ("plain", "shifted", "pooled", "better")
SHAPES = (("cold", 12, 4), ("cold", 38, 4), ("flight", 8, 2), ("arm", 9, 3))
RECENT = {"seed": 2465000, "step": 4096, "sha256": "dc7fa5f7b1058656e67a7ae01a4a013307cee5970c52d5825878371b81162651"}
OLDER = {"seed": 1241, "step": 16384, "sha256": "d4582c4de318f6a58cb848fd5f55ed1c53dce768e1616786b6a0bf5d9cb7a012"}
EVAL = {"seed": 2320000, "batch": 32, "steps": 64, "history": 16, "raw": True, "device": "cpu"}
PRACTICE = {
    "pre": 0,
    "goals": 3584,
    "batch": 8,
    "steps": 48,
    "replay_count": 512,
    "windows": [4, 4, 4, 2],
    "shapes": [{"family": f, "sensors": s, "motors": m} for f, s, m in SHAPES],
    "goal_shapes": [],
    "goal_rate": 0.0002,
    "ramp": 64,
    "width": 128,
    "attention": 1,
    "horizon": 1,
    "event": "none",
    "clip": 0.5,
    "bound": 4,
    "coached": [True, True, False, False],
    "factored": True,
    "schedule": 0,
}
CONTRASTS = [(x, "plain") for x in ROWS[1:]] + [("better", x) for x in ("shifted", "pooled")]


def _check(ok, label):
    if not ok:
        raise ValueError(f"Invalid replay comparison: {label}")


def _screen(root, seed, run, weights):
    doc = screen_archive.load(root / "screens" / f"{run}.json.gz")
    m = doc["manifest"]
    cfg = m["study"]
    _check(doc["name"] == run and doc["replay"] == EVAL, f"{run} evaluation")
    _check(m["optimizer"] == "AdamW, zero weight decay, fresh per phase", "optimizer")
    _check(cfg["seed"] == seed and PRACTICE.items() <= cfg.items(), f"{run} practice")
    _check(m["parent"] == RECENT and m["replay"]["previous"] == OLDER, f"{run} snapshots")
    lessons = {lesson["name"]: lesson for lesson in cfg["lessons"]}
    _check(lessons.keys() == set(ROWS), "lesson names")
    base = lessons["plain"]
    _check(
        base["scale"] == base["feedback"] == 1
        and all(not v for k, v in base.items() if k not in ("name", "scale", "feedback", "replay_source")),
        "plain",
    )
    recipe = {
        "seed": seed,
        "width": 128,
        "batch": 8,
        "steps": 48,
        "updates": 3584,
        "pretrain": 0,
        "attention": 1,
        "lr": 0.0002,
    }
    for row in ROWS:
        expected = dict(
            base, name=row, replay=0.0 if row == "plain" else 0.5, replay_source="better" if row == "plain" else row
        )
        _check(lessons[row] == expected, f"{run} {row} lesson")
        label = f"{run}-{row}"
        raw = (root / "students" / f"{label}.npz").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        _check(digest == m["files"][f"control-{row}.npz"], f"{label} bytes")
        _, meta = policy.load(io.BytesIO(raw))
        _check(
            meta["source"] == RECENT and meta["step"] == cfg["goals"] and recipe.items() <= meta["recipe"].items(),
            f"{label} lineage",
        )
        weights[label] = digest
    return doc


def _receipt(record):
    # Reconstruct selections from authenticated returns, never from test scores.
    older, recent = np.asarray(record["returns"])
    alternate = np.arange(len(older)) % 2 == 0
    best = np.where(older == recent, alternate, older > recent)
    shifted = np.roll(best.reshape(-1, PRACTICE["batch"]), 1, axis=1).ravel()
    left, right = record["source_means"]
    pooled = alternate if left == right else np.full_like(best, left > right)
    return {
        "shape": record["shape"],
        "ties": record["ties"],
        "source_means": [left, right],
        **{
            row: {
                "older": int(mask.sum()),
                "changed": int((mask != best).sum()),
                "return": float(np.where(mask, older, recent).mean()),
            }
            for row, mask in (("better", best), ("shifted", shifted), ("pooled", pooled))
        },
    }


def _flights(root, weights):
    with np.load(root / "launches/course-choices.npz", allow_pickle=False) as archive:
        data = dict(archive)
        _check(len(data) == len(archive.files) and data["panel"].shape == (), "flight inventory")
    meta = screen_archive._parse(str(data["panel"]))
    rows = four_stats.flight_rows(data)
    expected = {"batch": 96, "seed": 2530200, "seconds": 20, "channels": [12, 38], "modes": ["own", "tied"]}
    _check(
        expected.items() <= meta.items()
        and type(meta["seconds"]) is int
        and all(type(width) is int for width in meta["channels"])
        and (meta["device"], meta["pack"]) in (("cuda", 4), ("cuda", 1), ("cpu", 1))
        and isinstance(meta["torch"], str)
        and meta["torch"],
        "flight protocol",
    )
    _check(dict(zip(meta["models"], meta["weights"], strict=True)) == weights, "flight identities")
    scores = {label: {} for label in weights}
    counts = {}
    for row in rows:
        lag = "all" if row["lag_ms"] is None else str(row["lag_ms"])
        counts[lag] = row["lives"]
        key = f"{row['channels']}-{row['mode']}-{lag}"
        scores[row["name"]][key] = {k: row[k] for k in ("clear", "sustained", "stable_s", "reward", "differential")}
    _check(counts.keys() == {"all", "0", "40"}, "flight delay strata")
    return counts, scores


def _arms(root, weights):
    data = arm_keep.validate(root / "arms/choices.npz")
    ids = dict(zip(data["labels"], data["sha256"], strict=True))
    _check(ids == {"parent": OLDER["sha256"], **weights}, "arm identities")
    scores = {}
    for i, label in enumerate(data["labels"].tolist()):
        scores[label] = {}
        for joints, j in (("all", slice(None)), ("3", 0), ("5", 1)):
            rows = data["full"][i, j]
            rotated = data["rotated"][i, j]
            scores[label][joints] = {
                "hold": int((arm_keep._column(rows, "worst") <= arm_keep.reach.RADIUS).sum()),
                "touch": int((arm_keep._column(rows, "best") <= arm_keep.reach.RADIUS).sum()),
                "rotated_hold": int((arm_keep._column(rotated, "worst") <= arm_keep.reach.RADIUS).sum()),
                "late_distance": float(arm_keep._column(rows, "late").mean()),
                "reward": float(arm_keep._column(rows, "reward").mean()),
            }
    return scores


def _controls(report, row):
    out = {}
    for family in screen_archive.FAMILIES:
        pulse = report["pulse1"]["by_family"][family][row]
        act = report["act"]["by_family"][family][row]
        out[family] = {
            "reward": act["mean"],
            "last": act["last"],
            "direction": pulse["multi"]["direction"],
            "skill": pulse["multi"]["skill"],
            "permuted_direction": pulse["permuted"]["multi"]["direction"],
        }
    return out


def _difference(a, b):
    if isinstance(a, dict):
        return {key: _difference(a[key], b[key]) for key in a}
    return None if a is None or b is None else a - b


def summary(root=ROOT):
    """Report matched differences within each practice seed. All share a single parent."""
    root = Path(root)
    weights = {}
    docs = {seed: _screen(root, seed, run, weights) for seed, run in RUNS.items()}
    counts, flights = _flights(root, weights)
    arms = _arms(root, weights)
    practice = {}
    first = docs[next(iter(RUNS))]
    for seed, run in RUNS.items():
        doc = docs[seed]
        cfg = doc["manifest"]["study"]
        report = doc["report"]["control"]
        _check(cfg == dict(first["manifest"]["study"], seed=seed), "changed practice settings")
        _check(
            report["act"]["raw"]["no_action"] == first["report"]["control"]["act"]["raw"]["no_action"],
            "unpaired control starts",
        )
        scores = {
            row: {"flight": flights[f"{run}-{row}"], "arm": arms[f"{run}-{row}"], "control": _controls(report, row)}
            for row in ROWS
        }
        practice[seed] = {
            "receipts": [_receipt(r) for r in doc["manifest"]["replay"]["records"]],
            "scores": scores,
            "paired": {f"{a} − {b}": _difference(scores[a], scores[b]) for a, b in CONTRASTS},
        }
    return {"practice": practice, "launch_counts": counts, "parent_arm": arms["parent"]}


def results(root=ROOT):
    """Compact Markdown. Preserve each practice draw and keep strata distinct."""
    data = summary(root)
    main, pairs, lag, controls, receipts = [], [], [], [], []

    def joined(values, fmt="d"):
        return " / ".join("—" if x is None else format(x, fmt) for x in values)

    def primary(seed, name, score, signed=False):
        sign = "+" if signed else ""

        def flight(field, fmt):
            return joined((score["flight"][f"{width}-own-all"][field] for width in (12, 38)), sign + fmt)

        arm = score["arm"]
        return (
            seed,
            name,
            flight("clear", "d"),
            flight("sustained", "d"),
            flight("stable_s", ".2f"),
            joined((arm[j]["hold"] for j in ("all", "3", "5")), sign + "d"),
            format(arm["all"]["reward"], "+.3f"),
            format(arm["all"]["late_distance"], sign + ".3f"),
        )

    def cells(score, width, key, field, fmt="d"):
        return joined((score["flight"][f"{width}-{mode}-{key}"][field] for mode in ("own", "tied")), fmt)

    for seed, draw in data["practice"].items():
        for name, score in draw["scores"].items():
            main.append(primary(seed, name, score))
            for width in (12, 38):
                lag.append(
                    (
                        seed,
                        name,
                        width,
                        cells(score, width, "all", "clear"),
                        cells(score, width, "all", "sustained"),
                        cells(score, width, "all", "stable_s", ".2f"),
                        cells(score, width, "0", "sustained"),
                        cells(score, width, "40", "sustained"),
                    )
                )
            controls.append(
                (
                    seed,
                    name,
                    *(f"{v['reward']:+.3f}" for v in score["control"].values()),
                    joined((score["control"][f]["direction"] for f in ("arm", "flight", "thrust")), ".1%"),
                )
            )
        for name, delta in draw["paired"].items():
            pairs.append(primary(seed, name, delta, True))
        for r in draw["receipts"]:
            family, sensors, _ = r["shape"]
            receipts.append(
                (
                    seed,
                    f"{family} {sensors}",
                    r["ties"],
                    r["better"]["older"],
                    r["pooled"]["older"],
                    r["shifted"]["changed"],
                    r["pooled"]["changed"],
                    joined((r[k]["return"] for k in ("better", "shifted", "pooled")), "+.4f"),
                )
            )

    parent, n = data["parent_arm"], data["launch_counts"]
    columns = "Practice seed|Row|Clear|Strict hover|Stable s|Arm holds|Arm reward|Late distance"
    return "\n\n".join(
        (
            "# Recorded visits and physical control",
            (
                "Three practice draws share one starting checkpoint and fixed public evaluations. "
                "Seed 2485000 repeats the pilot for plain and better. Differences subtract rows within each draw. "
                "The draws give no estimate of variation across independently trained starting models."
            ),
            (
                "Flight columns show 12 / 38 sensors, 96 launches each. Clear requires 20 s without contact. "
                "Strict hover requires all 950 stable samples after the first second. "
                "Arm holds show total / three / five joints on 53 matched targets per layout. "
                "Holds require all final 50 samples within 0.10 arm lengths. Late distance averages the last second. "
                f"The earlier checkpoint held {parent['all']['hold']} ({parent['3']['hold']} / {parent['5']['hold']})."
            ),
            table(columns, main),
            table(columns, pairs),
            f"Own / tied motor commands. The 0 ms and 40 ms groups contain {n['0']} and {n['40']} of the same 96 launches.",
            table("Seed|Row|Sensors|Clear|Strict|Stable s|Strict 0 ms|Strict 40 ms", lag),
            (
                "Mean reward over 64 decisions on 32 starts per family. Direction scores compare predicted and measured "
                "40 ms sensor effects of opposing commands, weighted by effect magnitude, for arm / planar flight / thrust. "
                "These families use different tests from the matched arms and generated flights."
            ),
            table("Seed|Row|Base|Mechanism|Arm|Planar flight|Thrust|Direction", controls),
            (
                "Each receipt covers 512 paired starts. Better and shifted use identical older counts per batch of eight. "
                "Changed counts source disagreements with better. Recorded returns show better / shifted / pooled."
            ),
            table("Seed|Shape|Ties|Older better|Older pooled|Changed shifted|Changed pooled|Recorded return", receipts),
        )
    )


if __name__ == "__main__":
    print(results())
