"""Compare the two public priority panels offline, preserving matched starts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from lab.continual.loop import arm_keep, cold_scan, screen_archive
from lab.continual.loop.replay_analysis import EVAL, OLDER, PRACTICE, RECENT
from lab.continual.loop.screen_results import ROOT
from lab.continual.loop.tables import table

PANELS = ("fresh", "review")
LANES = {"plain": "", "delay": "delay", "lagged": "shifted_delay", "hard": "difficulty", "rolled": "shifted_difficulty"}
PAIRS = (("delay", "plain"), ("delay", "lagged"), ("hard", "plain"), ("hard", "rolled"))
# Ordered public wiring flags from course-first and follow-mixed, seed 2530200.
WIRING = "a2553d9fe64781684bad2bb67f65c95fdfb92e3942602919e934b99c9bb03f11"
BOOT, BOOT_SEED = 8192, 2491099


def _check(ok, field):
    if not ok:
        raise ValueError(f"Invalid priority comparison: {field}")


def _weights(root):
    weights = {}
    for panel in PANELS:
        run = f"priority-{panel}-a"
        doc = screen_archive.load(root / "screens" / f"{run}.json.gz")
        m = doc["manifest"]
        cfg = m["study"]
        review = panel == "review"
        _check(doc["name"] == run and doc["replay"] == EVAL, f"{run} screen")
        _check(m["parent"] == RECENT and (not review or m["replay"]["previous"] == OLDER), f"{run} sources")
        _check(m["optimizer"] == "AdamW, zero weight decay, fresh per phase", f"{run} optimizer")
        expected = dict(PRACTICE, seed=2491000, replay_count=512 if review else 0)
        _check(
            expected.items() <= cfg.items()
            and not cfg.get("restart_windows")
            and not any(cfg.get("extra_readings", [])),
            f"{run} schedule",
        )
        _check([x["name"] for x in cfg["lessons"]] == list(LANES), f"{run} lanes")
        for lesson in cfg["lessons"]:
            lane = lesson["name"]
            active = {k: v for k, v in lesson.items() if v}
            settings = {"name": lane, "scale": 1, "feedback": 1, "interaction": 1, "replay_source": "better"}
            if LANES[lane]:
                settings["priority"] = LANES[lane]
            if review:
                settings["replay"] = 0.5
            _check(active == settings, f"{run} {lane} lesson")
            weights[f"{run}-{lane}"] = m["files"][f"control-{lane}.npz"]
    return weights


def _flights(root, weights):
    with np.load(root / "launches/course-priority.npz", allow_pickle=False) as archive:
        data = dict(archive)
        _check(
            len(data) == len(archive.files)
            and set(data) == {"panel", "values", "wiring"}
            and data["panel"].shape == (),
            "flight inventory",
        )
    meta = screen_archive._parse(str(data["panel"]))
    cold_scan.validate(data)
    expected = {"batch": 96, "seed": 2530200, "seconds": 20, "channels": [12, 38], "modes": ["own", "tied"]}
    _check(
        expected.items() <= meta.items()
        and type(meta["seconds"]) is int
        and all(type(w) is int for w in meta["channels"])
        and (meta["device"], meta["pack"]) in (("cuda", 4), ("cuda", 1), ("cpu", 1))
        and isinstance(meta["torch"], str)
        and meta["torch"],
        "flight protocol",
    )
    _check(dict(zip(meta["models"], meta["weights"], strict=True)) == weights, "flight identities")
    _check(hashlib.sha256(data["wiring"].tobytes()).hexdigest() == WIRING, "flight wiring")
    ticks = data["values"][:, :, 0, :, cold_scan.METRICS.index("stable")].astype(float)
    return dict(zip(meta["models"], ticks, strict=True)), data["wiring"][:, 1]


def _arms(root, weights):
    data = arm_keep.validate(root / "arms/priority.npz")
    labels = data["labels"].tolist()
    ids = dict(zip(labels, data["sha256"], strict=True))
    _check(ids == {"parent": OLDER["sha256"], **weights}, "arm identities")
    holds = arm_keep._column(data["full"], "worst") <= arm_keep.reach.RADIUS
    reward = arm_keep._column(data["full"], "reward").mean(-1)
    parent = holds[labels.index("parent")]
    return {
        label: {
            "holds": h.sum(-1).tolist(),
            "retained": (h & parent).sum(-1).tolist(),
            "reward": r.tolist(),
        }
        for label, h, r in zip(labels, holds, reward, strict=True)
    }


def summary(root=ROOT):
    """Report each width separately. Resample paired starts within each reported group."""
    root = Path(root)
    weights = _weights(root)
    ticks, delayed = _flights(root, weights)
    arms = _arms(root, weights)
    groups = {"all": np.arange(len(delayed)), "0": np.flatnonzero(~delayed), "40": np.flatnonzero(delayed)}
    rng = np.random.default_rng(BOOT_SEED)
    draws = {k: rng.integers(len(idx), size=(BOOT, len(idx))) for k, idx in groups.items()}
    scores, contrasts = [], []
    for panel in PANELS:
        labels = {lane: f"priority-{panel}-a-{lane}" for lane in LANES}
        sustained = {lane: (ticks[label] == 19 * cold_scan.HZ).astype(int) for lane, label in labels.items()}
        for lane, label in labels.items():
            score = {"panel": panel, "lane": lane, "arm": arms[label]}
            for key, idx in groups.items():
                score[key] = {
                    "stable_s": (ticks[label][:, idx].mean(1) / cold_scan.HZ).tolist(),
                    "sustained": sustained[lane][:, idx].sum(1).tolist(),
                }
            scores.append(score)
        for lane, ref in PAIRS:
            a, b = labels[lane], labels[ref]
            delta = (ticks[a] - ticks[b]) / cold_scan.HZ
            holds = sustained[lane] - sustained[ref]
            pair = {
                "panel": panel,
                "difference": f"{lane} − {ref}",
                "arm_holds": (np.array(arms[a]["holds"]) - arms[b]["holds"]).tolist(),
            }
            for key, idx in groups.items():
                # Keep the same bootstrap indices across widths, treatments and panels.
                samples = [row[idx][draws[key]].mean(1) for row in delta]
                pair[key] = {
                    "stable_s": delta[:, idx].mean(1).tolist(),
                    "interval": np.quantile(samples, (0.025, 0.975), axis=1).T.tolist(),
                    "sustained": holds[:, idx].sum(1).tolist(),
                }
            contrasts.append(pair)
    return {
        "counts": {key: len(idx) for key, idx in groups.items()},
        "scores": scores,
        "contrasts": contrasts,
        "parent": arms["parent"],
    }


def results(root=ROOT):
    data = summary(root)
    groups = data["counts"]

    def join(values, fmt="d"):
        return " / ".join(format(v, fmt) for v in values)

    def estimate(row, j):
        lo, hi = row["interval"][j]
        return f"{row['stable_s'][j]:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    lanes, pairs, arms = [], [], []
    for row in data["scores"]:
        arm = row["arm"]
        lanes.append(
            (
                row["panel"],
                row["lane"],
                *(join(row[k]["stable_s"], ".3f") for k in groups),
                *(join(row[k]["sustained"]) for k in groups),
            )
        )
        arms.append((row["panel"], row["lane"], join(arm["holds"]), join(arm["retained"]), join(arm["reward"], "+.3f")))
    for pair in data["contrasts"]:
        for j, width in enumerate(cold_scan.CHANNELS):
            pairs.append(
                (
                    pair["panel"],
                    pair["difference"],
                    width,
                    *(estimate(pair[k], j) for k in groups),
                    join((pair[k]["sustained"][j] for k in groups), "+d"),
                    join(pair["arm_holds"], "+d") if j == 0 else "—",
                )
            )
    return "\n\n".join(
        (
            "# Training priorities on public starts",
            (
                f"Seed 2530200, 96 paired launches per width ({groups['0']} immediate, {groups['40']} delayed). "
                "Fresh uses reward alone. Review adds the recorded-visit loss at 0.5. Cells show 12 / 38 sensors "
                "with the controller’s own commands. Stable time excludes the first second and stops at first "
                "contact or 20 s. Sustained requires all 950 stable samples."
            ),
            table(
                "Panel|Lane|Stable s|Stable s, 0 ms|Stable s, 40 ms|Sustained|Sustained, 0 ms|Sustained, 40 ms", lanes
            ),
            (
                "Lagged shifts delay weights by one life. Rolled shifts reward weights the same way. "
                f"Changes subtract the named control within each panel. Pointwise 95% percentile intervals use {BOOT:,} "
                f"paired resamples of starts in each column (seed {BOOT_SEED}). Both panels use practice seed 2491000. "
                "The intervals exclude training variation and have no multiplicity correction. "
                "Sustained changes show all / immediate / delayed. Arm changes appear once per comparison."
            ),
            table("Panel|Difference|Sensors|All Δs|0 ms Δs|40 ms Δs|Δ sustained|Δ arm holds, 3 / 5", pairs),
            (
                f"Arm cells show three / five joints on {arm_keep.N} matched targets per layout. A hold requires all "
                f"final {arm_keep.reach.LATE} samples within {arm_keep.reach.RADIUS:.2f} arm lengths. Retained counts "
                f"targets also held by long_run-1241 ({join(data['parent']['holds'])} holds)."
            ),
            table("Panel|Lane|Holds|Retained|Mean reward", arms),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    print(results(parser.parse_args().directory))
