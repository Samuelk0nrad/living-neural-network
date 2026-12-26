"""Cross-check the L4 pilot against the three public precision screens. Standard library only."""

import argparse
import hashlib
import json
from statistics import mean

from lab.continual.loop import screen_archive, screen_results

ROOT = screen_results.ROOT.parent
# Pin measurements that cannot be reconstructed from desktop scores, including elapsed time.
SHA256 = "6812abe6bf07415da831d9fb8fb2c4e88b0fda508cc813f8f7acb788db49c39a"
UPDATES = 1024


def _numbers(x):
    if isinstance(x, (list, dict)):
        return sum(_numbers(v) for v in (x.values() if isinstance(x, dict) else x))
    return int(type(x) in (float, int))


def read():
    raw = (ROOT / "l4-pilot.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Changed L4 pilot measurements")
    return json.loads(raw)


def check(record):
    panels, wall = record["panels"], record["wall_s"]
    if record["format"] != "loop-l4-pilot-v1" or set(panels) != set("abc") or set(wall) != {"a", "bc"}:
        raise ValueError("Unexpected L4 pilot inventory")
    seen = {}
    for i, letter in enumerate("abc"):
        row = panels[letter]
        doc = screen_archive.load(screen_results.ROOT / "screens" / f"precision-{letter}.json.gz")
        lessons = screen_results._screen(doc, "precision", i, seen)
        manifest, control = doc["manifest"], doc["report"]["control"]
        if (
            row["seed"] != manifest["study"]["seed"]
            or row["parent_sha256"] != manifest["parent"]["sha256"]
            or row["desktop_report_sha256"] != doc["report_sha256"]
            or set(row["lessons"]) != set(lessons)
        ):
            raise ValueError(f"Different precision panel {letter}")
        replay, original = [], []
        for lesson in lessons:
            pair = row["lessons"][lesson]
            digest = manifest["files"][f"control-{lesson}.npz"]
            if not pair["desktop_sha256"] == digest == pair["l4_sha256"]:
                raise ValueError(f"Different model {letter} {lesson}")
            if pair["replay_reward"] != control["act"]["by_lesson"][lesson]["mean"]:
                raise ValueError(f"Different desktop replay {letter} {lesson}")
            replay.append(pair["replay_reward"])
            original.append(pair["l4_cpu_reward"])
        delta = max(abs(a - b) for a, b in zip(replay, original, strict=True))
        if (
            row["replay_numeric_fields"] != _numbers(control)
            or row["replay_vs_desktop_max_abs"] != 0
            or row["replay_vs_l4_cpu_mean_reward_delta"] != mean(replay) - mean(original)
            or row["replay_vs_l4_cpu_max_lesson_reward_abs"] != delta
            or not 0 <= delta <= row["replay_vs_l4_cpu_max_abs"]
        ):
            raise ValueError(f"Inconsistent replay summary {letter}")
        if not (
            min(row["desktop_train_s"], row["train_s"], row["score_s"]) > 0
            and row["train_s"] + row["score_s"] <= row["panel_s"] <= wall["a" if letter == "a" else "bc"]
        ):
            raise ValueError(f"Inconsistent elapsed times {letter}")


def rates(record, group):
    """Report a training estimate and measured wall throughput for one launch."""
    train = max(record["panels"][letter]["train_s"] for letter in group)
    total = UPDATES * len(group)
    return total / train, total / record["wall_s"][group]


def report(record):
    check(record)
    panels = record["panels"]
    count = sum(row["replay_numeric_fields"] for row in panels.values())
    lines = [
        "# Can an L4 reproduce the desktop precision runs?",
        "",
        (
            f"**All 24 model files matched byte for byte.** Replaying the returned weights on the desktop CPU "
            f"reproduced all {count:,} numeric fields in the archived scores, including individual starts. "
            "These runs repeat existing seeds and add no independent evidence of learning."
        ),
        "",
        "## CPU scores",
        "",
        (
            "Each panel starts from its original width-128 parent after 8,192 physics updates. Each of the eight "
            "lessons gets 1,024 updates of 16 lives × 24 decisions. Both machines scored on CPU in float32. "
            "The forecast test used seed 2320000 and 16 history steps. Steering used seed 2320001, "
            "five layouts, 32 starts per layout and 64 decisions per start."
        ),
        "",
        (
            "Reward is the mean across eight lessons. The signed difference is desktop replay minus the CPU score "
            "recorded alongside L4 training. The last two columns give maximum absolute differences."
        ),
        "",
        "| Panel | Training seed | Replay reward | Mean difference | Lesson reward | Any field |",
        "|---|---|---|---|---|---|",
    ]
    for key, r in panels.items():
        reward = mean(v["replay_reward"] for v in r["lessons"].values())
        lines.append(
            f"| {key.upper()} | {r['seed']} | {reward:.8f} | {r['replay_vs_l4_cpu_mean_reward_delta']:+.3g} "
            f"| {r['replay_vs_l4_cpu_max_lesson_reward_abs']:.3g} | {r['replay_vs_l4_cpu_max_abs']:.3g} |"
        )
    lines += [
        "",
        (
            "The largest difference was final-quarter motor power for panel A, `read_finer`, start 14 "
            "(zero-based). Changing CPU instruction dispatch locally also moved that measurement. "
            "The exact cause of the cross-machine differences remains unresolved."
        ),
        "",
        "## Timing",
        "",
        (
            "One packed update advances all eight lessons. A ran alone. B and C ran simultaneously on one L4. "
            "Panel time includes setup, training, saving and CPU scoring within the worker."
        ),
        "",
        "| Panel | Desktop train s | L4 train s | L4 train updates/s | Score s | Panel s | Panel updates/s |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, r in panels.items():
        lines.append(
            f"| {key.upper()} | {r['desktop_train_s']:.2f} | {r['train_s']:.2f} | {UPDATES / r['train_s']:.2f} "
            f"| {r['score_s']:.2f} | {r['panel_s']:.2f} | {UPDATES / r['panel_s']:.2f} |"
        )
    lines += [
        "",
        "| L4 launch | Training updates/s | Wall s | End-to-end updates/s |",
        "|---|---|---|---|",
    ]
    for group, label in (("a", "A"), ("bc", "B + C")):
        train, end = rates(record, group)
        lines.append(f"| {label} | {train:.2f} | {record['wall_s'][group]:.2f} | {end:.2f} |")
    lines += [
        "",
        (
            "Training throughput divides total updates by the longer training interval for parallel runs. "
            "It excludes checkpoint writes and assumes aligned starts. End-to-end throughput uses measured "
            "launch-to-exit time, including startup, checkpointing and scoring. It excludes installation and transfers."
        ),
        "",
        (
            "The desktop GPU was shared and device loads differed. The single and concurrent runs used different "
            "training seeds and parents. One launch each cannot establish a hardware speedup or a concurrency effect."
        ),
        "",
        (
            "Run `python -m lab.continual.loop.l4_pilot --check` offline to check the record against "
            "`precision-a`, `precision-b` and `precision-c`. The checker verifies the paired SHA-256 digests, "
            "desktop rewards and arithmetic. Timings and full-score differences are recorded measurements. "
            "The checker does not run training or replay models."
        ),
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Also check the published Markdown")
    args = parser.parse_args()
    text = report(read())
    if args.check:
        if text != (ROOT / "l4-pilot.md").read_text():
            raise ValueError("Stale L4 pilot report")
        print("Checked 3 precision screens and 24 model digest pairs offline")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
