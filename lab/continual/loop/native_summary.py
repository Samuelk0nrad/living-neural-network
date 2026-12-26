"""Verify frozen student flights in the native quad simulator offline and print Markdown."""

import argparse
import re
from pathlib import Path

from lab.continual.loop import screen_archive, student_flight
from lab.continual.loop.screen_results import ROOT

# Keep a missing file from silently dropping a course. Include later public panels too.
PANELS = ("course-flight-a", "course-twin-a", "follow-slim-a", "follow-mixed-a", "return-many-a")


def _read(root, panel):
    screen = screen_archive.load(root / "screens" / f"{panel}.json.gz")
    if screen["name"] != panel:
        raise ValueError("Wrong training screen")
    expected = {
        file.removeprefix("control-").removesuffix(".npz"): digest
        for file, digest in screen["manifest"]["files"].items()
        if file.startswith("control-")
    }
    weights = {name: (root / "students" / f"{panel}-{name}.npz").read_bytes() for name in expected}
    # The validator fixes the public seeds, signed cables, widths, delays, control mode
    # and row order. It also checks the panel checksum and every checkpoint byte hash.
    doc = student_flight.validate(root / "native" / f"{panel}.json.gz", weights)
    if doc["protocol"]["sha256"] != expected:
        raise ValueError("Checkpoints differ from the training screen")
    return doc["protocol"]["control"], student_flight.summary(doc)


def summary(directory=ROOT, *, panels=None):
    """Return all students at each sensor count and delay, plus both delays pooled."""
    root = Path(directory)
    if panels is None:
        files = (path.name.removesuffix(".json.gz") for path in (root / "native").glob("*.json.gz"))
        panels = (*PANELS, *sorted(set(files) - set(PANELS)))
    if not panels or len(set(panels)) != len(panels):
        raise ValueError("Expected distinct panel names")
    rows = []
    for panel in panels:
        if not re.fullmatch("[a-z0-9][a-z0-9_-]*", panel):
            raise ValueError("Invalid panel name")
        try:
            mode, data = _read(root, panel)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{panel}.json.gz: {exc}") from exc
        for cell in data["cells"]:
            if cell["wiring"] != "all":
                continue
            lesson = cell["name"]
            rows.append(
                dict(
                    cell,
                    name=f"{panel}-{lesson}",
                    panel=panel,
                    lesson=lesson,
                    mode=mode,
                    panel_sha256=data["sha256"],
                    weight_sha256=data["weights"][lesson],
                    contact=cell["visits"] - cell["clear"],
                )
            )
    return rows


def results(directory=ROOT, **selection):
    rows = summary(directory, **selection)
    seeds = student_flight.SEEDS
    lines = [
        "# Native quad simulator",
        "",
        "[What changed in practice](practice.md) · [Generated flights](course-results.md) · [Arm controls](arm-retain.md)",
        "",
        (
            f"Each frozen student flies the same {len(seeds)} starts (seeds {seeds[0]}–{seeds[-1]}) "
            "with the target fixed at launch. Each pair shows 0 / 40 ms of motor delay. "
            "Each count is out of 32 flights. Both delays reuse the same starts and wiring. "
            "The 38 sensors include 26 range readings omitted in the 12-sensor test. "
            "Students send their own commands. "
            "These flights have no tied-motor control."
        ),
        "",
        (
            "Clear counts flights without contact through the stated time. A flight can stay clear and drift. "
            "Hold counts flights stable on every 20 ms tick after the first second through that time. "
            "Stability requires distance below 0.4 m, vertical error at most 0.2 m, speed at most 0.5 m/s "
            "and tilt at most 15°. Stable time sums qualifying ticks from launch until first contact. "
            "Reward includes downtime and relaunches."
        ),
    ]
    for width in sorted(student_flight.SENSORS):
        lines += [
            "",
            f"## {width} sensors",
            "",
            "| Student | Clear 5 s | Clear 20 s | Hold 5 s | Hold 20 s | Mean stable s | Mean reward |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        students = {}
        for r in rows:
            if r["sensors"] == width:
                students.setdefault(r["name"], {})[r["delay_ms"]] = r
        for name, by_delay in students.items():
            fields = [name]
            for key in student_flight.FIELDS:
                spec = {"stable_s": ".3f", "reward": ".4f"}.get(key, "d")
                fields.append(" / ".join(format(by_delay[d][key], spec) for d in student_flight.DELAYS))
            lines.append("| " + " | ".join(fields) + " |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--panels", nargs="+", metavar="STEM", help="Report only these native panels")
    print(results(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
