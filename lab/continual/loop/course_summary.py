"""Validate the public course and reversal panels offline and print Markdown."""

import argparse
import re
import zlib
from functools import cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import change_flight, cold_scan, screen_archive
from .screen_results import ROOT

# Require these panels even if a file disappears. Include later panels of the same design.
LAUNCHES = {
    "course-first": ("course-flight-a", "teachtime-long-a"),
    "course-twin": ("course-twin-a",),
    "course-hard": ("course-hard-a",),
    "more-course": ("course-broad-a", "teachsize-visible-a", "teachtime-double-a", "course-alone-a"),
    "follow-mixed": ("follow-mixed-a",),
    "follow-slim": ("follow-slim-a",),
    "course-replay": ("replay-main-a", "copy-swap-a"),
    "course-choices": ("replay-visits-a", "replay-visits2-a", "replay-visits3-a"),
    "course-retain": ("return-many-a", "longer-flight-a", "copy-flip-a", "copy-steady-a"),
    "event-first": ("event-reverse-a", "event-steady-a", "course-restart-a"),
}
CHANGES = {
    "sudden-base": ("course-flight-a", "course-twin-a"),
    "sudden-copy": ("copy-flip-a",),
    "sudden-copy-steady": ("copy-steady-a",),
    "sudden-first": ("event-reverse-a",),
    "sudden-steady": ("event-steady-a",),
}
PREFIXES = ("course-", "event-", "follow-", "longer-", "copy-")


def _paths(folder, selected, required, prefixes):
    if selected is None:
        extra = sorted(p.stem for p in folder.glob("*.npz") if p.stem.startswith(prefixes) and p.stem not in required)
        selected = (*required, *extra)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Expected distinct panel names")
    for stem in selected:
        if not re.fullmatch("[a-z0-9_-]+", stem):
            raise ValueError("Invalid panel name")
        yield folder / f"{stem}.npz"


def _read(path, change):
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as archive:
        data = dict(archive)
        if len(archive.files) != len(data):
            raise ValueError("Duplicate archive member")
    meta = screen_archive._parse(str(data["panel"]))
    if (
        data["panel"].shape != ()
        or not isinstance(meta, dict)
        or not isinstance(meta.get("models"), list)
        or not isinstance(meta.get("weights"), list)
        or not isinstance(meta.get("torch"), str)
        or not meta["torch"]
        or (meta["device"], meta["pack"]) not in (("cpu", 1), ("cuda", 1), ("cuda", 4))
        or type(meta["seconds"]) is not int
        or any(type(width) is not int for width in meta["channels"])
        or meta["batch"] != 96
        or meta["seed"] != (2543000 if change else 2530200)
        or meta["seconds"] != (8 if change else 20)
        or meta["channels"] != ([12] if change else [12, 38])
        or meta["modes"] != (list(change_flight.MODES) if change else ["own", "tied"])
        or (change and meta["at"] != 75)
    ):
        raise ValueError("Unexpected course protocol")
    if change:
        rows = [r for r in change_flight.summary(data) if r["lag_ms"] is None]
        return meta, data["lag"], rows
    return meta, data["wiring"], list(cold_scan.summary(data))


def summary(directory=ROOT, *, launches=None, changes=None):
    """Use panel stems without extensions to select an explicit inventory for either table."""
    root = Path(directory)

    @cache
    def controls(run):
        doc = screen_archive.load(root / "screens" / f"{run}.json.gz")
        if doc["name"] != run:
            raise ValueError(f"Wrong screen for {run}")
        return {
            f"{run}-{key.removeprefix('control-').removesuffix('.npz')}": digest
            for key, digest in doc["manifest"]["files"].items()
            if key.startswith("control-")
        }

    def collect(folder, selected, required, prefixes, change):
        result, seen, reference = [], set(), None
        for path in _paths(root / folder, selected, required, prefixes):
            try:
                meta, flags, rows = _read(path, change)
                if reference is not None and not np.array_equal(flags, reference):
                    raise ValueError("Unpaired cases across panels")
                reference = flags
                names = set(meta["models"])
                if names & seen:
                    raise ValueError("Duplicate model across panels")
                seen.update(names)
                if path.stem in required:
                    expected = {name for run in required[path.stem] for name in controls(run)}
                    if path.stem == "sudden-base":
                        expected = {name for name in expected if name.endswith(("-fade", "-rattle"))}
                    if names != expected:
                        raise ValueError("Incomplete or unexpected model inventory")
                for name, digest in zip(meta["models"], meta["weights"], strict=True):
                    match = re.fullmatch("([a-z0-9_-]+)-[a-z0-9_]+", name)
                    if not match or controls(match[1]).get(name) != digest:
                        raise ValueError(f"Wrong control weights for {name}")
                result.extend(rows)
            except (OSError, EOFError, BadZipFile, zlib.error, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}: {exc}") from exc
        return result

    return (
        collect("launches", launches, LAUNCHES, PREFIXES, False),
        collect("changes", changes, CHANGES, ("sudden-",), True),
    )


def _number(value, spec=".3f"):
    return "—" if value is None else format(value, spec)


def results(directory=ROOT, **selection):
    launches, changes = summary(directory, **selection)
    lines = [
        "### Generated launches",
        "",
        (
            "Seed 2530200, 96 paired starts per width. Cells show own / tied motor commands. "
            "Clear counts starts without contact. Sustained requires stability for all 19 seconds after the first second. "
            "Differential is the share of command energy in differences between motors."
        ),
        "",
        "| Model | Sensors | Clear 5 s | Clear 20 s | Sustained | Mean stable s | Differential |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for own, tied in zip(launches[::2], launches[1::2], strict=True):
        cells = [own["name"], str(own["channels"])]
        for field in ("clear5", "clear", "sustained", "stable_s", "differential"):
            spec = {"stable_s": ".3f", "differential": ".3%"}.get(field, "d")
            cells.append(" / ".join(_number(row[field], spec) for row in (own, tied)))
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "### Sudden motor reversals",
        "",
        (
            "Seed 2543000, 12 sensors. At 3 s, reverse zero, one or two wires for 5 s. "
            "Each model uses the same surviving starts across modes. Added / avoided contacts compare with steady. "
            "A hold requires a stable second before contact. Late holds start at least 1 s after the switch. "
            "Regained counts holds after instability. "
            "Prior counts restrict recovery to holds present at the switch and then lost. "
            "Relaunch holds are separate."
        ),
        "",
        (
            "| Model | Mode | Matched / starts | Contact | Added / avoided | Mean stable s | Late hold | "
            "Regained | Prior regained / lost | Relaunch hold |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in changes:
        for mode in change_flight.MODES:
            r = row[mode]
            paired = "—" if mode == "steady" else f"{r['added']} / {r['avoided']}"
            lines.append(
                f"| {row['name']} | {mode} | {r['n']} / {row['launches']} | {r['contact']} | {paired} | "
                f"{_number(r['stable_s'])} | {r['late_hold']} | {r['regained']} | "
                f"{r['prior_regained']} / {r['prior_lost']} | {r['relaunch_hold']} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT)
    parser.add_argument("--launches", nargs="+", metavar="STEM")
    parser.add_argument("--changes", nargs="+", metavar="STEM")
    print(results(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
