"""Condense matrix.py logs into reproducible, per-seed measurement records.

    PYTHONPATH=. uv run python research/branches/1.3.1-experiments/collect.py INPUT_DIR OUTPUT_DIR

Keeps the flight summary, individual movements, forecast errors by group and
horizon, control comparisons, and CPU timing. Drops repeated regulator stats.
"""
import argparse
from ast import literal_eval
import csv
import json
from pathlib import Path
import re

from matrix import entries


def match(text, pattern):
    m = re.search(pattern, text, re.MULTILINE)
    if not m:
        raise ValueError(f"missing measurement {pattern}")
    return m.groups()


def flight_row(label, text):
    spec, room, seed, minutes, crashes, reached, valence = match(
        text, r"^(\S+) (open|mixed) seed (\d+): ([\d.]+) min, [\d.]+ ms/tick, "
              r"crashes (\d+), reached (\d+), mean valence ([+\-\d.]+)$")
    air, rate, late_valence = match(
        text, r"last half: air ([\d.]+)%, crashes/min ([\d.]+), valence ([+\-\d.]+)")
    approach, late_approach, late_balls = match(
        text, r"toward the target while held and in the air: all ([+\-\d.]+) m/s, "
              r"last half ([+\-\d.]+) m/s; balls reached last half (\d+)")
    n_held, n_late = match(text, r"held and airborne ticks: (\d+) in total, (\d+) last half")
    duration, ticks = float(minutes), round(float(minutes) * 3000)
    if int(crashes):
        counts, = match(text, r"^  last half crashes: (\{.*\}) mean tilt ")
        counts = literal_eval(counts)
    else:
        counts = {}
    held_crashes = sum(n for (_, held), n in counts.items() if held)
    outside = sum(counts.values()) - held_crashes
    assert abs(sum(counts.values()) / (duration / 2) - float(rate)) <= 0.005001
    if not int(n_late):
        late_approach = ""
    if not int(n_held):
        approach = ""
    if "\n  airborne ticks:" in text:
        up, late_up, size = map(int, match(text, r"^  airborne ticks: (\d+) in total, (\d+) last half, (\d+) ticks"))
        assert size == ticks and int(n_late) <= late_up and int(n_held) <= up
        assert abs(200 * late_up / size - float(air)) <= 0.050001
        total_minutes = f"{up / 3000:.4f}"
        source = "counted"
    else:
        # The first two runs logged air by interval and the crash count, but
        # had no total tick counter. Each crash grounds 50 ticks. A final
        # incomplete grounding can make this lower bound short by <1 second.
        total_minutes = f"{duration - int(crashes) / 60:.4f}"
        source = "lower bound within 1 s"
        late_up = ""
    name = label.removesuffix(f"-{room}-{seed}")
    return dict(pilot_or_control=name, spec=spec, room=room, seed=seed, minutes=minutes,
                airborne_min=total_minutes, air_source=source, crashes=crashes, balls=reached,
                held_air_ticks=n_held, toward_m_s=approach, mean_valence=valence,
                late_air_pct=air, late_air_ticks=late_up, late_crashes_per_min=rate,
                late_held_crashes=held_crashes, late_unheld_crashes=outside, late_balls=late_balls,
                late_held_air_ticks=n_late, late_toward_m_s=late_approach, late_valence=late_valence)


def compare_builder(row, text, archives):
    """Compare counters with each original seed to the precision printed by fly.py."""
    pilot = row["pilot_or_control"]
    suffix = "" if pilot == "planner" else "-" + pilot
    data = json.loads((archives / f"reflex2{suffix}-builder.json").read_text())
    assert data["brain"] == row["spec"] and data["scale"] == 1 and data["seeds"] == [0, 1, 2]
    life = data["lives"][{"open": "pilot", "mixed": "course"}[row["room"]]]
    assert not life["faults"] and not life["errors"]
    stats = life["stats_per_seed"][int(row["seed"])]
    last = text.strip().splitlines()[-1]
    for key in ("trials", "letgo", "brain_falls", "loop_falls", "engaged_share", "reach"):
        expected = f"{round(float(stats['reflex_' + key]), 4):.3g}"
        value, = match(last, rf"(?:^| ){key}=(\S+)")
        if expected != value:
            raise ValueError(f"{row['spec']} {row['room']} seed {row['seed']}: "
                             f"{key} was {expected} in the archive and {value} here")


def collect(directory, output, archives=None):
    flights, tests, audit, coasting, sustained, pairs = [], [], [], [], [], []
    for group in ("flights", "controls", "question", "requests", "cost"):
        for label, command in entries(group):
            text = (directory / f"{label}.log").read_text()
            if "Traceback" in text:
                raise RuntimeError(label)
            stamp = " ".join(command)
            if command[0] == "fly.py":
                row = flight_row(label, text)
                flights.append(row)
                assert [row["spec"], row["room"], row["seed"]] == [command[1], command[2], command[4]]
                if archives and group == "flights":
                    compare_builder(row, text, archives)
                if "--audit" in command:
                    check = text[text.index("  planner audit over first"):text.index("\nreflex2 open seed ")]
                    assert check.count("size ratio") == 15
                    audit.append(f"{stamp}\n{check}")
                    line, = match(text, r"^(  first 10 min: .*)$")
                    pairs.append(f"{stamp}\n{line}")
                if group == "question":
                    line, = match(text, r"^(  last half: .*)$")
                    pairs.append(f"{stamp}\n  crashes {row['crashes']}, reached {row['balls']}, "
                                 f"mean valence {row['mean_valence']}\n{line}")
                if "--coast" in command:
                    line, = match(text, r"^(  [\d.]+ s zero request, .*)$")
                    coasting.append(f"{stamp}\n{line}")
                if "--sustain" in command:
                    check = text[text.index("  sustained requests at tick"):text.index("\n" + command[1] + " open seed ")]
                    assert check.count("    wire ") == 8
                    sustained.append(f"{stamp}\n{check}")
            if command[0] == "requests.py" or "--requests" in command:
                rows, = match(text, r"(?s)(  request test starts after .*?  crashes during test .*?)\n")
                assert rows.count("  channel ") == (16 if "--requests" in command else 8)
                tests.append(f"{stamp}\n{rows}")
            if group == "cost":
                assert "  layer only CPU ms/tick:" in text
                cost = text
    output.mkdir(parents=True, exist_ok=True)
    with (output / "flights.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, list(flights[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flights)
    for name, sections in (("plans", audit), ("requests", tests), ("coast", coasting),
                           ("sustain", sustained), ("question", pairs)):
        (output / f"{name}.txt").write_text("\n\n".join(sections) + "\n")
    (output / "cost.txt").write_text(cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archives", type=Path, help="directory containing the three original -builder files")
    args = parser.parse_args()
    collect(args.input, args.output, args.archives)
