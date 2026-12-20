"""Check the two hand-in files and print means and individual seeds."""

import json
import math
from pathlib import Path

RESULTS = Path("research/results")
ROUGH = ("rough_drone", "rough_arm", "rough_cartpole")
PLUG = ("blink", "plug_sensor", "lose_sensor")
EXTRA = ("tracker", "cartpole", "drone", "arm", "motor_flip", "arm_flip", "plug_motor", "junk", "two_bodies")


def check(file, brain, names, baseline):
    data = json.loads((RESULTS / file).read_text())
    path = Path("lab/.cache/open") / baseline
    parent = json.loads(path.read_text()) if path.exists() else None
    assert data["brain"] == brain and data["scale"] == 1 and data["seeds"] == [0, 1, 2]
    assert set(data["lives"]) == set(names) and not data["crashed"]
    print(file)
    for name in names:
        life = data["lives"][name]
        assert life["faults"] == 0 and not life["errors"]
        assert len(life["per_seed"]) == len(life["stats_per_seed"]) == 3
        assert all(math.isfinite(x) for x in life["curve"])
        print(name, "Echo steering fractions", [round(s["echo"], 4) for s in life["stats_per_seed"]])
        previous = parent["lives"].get(name) if parent else None
        if previous:
            print("  Identical 10-second bins", previous["curve"] == life["curve"])
        for key, value in life["metrics"].items():
            per_seed = [s[key] for s in life["per_seed"]]
            assert all(math.isfinite(x) for x in [value, *per_seed])
            numbers = f"  {key:14s} {value: .3f}   " + ", ".join(f"{x: .3f}" for x in per_seed)
            if previous and key in previous["metrics"]:
                old = previous["metrics"][key]
                numbers += f"  parent {old: .3f}  change {value - old:+.3f}"
            print(numbers)


if __name__ == "__main__":
    check("echo.json", "echo", ROUGH + EXTRA + PLUG, "steady.json")
    check("echo-belief.json", "belief:inner='echo'", ROUGH + PLUG, "belief-steady-builder.json")
