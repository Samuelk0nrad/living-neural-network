"""Every ingredient of the belief switched off, measured directly (track.py, Hand inside).

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.4-experiments/ablate.py [minutes] [seeds] [jobs] [variants...]

Defaults: 3-minute lives, seeds 0,1,2, 6 processes, every ingredient. For each variant it
runs `track.py "belief:<ingredient>=False+hand"` on blink, plug_sensor and lose_sensor and
prints the mean over the seeds of:

  blink   hid v   valence while the target is hidden
  blink   hid e   mean absolute error of the camera belief while hidden (raw readings: zeros)
  plug    v       valence with the sonar alone (first phase)
  plug    e       root mean square error of the sonar belief in that phase
  lose    v       valence after the camera died
  lose    e       root mean square error of the camera belief after it died

"raw" is the hand-written controller with no layer (`none+hand`): what the readings alone give.
track.py logs no beliefs without a layer, so "raw" has valences only (errors print as nan).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
INGREDIENTS = ["model", "gap", "trend", "stale", "blanks", "noise", "fill", "fallback"]


def spec_of(variant):
    if variant == "raw":
        return "none+hand"
    if variant == "full":
        return "belief+hand"
    return f"belief:{variant}=False+hand"


def run(spec, life, minutes, seed):
    out = subprocess.run(
        [sys.executable, os.path.join(HERE, "track.py"), spec, life, str(minutes), str(seed)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": ".", "OMP_NUM_THREADS": "1"},
    ).stdout
    lines = out.splitlines()
    numbers = {}
    if life == "blink":
        m = re.search(r"\(hidden ([+-][\d.]+)\)", out)
        e = re.search(r"camera/hidden rms [\d.]+/[\d.]+ mean\|e\| ([\d.]+)/([\d.]+)", out)
        if m:
            numbers = {"v": float(m.group(1)), "e": float(e.group(1)) if e else float("nan")}
    else:
        key, role = ("start", "sonar") if life == "plug_sensor" else ("fail:camera", "camera")
        for line in lines:
            if line.strip().startswith(key):
                v = re.search(r"valence ([+-][\d.]+)", line)
                e = re.search(rf"{role} rms ([\d.]+)/([\d.]+)", line)
                if v:
                    numbers = {"v": float(v.group(1)), "e": float(e.group(1)) if e else float("nan")}
    return numbers


def main():
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    variants = sys.argv[4:] or ["raw", "full"] + INGREDIENTS
    lives = ["blink", "plug_sensor", "lose_sensor"]
    tasks = [(v, life, s) for v in variants for life in lives for s in seeds]
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(lambda t: run(spec_of(t[0]), t[1], minutes, t[2]), tasks))
    table = {}
    for (v, life, s), r in zip(tasks, results):
        table.setdefault((v, life), []).append(r)
    print(f"{minutes}-minute lives, seeds {seeds}, Hand inside; means over seeds (n = seeds that ran)")
    print(f"{'variant':10s} {'blink hid v':>11s} {'hid e':>6s} {'plug v':>7s} {'plug e':>7s} {'lose v':>7s} {'lose e':>7s}")
    for v in variants:
        cells = []
        for life in lives:
            rs = [r for r in table[(v, life)] if r]
            for k in ("v", "e"):
                cells.append(sum(r[k] for r in rs) / len(rs) if rs else float("nan"))
        print(f"{v:10s} {cells[0]:+11.3f} {cells[1]:6.3f} {cells[2]:+7.3f} {cells[3]:7.3f} {cells[4]:+7.3f} {cells[5]:7.3f}")


if __name__ == "__main__":
    main()
