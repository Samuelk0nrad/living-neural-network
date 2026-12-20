"""Restart a live learner in fresh interpreters and compare every tick to uninterrupted play.

    PYTHONPATH=. uv run python research/tools/resume_life.py stack

Use only a private temporary directory. No user slots or benchmark files
are opened. The extra stop in the picture task is during visual learning.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import tempfile

import numpy as np

from lab.watch.archive import LifeFile
from lab.watch.session import Session
from lab.worlds import DT
from research.tools.continuous import PLAN, TRACKER, check_signals


def stages():
    for body, events, duration in PLAN:
        if body == "scene" and duration == 13:
            yield body, events, 6
            yield body, (), 7
        else:
            yield body, events, duration


def signature(s):
    """Compare every signal in a tick, including the 49,152-value camera."""
    h = sha256()
    h.update(np.asarray([s.ticks, s.valence, *s.smooth, *s.body.sums], dtype="<f8").tobytes())
    for signals in (s.commands, s.actions, s.brain.prediction, s.body.senses):
        if signals is None:
            h.update(b"none")
            continue
        h.update(json.dumps(sorted(signals), separators=(",", ":")).encode())
        for key in sorted(signals):
            a = np.asarray(signals[key])
            h.update(repr((a.dtype.str, a.shape)).encode())
            h.update(a.tobytes())
    return h.digest()


def part(session, step, unit):
    body, events, length = step
    if session.body.key != body:
        session.enter(body)
    for event in events:
        if event not in {entry["name"] for entry in session.actions_menu()}:
            raise ValueError(f"{body} has no event {event}")
        session.event(event)
    trace = []
    for _ in range(unit * length):
        session.tick()
        check_signals(session)
        trace.append(signature(session))
    return trace


def continued(directory, spec, seed, step, unit, start):
    """This process handles exactly one stage, then exits."""
    with LifeFile("test", directory) as slot:
        session = Session(spec, TRACKER, seed, archive=slot)
        if session.ticks != start or (start > 0 and session.saved["tick"] != start):
            raise AssertionError(f"Expected a restart at {start}, got {session.saved}")
        values = part(session, step, unit)
        session.stop()
        if session.saved["tick"] != start + len(values) or session.saved["error"]:
            raise AssertionError(session.saved)
        return values, slot.path.stat().st_size, os.getpid()


def run(spec="stack", seed=0, unit=250):
    if unit <= 0:
        raise ValueError("A stage needs at least one tick.")
    uninterrupted = Session(spec, TRACKER, seed)
    total = sha256()
    rows = []
    with tempfile.TemporaryDirectory() as root:
        for i, step in enumerate(stages(), start=1):
            start = uninterrupted.ticks
            expected = part(uninterrupted, step, unit)
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
                observed, size, pid = pool.submit(continued, root, spec, seed, step, unit, start).result()
            if pid == os.getpid():
                raise AssertionError("The continuation did not start in a fresh process")
            for tick, (a, b) in enumerate(zip(expected, observed, strict=True), start + 1):
                if a != b:
                    raise AssertionError(f"First divergent tick {tick}, stage {i} in {step[0]}")
                total.update(a)
            rows.append(dict(start=start, end=uninterrupted.ticks, body=step[0],
                             events=step[1], bytes=size))
            print(f"{i:2}  {uninterrupted.ticks:6} identical ticks  {step[0]}  {size / 2**20:.1f} MiB",
                  flush=True)
    return dict(brain=spec, seed=seed, unit_ticks=unit, restarts=len(rows) - 1,
                ticks=uninterrupted.ticks, seconds=uninterrupted.ticks * DT,
                signal_digest=total.hexdigest(), events=sum(len(r["events"]) for r in rows),
                bodies=len(uninterrupted.bodies), stages=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brain", nargs="?", default="stack")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=250)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    saved = run(args.brain, args.seed, args.ticks)
    if args.save:
        draft = args.save.with_suffix(".part")
        draft.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n")
        draft.replace(args.save)
    print({k: v for k, v in saved.items() if k != "stages"})
