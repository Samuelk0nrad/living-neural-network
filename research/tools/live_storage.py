"""Measure the viewer's storage across its actual body menu without allocating a dense copy.

    PYTHONPATH=. uv run python research/tools/live_storage.py

Short visits test bookkeeping only. They are too short for the colour
encoder to open its learned features. Count the covariance arrays and their
indices separately from weights and from the estimator's own state.
"""

import argparse
import json
from pathlib import Path

from lab.brains.belief import Belief
from lab.brains.steady import Steady
from lab.watch.session import BODIES
from lab.watch.storage import LiveRLS, LiveSession
from research.tools.continuous import check_signals


def measure(unit=6):
    if unit < 3:
        raise ValueError("Give each layout at least three ticks")
    session = LiveSession("stack", "tracker", 0)
    core = session.brain
    estimator = None
    while hasattr(core, "inner"):
        if isinstance(core, Belief):
            estimator = core
        core = core.inner
    if not isinstance(core, Steady) or not isinstance(core.fwd, LiveRLS) or estimator is None:
        raise ValueError("This audit expects the combined controller")
    rows = []
    first = session.body
    for name in [*BODIES, first.key]:
        if session.body.key != name:
            session.enter(name)
        for _ in range(unit):
            session.tick()
            check_signals(session)
        models = [core.fwd, core.val]
        dense = sum(len(m.P)**2 * m.W.itemsize for m in models)
        stored = sum(m.P.nbytes for m in models)
        weights = sum(m.W.nbytes for m in models)
        belief = sum(t.P.nbytes for t in estimator.tracks.values())
        belief_dense = sum(2 * t.size * len(estimator.order)**2 * t.W.itemsize
                           for t in estimator.tracks.values())
        rows.append(dict(layout=name, tick=session.ticks, sensors=core.board.sensor_size,
                         motors=core.board.motor_size, columns=[len(m.P) for m in models],
                         dense_bytes=dense, stored_bytes=stored, weight_bytes=weights,
                         estimator_covariance_bytes=belief, estimator_dense_bytes=belief_dense))
        print(f"{len(rows):2d} {name:37.37s} {dense/2**20:7.1f} -> {stored/2**20:5.1f} MiB   "
              f"estimator {belief/2**20:6.1f} MiB", flush=True)
    if first is not session.body or any(b.wiring.faults for b in session.bodies.values()):
        raise ValueError("Body return or wiring failed")
    return dict(brain=session.spec, seed=session.seed, ticks=session.ticks, visits=rows,
                layouts=len(session.bodies), ticks_per_visit=unit, faults=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticks", type=int, default=6)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = measure(args.ticks)
    if args.save:
        draft = args.save.with_suffix(".part")
        draft.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        draft.replace(args.save)
