"""Cost per tick in `scene`, in process CPU time, several brains in turn.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.2.1-experiments/cost.py MINUTES SPEC [SPEC ...]

Each brain lives MINUTES in `look` (seed 0), twice, alternating with the others. "still"
is the world alone (the body drawn and simulated, no brain), so the brain's share is the
difference. For `eyes` the learning ticks (the first minute or so) and the seeing ticks
are timed apart: the eye's learning costs a little more than its seeing.
"""

import sys
import time

from lab.brains import load
from lab.life import Life, Phase, live

minutes = float(sys.argv[1])
specs = sys.argv[2:]
life = Life("look", (Phase("scene", minutes),))
res = {s: [] for s in specs}
for rep in range(2):
    for spec in specs:
        stamps = []
        brain = None if spec == "still" else load(spec)(0)
        def watch(tick, *args):
            stamps.append(time.process_time())

        t = time.process_time()
        r = live(life, 0, brain=brain, policy="still" if brain is None else "brain", watch=watch)
        if r.error or r.faults:
            raise RuntimeError(r.error or f"{r.faults} bad commands")
        total = (time.process_time() - t) / len(r.valence) * 1e3
        line = f"{total:.2f}"
        eye = next(iter(getattr(brain, "eyes", {}).values()), None)
        if eye is not None and eye.ready:
            opened = int(eye.n)
            if 0 < opened < len(stamps) - 100:
                before = (stamps[opened - 1] - t) / opened * 1e3
                after = (stamps[-1] - stamps[opened]) / (len(stamps) - opened - 1) * 1e3
                line += f" (learning {before:.2f}, seeing {after:.2f})"
        res[spec].append(line)
for spec, v in res.items():
    print(f"{spec:40s} " + " | ".join(v) + " ms/tick", flush=True)
