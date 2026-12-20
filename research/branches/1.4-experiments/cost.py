"""What the belief layer costs per tick: the same life with a cheap brain alone and inside the layer.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.4-experiments/cost.py [life] [minutes]

Run it alone on an idle machine: the times are wall-clock.
"""

import sys
import time

from lab.brains import load
from lab.life import live
from lab.suite import LIVES

life_name = sys.argv[1] if len(sys.argv) > 1 else "lose_sensor"
minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
life = LIVES[life_name]
life = life.scaled(minutes / sum(p.minutes for p in life.phases))
for spec in ("noise", "belief:inner='noise'"):
    brain = load(spec)(0)
    started = time.perf_counter()
    record = live(life, 0, brain=brain)
    ticks = len(record.valence)
    print(f"{spec:28s} {1000 * (time.perf_counter() - started) / ticks:.3f} ms per tick ({ticks} ticks){'  ERROR' if record.error else ''}")
