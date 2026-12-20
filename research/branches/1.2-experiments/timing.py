"""ms per tick of a brain spec on a life, for a fixed number of seconds of simulated time."""
import sys, time
from lab.suite import LIVES
from lab.life import live
from lab.brains import load
spec, life_name = sys.argv[1], sys.argv[2]
seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 60
life = LIVES[life_name]
life = life.scaled(seconds / 60 / sum(p.minutes for p in life.phases))
rec = live(life, 0, brain=load(spec)(0))
n = len(rec.valence)
print(f"{spec:50s} {life_name:8s} {1000 * rec.seconds / n:6.2f} ms/tick over {n} ticks  mean valence {rec.valence.mean():+.2f} {rec.error[-300:]}")
