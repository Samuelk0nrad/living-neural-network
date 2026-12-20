"""The bench's numbers for a brain on some lives, printed per seed, nothing saved.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3.1-experiments/benchnums.py \
        <brain spec> <lives, comma-separated> [seeds, default 0,1,2] [jobs, default 3] [scale, default 1.0]

Used for the lives that are measured but not handed in as a result file (`rough_pilot`, and the
layer with a bad brain inside: `"reflex2:inner='noise'"`, `"reflex2:inner='test_push'"`). Same measure
as `lab.bench`. The test brains of `inners.py` can be put inside as `test_push`, `test_axis`,
`test_still`, `test_wander`.
"""
import multiprocessing
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inners
from lab.bench import run, show

# The test brains of inners.py, loadable for this measurement only as `test_<name>`, for example
# "reflex2:inner='test_push'" (registered in this process; the bench's workers are forked from it).
for _name, _cls in {"push": inners.Push, "axis": inners.AxisTumble, "still": inners.Still, "wander": inners.Wander}.items():
    _module = types.ModuleType(f"lab.brains.test_{_name}")
    _module.BRAIN = _cls
    sys.modules[_module.__name__] = _module
multiprocessing.set_start_method("fork", force=True)

spec, lives = sys.argv[1], sys.argv[2].split(",")
seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [0, 1, 2]
jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
scale = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
result = run(spec, lives, seeds, scale, jobs=jobs, quiet=True)
show(result, per_seed=True)
for life, data in result["lives"].items():
    st = data["stats_per_seed"]
    keys = ("reflex_reach", "reflex_brain_falls", "reflex_loop_falls", "reflex_letgo", "reflex_trials", "reflex_engaged_share", "reflex_trials_stopped")
    for seed, s in zip(seeds, st):
        print(f"  {life} seed {seed}: " + " ".join(f"{k.replace('reflex_', '')}={s[k]:.3g}" for k in keys if k in s))
