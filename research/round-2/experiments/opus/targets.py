# Where is the tracker's target around the times at which one seed of the planner gets stuck?
import numpy as np
from lab.worlds.tracker import Tracker
from lab.worlds import DT
for seed in range(3):
    w = Tracker(seed=seed*1000)
    path = []
    for t in range(int(20*60/DT)):
        w.step({"thrust": np.zeros(2)})
        path.append(w.target.copy())
    path = np.array(path)
    jumps = np.flatnonzero(np.linalg.norm(np.diff(path, axis=0), axis=1) > 0.05)
    print("seed", seed, "max |target|", np.abs(path).max(0).round(2))
    for lo, hi in ((10.3, 11.0), (15.2, 15.8), (18.5, 18.9)):
        sel = [j for j in jumps if lo*3000 <= j < hi*3000]
        print(f"  jumps in min {lo}-{hi}:", [(round(j/3000, 2), path[j].round(2).tolist(), path[j+1].round(2).tolist(), round(float(np.linalg.norm(path[j+1]-path[j])),2)) for j in sel])
    big = sorted(jumps, key=lambda j: -np.linalg.norm(path[j+1]-path[j]))[:6]
    print("  biggest jumps:", [(round(j/3000,2), round(float(np.linalg.norm(path[j+1]-path[j])),2)) for j in sorted(big)])
