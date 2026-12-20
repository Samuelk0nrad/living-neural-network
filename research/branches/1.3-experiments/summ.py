"""Summarise fly.py logs: python summ.py tag [tag ...]"""
import sys, re, glob, os
S = os.path.dirname(os.path.abspath(__file__))
for tag in sys.argv[1:]:
    rows = []
    for f in sorted(glob.glob(f"{S}/{tag}-*.log")):
        t = open(f).read()
        m = re.search(r"last half: air ([\d.]+)%, crashes/min ([\d.]+), valence ([-+\d.]+)", t)
        head = re.search(r"crashes (\d+), reached (\d+), mean valence ([-+\d.]+)", t)
        st = t.strip().splitlines()[-1]
        lg = re.search(r"letgo=([\d.]+)", st); es = re.search(r"engaged_share=([\d.]+)", st)
        if m and head:
            rows.append((os.path.basename(f)[len(tag) + 1:-4], float(m[1]), float(m[2]), float(m[3]), int(head[1]), int(head[2]), float(head[3]), lg[1] if lg else "?", es[1] if es else "?"))
    print(f"== {tag}")
    for r in rows:
        print(f"  {r[0]:8s} last half: air {r[1]:5.1f}% crashes/min {r[2]:5.2f} valence {r[3]:+.3f} | all: crashes {r[4]:3d} reached {r[5]} valence {r[6]:+.3f} letgo {r[7]} engaged {r[8]}")
    if rows:
        import numpy as np
        a = np.array([r[1:4] for r in rows])
        print(f"  mean     last half: air {a[:,0].mean():5.1f}% crashes/min {a[:,1].mean():5.2f} valence {a[:,2].mean():+.3f}")
