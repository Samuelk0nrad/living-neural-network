"""Like the bench, but prints learn / final per seed and the ms per tick.
usage: perseed.py SPEC LIVES SCALE NSEEDS JOBS [TAG]   (several specs separated by ';')"""
import sys, json, os, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from lab.bench import _one_life, _source_stamp
from lab.suite import Performance

specs, lives, scale, nseeds, jobs = sys.argv[1].split(";"), sys.argv[2].split(","), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
tag = sys.argv[6] if len(sys.argv) > 6 else "run"
stamp = _source_stamp()
work = [(spec, life, seed, scale, stamp) for spec in specs for life in lives for seed in range(int(__import__("os").environ.get("SEED0", 0)), int(__import__("os").environ.get("SEED0", 0)) + nseeds)]
out = {}
t0 = time.time()
with ProcessPoolExecutor(max_workers=jobs) as pool:
    for job, (life, seed, rec, ref) in zip(work, pool.map(_one_life, work, chunksize=1)):
        p = Performance([rec], [ref])
        last = min(5 * scale, 5) if scale < 1 else 5
        r = {"learn": p(0), "final": p(0, last=5 * scale), "ms": 1000 * rec.seconds / len(rec.valence), "err": rec.error[-200:]}
        out.setdefault(job[0], {}).setdefault(life, {})[seed] = r
for spec in specs:
    for life in lives:
        rs = out[spec][life]
        fin = [rs[s]["final"] for s in sorted(rs)]
        lrn = [rs[s]["learn"] for s in sorted(rs)]
        ms = np.mean([rs[s]["ms"] for s in rs])
        errs = [rs[s]["err"] for s in rs if rs[s]["err"]]
        print(f"{spec:45s} {life:8s} final {np.mean(fin):+.2f} [{' '.join(f'{x:+.2f}' for x in fin)}]  learn {np.mean(lrn):+.2f}  {ms:5.1f} ms {errs[:1]}", flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"ps-{tag}.json"), "w"), indent=1)
print(f"{time.time()-t0:.0f} s")
