"""Bench metrics of one life for one seed, nothing saved: python perseed.py spec life seed"""
import sys, json
from lab.bench import run
spec, life, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
res = run(spec, [life], [seed], 1.0, jobs=1, quiet=True)
data = res["lives"][life]
print(json.dumps({"spec": spec, "life": life, "seed": seed, "metrics": data["metrics"], "acted": data["stats"].get("reflex_acted_share"), "falls": data["stats"].get("reflex_falls")}))
