"""Run many (spec, life, seed) jobs with a concurrency limit read from a file, so it can be raised mid-run.

From the repository root:
PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.1-experiments/sched.py QUEUE.txt OUT.jsonl [LIMITFILE]
QUEUE lines: spec|life|seed|scale   (blank lines and # comments ignored)
Finished jobs already in OUT.jsonl are skipped, so a run can be restarted.
LIMITFILE holds the number of jobs at a time (default 6 when it is missing).
"""

import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import job  # noqa: E402

from lab.bench import _source_stamp  # noqa: E402
from lab.suite import LIVES  # noqa: E402


def limit(path):
    try:
        return max(1, int(open(path).read().strip()))
    except Exception:
        return 6


def main():
    queue_path, out_path = sys.argv[1:3]
    limit_path = sys.argv[3] if len(sys.argv) > 3 else ""
    stamp = _source_stamp()
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            r = json.loads(line)
            done.add((r["spec"], r["life"], r["seed"], r["scale"]))
    todo = []
    for line in open(queue_path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        spec, life, seed, scale = line.split("|")
        key = (spec, life, int(seed), float(scale))
        if key not in done:
            todo.append(key)
    todo.sort(key=lambda k: -sum(p.minutes for p in LIVES[k[1]].phases) * k[3])
    print(f"{len(todo)} jobs to do", flush=True)
    started = time.time()
    running = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        while todo or running:
            while todo and len(running) < limit(limit_path):
                spec, life, seed, scale = todo.pop(0)
                fut = pool.submit(job, (spec, life, seed, scale, stamp))
                running[fut] = (spec, life, seed, scale)
            finished, _ = wait(list(running), timeout=10, return_when=FIRST_COMPLETED)
            for fut in finished:
                spec, life, seed, scale = running.pop(fut)
                try:
                    r = fut.result()
                except Exception as exc:  # noqa: BLE001
                    r = dict(spec=spec, life=life, seed=seed, metrics=None, error=repr(exc))
                r["scale"] = scale
                with open(out_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
                m = r.get("metrics")
                ms = "  ".join(f"{k} {v:+.2f}" for k, v in m.items()) if m else "CRASH " + str(r.get("error"))[-300:]
                print(f"[{time.time() - started:5.0f}s] {spec:55s} {life:11s} s{seed}  {ms}  ({r.get('ms', 0):.2f} ms)"
                      f"  left {len(todo)}", flush=True)


if __name__ == "__main__":
    main()
