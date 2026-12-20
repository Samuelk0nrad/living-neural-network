"""Put a brain through the standard lives and score it.

    uv run -m lab.bench reflex                        # every life except the exam, 3 seeds
    uv run -m lab.bench reflex --lives tracker,arm    # only some lives
    uv run -m lab.bench senses --lives all,camera     # groups and single lives can be mixed
    uv run -m lab.bench reflex --scale 0.25           # every life four times shorter
    uv run -m lab.bench "reflex:gain=2.0" --name try2 # constructor options, own result name
    uv run -m lab.bench reflex --lives arm --per-seed # also print every seed alone

Results go to `research/results/<name>.json`.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one life per process; more threads only fight each other

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from .brains import load  # noqa: E402
from .checkpoint import completed_life  # noqa: E402
from .life import Record, live  # noqa: E402
from .suite import CAMERA, EXAM, LIVES, MEMORY, PROPERTIES, Performance, measure, properties, segment_means  # noqa: E402
from .worlds import DT  # noqa: E402

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RESULTS = ROOT.parent / "research" / "results"


def _source_stamp() -> str:
    """Changes whenever the worlds or the life runner change, so stale references are not reused."""
    digest = hashlib.sha1()
    for path in sorted([*(ROOT / "worlds").glob("*.py"), ROOT / "life.py"]):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def reference(life_name: str, seed: int, scale: float, stamp: str) -> dict:
    """Mean valence of the expert, the random and the motionless policy in one life (cached)."""
    life = LIVES[life_name].scaled(scale)
    key = hashlib.sha1(f"{stamp}/{life!r}/{seed}".encode()).hexdigest()[:16]
    path = CACHE / f"{life_name}-{seed}-{key}.json"
    seconds = life_name in MEMORY  # these lives are measured in stretches of a few seconds
    if path.exists():
        out = json.loads(path.read_text())
        if not seconds or "seconds" in out["expert"][0]:  # written before the memory lives kept every second?
            return out
    out = {policy: segment_means(live(life, seed, policy=policy), seconds) for policy in ("expert", "random", "still")}
    CACHE.mkdir(exist_ok=True)
    # Written under another name first: several runs may want the same reference at once.
    draft = path.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(out))
    draft.replace(path)
    return out


def _mark(segment) -> str:
    """Label of a segment in the result file; a phase start says which body it starts in."""
    return f"start:{segment.world}" if segment.label == "start" else segment.label


def choose_lives(spec: str) -> list[str]:
    """A comma-separated list of life names and groups.

    `all` is every standard life (without the camera lives and the exam), `camera` the
    lives with a real picture, `exam` exactly the exam.
    """
    groups = {
        "all": [life for life in LIVES if life not in EXAM and life not in CAMERA],
        "camera": list(CAMERA),
        "exam": list(EXAM),
    }
    lives = []
    for item in spec.split(","):
        if item not in groups and item not in LIVES:
            raise SystemExit(f"no life or group called {item!r}; groups: {', '.join(groups)}; lives: {', '.join(LIVES)}")
        lives += [life for life in groups.get(item, [item]) if life not in lives]
    return lives


def _one_life(job, resume=None):
    spec, life_name, seed, scale, stamp = job
    life = LIVES[life_name].scaled(scale)
    brain = load(spec)(seed)
    if resume:
        record, reused = completed_life(CACHE, resume, stamp, spec, life, seed, brain)
        if reused:
            print(f"  resumed {life_name} seed {seed}", flush=True)
    else:
        record = live(life, seed, brain=brain)
    return life_name, seed, record, reference(life_name, seed, scale, stamp)


def run(spec: str, lives: list[str], seeds: list[int], scale: float = 1.0, jobs: int | None = None,
        quiet=False, resume: str | None = None):
    """Run `spec` through `lives` and return the full result dictionary."""
    stamp = _source_stamp()
    work = [(spec, life, seed, scale, stamp) for life in lives for seed in seeds]
    # Start expensive image lives early. Collect in completion order, score in seed order.
    work.sort(key=lambda job: (job[1] not in (*CAMERA, "see"), -sum(p.minutes for p in LIVES[job[1]].phases)))
    records: dict[str, dict[int, Record]] = {life: {} for life in lives}
    references: dict[str, dict[int, dict]] = {life: {} for life in lives}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=jobs or min(len(work), os.cpu_count() or 1)) as pool:
        futures = [pool.submit(_one_life, job, resume) for job in work]
        for done, future in enumerate(as_completed(futures), 1):
            life, seed, record, ref = future.result()
            records[life][seed] = record
            references[life][seed] = ref
            if not quiet:
                print(f"\r  {done}/{len(work)} lives done, last: {life} seed {seed:<3}      ", end="", flush=True)
    if not quiet:
        print(f"\r  {len(work)} lives in {time.perf_counter() - started:.0f} s" + " " * 20)

    result = {"brain": spec, "seeds": seeds, "scale": scale, "lives": {}}
    for life in lives:
        recs = [records[life][s] for s in seeds]
        refs = [references[life][s] for s in seeds]
        perf = Performance(recs, refs)
        ticks = len(recs[0].valence)
        skill = perf.prediction_skill()
        failed = any(r.error for r in recs)
        result["lives"][life] = {
            "metrics": measure(life, perf) if not failed else None,
            # The same numbers for each seed alone, on the same scale: a mean can hide one seed that failed.
            "per_seed": [measure(life, Performance([rec], refs)) for rec in recs] if not failed else None,
            "curve": perf.curve(),
            "marks": [[s.start * DT / 60, _mark(s)] for s in recs[0].segments],
            "ms_per_tick": float(np.mean([r.seconds for r in recs]) / ticks * 1000),
            "faults": int(sum(r.faults for r in recs)),
            "jerk": float(np.mean([r.jerk for r in recs])),
            "errors": [r.error for r in recs if r.error],
            "prediction_skill": skill,
            "stats": recs[0].stats,
            "stats_per_seed": [r.stats for r in recs],
        }
    ok = {life: data["metrics"] for life, data in result["lives"].items() if data["metrics"]}
    crashed = [life for life, data in result["lives"].items() if not data["metrics"]]
    # A life in which the brain crashed counts as zero everywhere.
    for life in crashed:
        record = records[life][seeds[0]]
        blank = Performance([record], [references[life][seeds[0]]])
        ok[life] = {key: 0.0 for key in measure(life, blank)}
    result["scores"] = properties(ok)
    result["crashed"] = crashed
    return result


def show(result: dict, per_seed: bool = False) -> None:
    print(f"\n{result['brain']}   (seeds {result['seeds']}, scale {result['scale']})")
    for life, data in result["lives"].items():
        if data["metrics"] is None:
            print(f"  {life:12s} CRASHED: {data['errors'][0].strip().splitlines()[-1]}")
            continue
        numbers = "  ".join(f"{key} {value:+.2f}" for key, value in data["metrics"].items())
        extra = f"  [{data['ms_per_tick']:.2f} ms/tick"
        if data["prediction_skill"] is not None:
            extra += f", prediction {data['prediction_skill']:+.2f}"
        if data["faults"]:
            extra += f", {data['faults']} bad commands"
        print(f"  {life:12s} {numbers}{extra}]")
        if per_seed:
            for seed, alone in zip(result["seeds"], data.get("per_seed") or []):
                print(f"  {'':12s} seed {seed}: " + "  ".join(f"{key} {value:+.2f}" for key, value in alone.items()))
    scores = result["scores"]
    print("  " + "  ".join(f"{key} {scores[key]:.2f}" for key in (*PROPERTIES, "overall", "rough", "camera", "exam") if key in scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("brain", help="module in lab/brains, optionally with options: name:key=value,key=value")
    parser.add_argument(
        "--lives",
        default="all",
        help="comma-separated life names and groups: 'all' (default: every standard life), 'camera', 'exam'",
    )
    parser.add_argument("--seeds", type=int, default=3, help="how many seeds (default 3)")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every duration (0.25 = quick look)")
    parser.add_argument("--jobs", type=int, default=None, help="parallel processes")
    parser.add_argument("--name", default=None, help="name of the result file (default: the brain spec)")
    parser.add_argument("--per-seed", action="store_true", help="also print every seed alone (always saved)")
    parser.add_argument("--resume", metavar="LABEL", help="checkpoint completed seeds and reuse only runs with this label and identical inputs")
    args = parser.parse_args()

    lives = choose_lives(args.lives)
    result = run(args.brain, lives, list(range(args.seeds)), args.scale, args.jobs, resume=args.resume)
    show(result, args.per_seed)
    RESULTS.mkdir(parents=True, exist_ok=True)
    name = args.name or args.brain.replace(":", "-").replace("=", "").replace(",", "-")
    if args.scale != 1.0:
        name += f"-x{args.scale:g}"
    path = RESULTS / f"{name}.json"
    draft = path.with_suffix(f".{os.getpid()}.tmp")
    draft.write_text(json.dumps(result, indent=1))
    draft.replace(path)
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
