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
import re  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from .brains import load  # noqa: E402
from .camera import check_camera  # noqa: E402
from .checkpoint import completed_life  # noqa: E402
from .flight import Flight  # noqa: E402
from .life import Record, live  # noqa: E402
from .progress import Progress  # noqa: E402
from .replay import Recorder, publish  # noqa: E402
from .suite import (  # noqa: E402
    CAMERA, EXAM, FLIGHT, LIVES, MEMORY, PROPERTIES, Performance, measure, partial_scores, properties, segment_means,
)
from .worlds import DT  # noqa: E402

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
RESULTS = ROOT.parent / "research" / "results"
FLIGHTS = RESULTS.parent / "flights"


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


def _one_life(job, resume=None, record_flights=False):
    spec, life_name, seed, scale, stamp = job
    life = LIVES[life_name].scaled(scale)
    brain = load(spec)(seed)
    if life_name in CAMERA:
        check_camera(brain)
    watch = None
    observation_stamp = stamp
    if life_name in (*FLIGHT, "rough_pilot"):
        ticks = sum(round(p.minutes * 60 / DT) for p in life.phases)
        if record_flights:
            watch = Recorder(ticks, spec, life_name, seed)
            # The cache fingerprints the recorder, also include its base class.
            observation_stamp = (stamp, hashlib.sha256((ROOT / "flight.py").read_bytes()).hexdigest())
        else:
            watch = Flight(ticks)
    if resume:
        record, reused, observation = completed_life(CACHE, resume, observation_stamp, spec, life, seed, brain, watch)
        if reused:
            print(f"  resumed {life_name} seed {seed}", flush=True)
    else:
        record = live(life, seed, brain=brain, watch=watch)
        observation = watch.result() if watch is not None else None
    return life_name, seed, record, reference(life_name, seed, scale, stamp), observation


def run(spec: str, lives: list[str], seeds: list[int], scale: float = 1.0, jobs: int | None = None,
        quiet=False, resume: str | None = None, record_flights=False, progress=None):
    """Run `spec` through `lives` and return the full result dictionary."""
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Choose distinct, non-negative seeds.")
    if not lives or len(set(lives)) != len(lives):
        raise ValueError("Choose one or more distinct lives.")
    if jobs is not None and jobs < 1:
        raise ValueError("--jobs must be positive.")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("--scale must be positive and finite.")
    for name in lives:
        for phase in LIVES[name].scaled(scale).phases:
            ticks = [0, *(round(m * 60 / DT) for m, _ in phase.events), round(phase.minutes * 60 / DT)]
            if any(a >= b for a, b in zip(ticks, ticks[1:])):
                raise ValueError(f"--scale is too small for {name}. Every segment needs at least one tick.")
    stamp = _source_stamp()
    work = [(spec, life, seed, scale, stamp) for life in lives for seed in seeds]
    # Start expensive image lives early. Collect in completion order, score in seed order.
    work.sort(key=lambda job: (job[1] not in (*CAMERA, "see"), -sum(p.minutes for p in LIVES[job[1]].phases)))
    records: dict[str, dict[int, Record]] = {life: {} for life in lives}
    references: dict[str, dict[int, dict]] = {life: {} for life in lives}
    observations: dict[str, dict[int, dict]] = {life: {} for life in lives}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(len(work), jobs or os.process_cpu_count() or 1)) as pool:
        futures = [pool.submit(_one_life, job, resume, record_flights) for job in work]
        for done, future in enumerate(as_completed(futures), 1):
            life, seed, record, ref, observation = future.result()
            records[life][seed] = record
            references[life][seed] = ref
            if observation is not None:
                observations[life][seed] = observation
            if progress is not None:
                progress.completed(life, seed, record)
            if not quiet:
                print(f"\r  {done}/{len(work)} lives done, last: {life} seed {seed:<3}      ", end="", flush=True)
    if not quiet:
        print(f"\r  {len(work)} lives in {time.perf_counter() - started:.0f} s" + " " * 20)

    result = {"brain": spec, "seeds": seeds, "scale": scale, "world_stamp": stamp, "lives": {}}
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
        if observations[life]:
            rows = [observations[life][s] for s in seeds]
            if record_flights:
                recordings = [row.pop("recording") for row in rows]
                if not failed and not any(r.faults for r in recs):
                    result["lives"][life]["replay_per_seed"] = [publish(data, FLIGHTS) for data in recordings]
            result["lives"][life]["flight_per_seed"] = rows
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
    def fmt(metrics):
        return "  ".join(f"{key} {value:+.2f}" if value is not None else f"{key} n/a" for key, value in metrics.items())

    print(f"\n{result['brain']}   (seeds {result['seeds']}, scale {result['scale']})")
    for life, data in result["lives"].items():
        if data["metrics"] is None:
            print(f"  {life:12s} CRASHED: {data['errors'][0].strip().splitlines()[-1]}")
            continue
        numbers = fmt(data["metrics"])
        extra = f"  [{data['ms_per_tick']:.2f} ms/tick"
        if data["prediction_skill"] is not None:
            extra += f", prediction {data['prediction_skill']:+.2f}"
        if data["faults"]:
            extra += f", {data['faults']} bad commands"
        print(f"  {life:12s} {numbers}{extra}]")
        if per_seed:
            for seed, alone in zip(result["seeds"], data.get("per_seed") or []):
                print(f"  {'':12s} seed {seed}: {fmt(alone)}")
            for seed, flight in zip(result["seeds"], data.get("flight_per_seed") or []):
                print(f"  {'':12s} seed {seed}: {flight['targets']} targets, {flight['crashes']} crashes, "
                      f"{flight['airborne_min']:.2f} min airborne, {flight['last_half_air_pct']:.1f}% up in second half")
    scores = result["scores"]
    partial = partial_scores(result["lives"], scores)
    print("  " + "  ".join(f"{key} {scores[key]:.2f}{'*' if key in partial else ''}"
                            for key in (*PROPERTIES, "overall", "rough", "camera", "exam") if key in scores))
    if partial:
        print("  * Measured on only part of the group.")


def result_name(brain, name, scale, first_seed, count):
    """Keep distinct seed cohorts and quick runs out of the default result file."""
    if name is None:
        name = re.sub(r"[^\w.-]+", "-", brain.replace("=", "").replace("'", "")).strip("-")
        if first_seed or count != 3:
            name += f"-seeds-{first_seed}-{first_seed + count - 1}"
    if not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
        raise ValueError("Use letters, numbers, underscores, dots or dashes in --name.")
    if scale != 1.0:
        name += f"-x{scale:g}"
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("brain", help="module in lab/brains, optionally with options: name:key=value,key=value")
    parser.add_argument(
        "--lives",
        default="all",
        help="comma-separated life names and groups: 'all' (default: every standard life), 'camera', 'exam'",
    )
    parser.add_argument("--seeds", type=int, default=3, help="how many seeds (default 3)")
    parser.add_argument("--first-seed", type=int, default=0, help="first seed in the run, e.g. 3 for seeds 3, 4, 5")
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every duration (0.25 = quick look)")
    parser.add_argument("--jobs", type=int, default=None, help="parallel processes")
    parser.add_argument("--name", default=None, help="name of the result file (default: the brain spec)")
    parser.add_argument("--per-seed", action="store_true", help="also print every seed alone (always saved)")
    parser.add_argument("--resume", metavar="LABEL", help="checkpoint completed seeds and reuse only runs with this label and identical inputs")
    parser.add_argument("--record-flights", action="store_true", help="save 3D playback of each measured quadcopter flight")
    args = parser.parse_args()

    lives = choose_lives(args.lives)
    try:
        name = result_name(args.brain, args.name, args.scale, args.first_seed, args.seeds)
        seeds = list(range(args.first_seed, args.first_seed + args.seeds))
        with Progress(name, len(seeds) * len(lives)) as progress:
            result = run(args.brain, lives, seeds, args.scale, args.jobs, resume=args.resume,
                         record_flights=args.record_flights, progress=progress)
            show(result, args.per_seed)
            RESULTS.mkdir(parents=True, exist_ok=True)
            path = RESULTS / f"{name}.json"
            draft = path.with_suffix(f".{os.getpid()}.tmp")
            draft.write_text(json.dumps(result, indent=1, allow_nan=False))
            draft.replace(path)
    except ValueError as error:
        parser.error(str(error))
    print(f"  saved {path}")


if __name__ == "__main__":
    main()
