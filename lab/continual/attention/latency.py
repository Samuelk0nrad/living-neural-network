"""Time a complete frozen controller cycle separately from simulator physics."""

import argparse
import json
import os
import platform
from functools import partial
from itertools import count
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ...worlds.base import DT
from .. import command_interval, control_selection, file_trials
from .. import screen as trials
from ..context import ContextAgent
from ..lifetime import GeneratedBody
from . import fit, screen, trust

OUTPUT = trust.FOLDER / "data/latency.json"
LAYOUTS = {"rover": (2, 2), "arm": (8, 2), "quad": (38, 4), "generated": (30, 8)}
SEED = 44004
TICKS = 4
BLOCK = command_interval.DURATION // TICKS
DEADLINE = round(TICKS * DT * 1e9)
PHASES = ("menu", "choose", "physics", "observe")
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
CASES = tuple((341, k) for k in trust.CASES) + ((460, "fixed8"),)


def _menus(seed, motors):
    """Include the actual bank setup on the first choice of each block."""
    for visit in count():
        for raw in command_interval.proposals(seed, motors, TICKS, "budget", visit=visit):
            yield control_selection.transform(raw, "radius-square")


def _body(name, seed):
    sensors, motors = LAYOUTS[name]
    if name == "generated":
        body = GeneratedBody("slide", seed, sensors=sensors, motors=motors)
        body.world.ticks = TICKS
        step = body.step
    else:
        body = trials.body(name, seed)
        step = partial(body.step, ticks=TICKS)
    if (len(body.observation), body.motors) != (sensors, motors):
        raise ValueError(f"Unexpected channel counts for {name}")
    return body, step


def _observe(agent, body, before, action, reward):
    after = np.append(body.observation, reward)
    agent.observe(action, after - before, before=before)
    return after


def _cycle(agent, body, step, before, menus):
    start = perf_counter_ns()
    menu = next(menus)
    ready = perf_counter_ns()
    # This is the live scoring path: fit from real memory, forecast and
    # score twice, add scores and copy the winning motor vector.
    command = agent.choose(before, menu, horizon=2, reward=True)
    sent = perf_counter_ns()
    reward = step(command)
    stepped = perf_counter_ns()
    after = _observe(agent, body, before, command, reward)
    end = perf_counter_ns()
    return after, len(menu), (ready - start, sent - ready, stepped - sent, end - stepped)


def _stats(ns):
    quantiles = np.percentile(ns, (50, 95, 99)) / 1000
    return {
        "n": len(ns),
        **dict(zip(("p50", "p95", "p99"), np.round(quantiles, 3).tolist(), strict=True)),
        "max": float(ns.max() / 1000),
        "misses": int(np.count_nonzero(ns > DEADLINE)),
    }


def summarize(samples_ns, warmup):
    """Microseconds. Compute each cycle total before taking any quantiles."""
    raw = np.asarray(samples_ns)
    if raw.ndim != 2 or raw.shape[1] != len(PHASES) or raw.dtype.kind != "i" or np.any(raw < 0):
        raise ValueError("Expected integer nanoseconds per cycle and phase")
    if not len(raw) or len(raw) % 2 or type(warmup) is not int or warmup < 1:
        raise ValueError("Expected complete menu pairs after at least one warm-up cycle")
    times = dict(zip(PHASES, raw.T, strict=True))
    times["loop"] = raw.sum(axis=1)
    times["controller"] = times["loop"] - times["physics"]
    steps = np.arange(warmup, warmup + len(raw))
    result = {k: _stats(v) for k, v in times.items()}
    for phase in (0, 1):
        result[f"menu{19 + 2 * phase}"] = _stats(times["controller"][steps % 2 == phase])
    refills = times["menu"][steps % BLOCK == 0]
    result["refill"] = _stats(refills) if len(refills) else None
    return result


def measure(net, seed, *, samples=1000, warmup=50, prefill=32):
    """Return one timing record per layout. Run on a single CPU with single-thread BLAS.

    The cold choice is the first of the warm-up cycles. Warm samples include
    the generator's periodic refill. The caller owns model loading and affinity.
    """
    if any(type(x) is not int or x < 1 for x in (samples, warmup, prefill)) or samples % 2:
        raise ValueError("Use positive integer counts with an even number of samples")
    preload = max(32, prefill, net.history, net.reward_window)
    results = {}
    for name, (sensors, motors) in LAYOUTS.items():
        body, step = _body(name, seed)
        before = np.append(body.observation, 0.0)
        agent = ContextAgent(net, "frozen", seed)
        agent.connect(sensors + 1, motors)
        rng = np.random.default_rng([seed, 7306, sensors, motors])
        for command in rng.uniform(-1, 1, (preload, motors)):
            before = _observe(agent, body, before, command, step(command))
        if not np.all(agent.memory[:, -1] == 1):
            raise ValueError("The controller history was not populated")
        menus = _menus(seed, motors)
        durations = np.empty((warmup + samples, len(PHASES)), dtype=np.int64)
        for i in range(len(durations)):
            before, size, durations[i] = _cycle(agent, body, step, before, menus)
            if size != 19 + 2 * (i % 2):
                raise ValueError("Expected alternating menus of 19 and 21 commands")
        warm = durations[warmup:]
        results[name] = {
            "sensors": sensors,
            "motors": motors,
            "prefill": preload,
            "warmup": warmup,
            "cold_ns": durations[0].tolist(),
            "samples_ns": warm.tolist(),
            "us": summarize(warm, warmup),
        }
    return results


def study(*, base=None, folder=fit.OUTPUT):
    """Verify the original files and time each distinct estimator once."""
    threads = {k: os.getenv(k) for k in THREADS}
    if any(n != "1" for n in threads.values()):
        raise ValueError("Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before startup")
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    info = Path("/proc/cpuinfo")
    cpu = platform.processor()
    if info.exists():
        names = (s.split(":", 1)[1].strip() for s in info.read_text().splitlines() if s.startswith("model name"))
        cpu = next(names, cpu)
    records = []
    path = trust.base_file(341) if base is None else trust.base_file(341, base)
    if file_trials.fingerprint(path) != file_trials.fingerprint(file_trials.FOLDER / file_trials.FILES[341][0]):
        raise ValueError("The 341 baseline differs from the original viewer file")
    for init, case in CASES:
        original = path if init == 341 else file_trials.FOLDER / file_trials.FILES[init][0]
        net, source = screen.estimator(original, init, case, folder)
        row = {k: source[k] for k in ("init", "case", "parameters", "source", "weights") if k in source}
        row["layouts"] = measure(net, SEED)
        records.append(row)
        print(init, case, {k: v["us"]["controller"]["p99"] for k, v in row["layouts"].items()}, flush=True)
    return {
        "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "threads": threads,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "blas": {k: blas.get(k) for k in ("name", "version")},
        "seed": SEED,
        "ticks": TICKS,
        "deadline_ns": DEADLINE,
        "menu_block": BLOCK,
        "phases": PHASES,
        "runs": records,
    }


def verify(data):
    """Rebuild the reported timings from integer phase durations without running any models."""
    if (
        tuple(data["phases"]) != PHASES
        or (data["seed"], data["deadline_ns"], data["ticks"], data["menu_block"]) != (SEED, DEADLINE, TICKS, BLOCK)
        or data["threads"] != dict.fromkeys(THREADS, "1")
        or tuple((r["init"], r["case"]) for r in data["runs"]) != CASES
    ):
        raise ValueError("Unexpected timing protocol")
    trained = {r["case"]: r for r in json.loads(screen.SOURCE.read_text())["runs"] if r["init"] == 341}
    for r in data["runs"]:
        original = file_trials.FOLDER / file_trials.FILES[r["init"]][0]
        if r["source"] != file_trials.fingerprint(original) or set(r["layouts"]) != set(LAYOUTS):
            raise ValueError("Unexpected base file or layouts")
        if r["init"] == 341:
            saved = trained[r["case"]]
            if any(r.get(k) != saved.get(k) for k in ("source", "weights", "parameters")):
                raise ValueError("The timed model differs from its development record")
        for name, row in r["layouts"].items():
            cold = np.asarray(row["cold_ns"])
            if (
                (row["sensors"], row["motors"]) != LAYOUTS[name]
                or (row["prefill"], row["warmup"], len(row["samples_ns"])) != (32, 50, 1000)
                or cold.shape != (len(PHASES),)
                or cold.dtype.kind != "i"
                or np.any(cold < 0)
                or summarize(row["samples_ns"], row["warmup"]) != row["us"]
            ):
                raise ValueError(f"Incorrect timing record for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--folder", type=Path, default=fit.OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--check", action="store_true", help="Validate the saved measurements without retiming")
    args = parser.parse_args()
    if args.check:
        verify(json.loads(args.output.read_text()))
        print("Verified", len(CASES) * len(LAYOUTS), "timing records")
    else:
        data = study(base=args.base, folder=args.folder)
        verify(data)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
