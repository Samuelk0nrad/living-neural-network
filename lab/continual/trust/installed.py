"""Measure the three installed frozen controllers on fresh matched starts."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product

import numpy as np

from ...watch.experiment import MODELS, Experiment
from .. import (
    command_interval,
    file_results,
    file_trials,
    motion_check,
    ring,
    screen,
    transfer_check,
    transfer_results,
)
from . import archive, scoring, spec

SEEDS = tuple(range(190000, 190096))
CASES = {"candidate": "Default", "r10-original": "Original", "r10-relative-regret": "Ranking"}
DEFAULT, ORIGINAL, RANKING = CASES
HASHES = {
    DEFAULT: "2c4b62f070dc060c314459e4bfc5ac32ed30722b48f8fb8faf0abded390048fa",
    ORIGINAL: "2d6e84781d8261c109e778efa22c6ed8721c376ac46ce20eba5e3640e814f8b0",
    RANKING: "2dc51aafdfd7195d0daf3b6c8ee8d4796650e31e0b6867c766b97a32b02211f9",
}
DIGESTS = {**HASHES, RANKING: scoring.key(HASHES[ORIGINAL], "relative-regret", HASHES[RANKING])}
BODIES = motion_check.BODIES
TIMINGS = file_trials.TIMINGS
GOAL_VISITS = 3 * len(ring.FAMILIES) + 2
TICKS, SAMPLING = 4, "radius-square"
RUNS = tuple(product(SEEDS, CASES))
CACHE = spec.CACHE / "installed"
ARCHIVE = spec.FOLDER / "data/installed.json.gz"
NOTE = spec.FOLDER / "installed.md"
PROTOCOL = "f9c5b9892ec54fbff842129e2e358259d8925c59a78b7d302466ec2ba85d5444"
SPLIT = "## Measurements on the reserved starts"
BOOTSTRAP = 190101
DRAWS = 20000
PAIRS = ((RANKING, DEFAULT), (ORIGINAL, DEFAULT), (RANKING, ORIGINAL))
# One example of each contrast at each timing, including the first and last reserved starts.
REPLAYS = (
    (SEEDS[0], "rover", 0, RANKING, DEFAULT),
    (SEEDS[0], "arm", 40, ORIGINAL, DEFAULT),
    (SEEDS[0], "raw_drone", 0, RANKING, ORIGINAL),
    (SEEDS[-1], "quad", 40, RANKING, DEFAULT),
    (SEEDS[-1], "cartpole", 0, ORIGINAL, DEFAULT),
    (SEEDS[-1], "tanks", 40, RANKING, ORIGINAL),
)


def protocol():
    source = NOTE.read_text().split(SPLIT, 1)[0].rstrip() + "\n"
    if hashlib.sha256(source.encode()).hexdigest() != PROTOCOL:
        raise ValueError("The fixed-file protocol changed after registration")
    return source


def check_files():
    protocol()
    for key, digest in HASHES.items():
        preset = MODELS[key]
        # Prior and Original share a file. A digest alone cannot tell which scoring rule is active.
        rule = None if key == DEFAULT else key
        if (
            not preset.installed()
            or file_trials.fingerprint(preset.path) != digest
            or preset.research_id != rule
            or preset.gpu_spec is not None
            or preset.kind != "centered"
            or preset.cautious
            or (key == DEFAULT and preset.reward_history is not None)
            or (preset.ticks, preset.menu_type, preset.sampling, preset.immediate) != (TICKS, "budget", SAMPLING, True)
            or preset.calibration != "p0.001"
        ):
            raise ValueError(f"Different installed file or planner for {key}")
        if rule is not None and preset.load("frozen", SEEDS[0]).rule.case != rule.removeprefix("r10-"):
            raise ValueError(f"Different live scoring rule for {key}")


class Driver:
    """Observe the menu before ranking and the actual issued command, leaving feedback untouched."""

    def __init__(self, agent, menus, actions):
        self.connect = agent.connect
        self.observe = agent.observe
        self.issue = agent.choose
        self.menus = menus
        self.actions = actions

    def choose(self, observation, candidates, **kwargs):
        self.menus.update(np.asarray(candidates, dtype="<f8").tobytes())
        action = self.issue(observation, candidates, **kwargs)
        self.actions.update(np.asarray(action, dtype="<f8").tobytes())
        return action


class Preset:
    def __init__(self, key):
        self.key = key
        self.menus = []
        self.actions = []

    def make_agent(self, seed):
        self.menus.append(hashlib.sha256())
        self.actions.append(hashlib.sha256())
        return Driver(MODELS[self.key].load("frozen", seed), self.menus[-1], self.actions[-1])


def validate_row(row, seed, key):
    if (row["seed"], row["case"], row["sha256"], row["protocol"]) != (seed, key, DIGESTS[key], PROTOCOL):
        raise ValueError("Wrong start, controller or protocol")
    count = len(TIMINGS) * len(BODIES) + GOAL_VISITS
    for field in ("menus", "actions"):
        if len(row[field]) != count or any(len(d) != 64 or len(bytes.fromhex(d)) != 32 for d in row[field]):
            raise ValueError("Incomplete visit traces")
    if row["menus"][: len(BODIES)] != row["menus"][len(BODIES) : 2 * len(BODIES)]:
        raise ValueError("Different proposals across delays")
    file_results.samples([row], BODIES, TICKS, DIGESTS[key])


def run_path(seed, key):
    return CACHE / f"{seed}-{key}.json"


def measure(seed, key, resume):
    if seed not in SEEDS or key not in CASES:
        raise ValueError("Use the registered starts and installed controllers")
    path = run_path(seed, key)
    if resume and path.exists():
        validate_row(json.loads(path.read_text()), seed, key)
        return
    check_files()
    preset = Preset(key)
    outcomes = file_trials.measurements(seed, preset, TICKS, SAMPLING, BODIES)
    row = {
        "seed": seed,
        "case": key,
        "sha256": DIGESTS[key],
        "protocol": PROTOCOL,
        "menus": [d.hexdigest() for d in preset.menus],
        "actions": [d.hexdigest() for d in preset.actions],
        **outcomes,
    }
    validate_row(row, seed, key)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def run(jobs, resume):
    if not 1 <= jobs <= 5:
        raise ValueError("Use one through five worker processes")
    check_files()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = {pool.submit(measure, seed, key, resume): (seed, key) for seed, key in RUNS}
        for n, task in enumerate(as_completed(tasks), 1):
            task.result()
            print(f"{n}/{len(tasks)}", *tasks[task], flush=True)


def manifest(rows):
    return {
        "protocol": PROTOCOL,
        "files": HASHES.copy(),
        "seeds": list(SEEDS),
        "bodies": list(BODIES),
        "families": list(ring.FAMILIES),
        "timings_ms": {"trials": 0, "delayed": 40},
        "ticks": TICKS,
        "sampling": SAMPLING,
        "bootstrap": {"seed": BOOTSTRAP, "draws": DRAWS},
        "runs": rows,
    }


def validate(data):
    check_files()
    rows = data["runs"]
    if data != manifest(rows) or len(rows) != len(RUNS):
        raise ValueError("Unexpected installed controller study design")
    menus = {}
    for row, (seed, key) in zip(rows, RUNS, strict=True):
        validate_row(row, seed, key)
        if row["menus"] != menus.setdefault(seed, row["menus"]):
            raise ValueError("Different proposals across controllers")


def replay(rows, seed, body, delay, model, reference):
    """Run both sides of Live 3D from scratch, comparing the recorded choices and summaries."""
    experiment = Experiment(model=model, reference=reference, body=body, seed=seed, delay=delay)
    frames = [experiment.step() for _ in range(experiment.steps)]
    timing = "delayed" if delay else "trials"
    index = TIMINGS.index(timing) * len(BODIES) + BODIES.index(body)
    for name, key, draws in (("model", model, experiment.draws), ("reference", reference, experiment.ref_draws)):
        saved = rows[(seed, key)]
        expected = saved[timing][BODIES.index(body)]
        menus, actions = hashlib.sha256(), hashlib.sha256()
        proposals = 0
        for frame, (_, _, menu) in zip(frames, draws, strict=True):
            step = frame[name]
            chosen = step["chosen"]
            if (
                step["count"] != len(menu)
                or len(step["scores"]) != len(menu)
                or int(np.argmax(step["scores"])) != chosen
                or menu[chosen].tolist() != step["action"]
                or len(step["poses"]) != TICKS
            ):
                raise ValueError("Live choice disagrees with the inspector")
            menus.update(np.asarray(menu, dtype="<f8").tobytes())
            actions.update(np.asarray(step["action"], dtype="<f8").tobytes())
            proposals += len(menu)
        if (
            menus.hexdigest() != saved["menus"][index]
            or actions.hexdigest() != saved["actions"][index]
            or len(frames) != expected["decisions"]
            or proposals != expected["proposals"]
            or any(frames[-1][name][metric] != expected[metric] for metric in ("early", "mean", "late", "crashes"))
        ):
            raise ValueError(f"Live mismatch for {key}, {body}, start {seed}, delay {delay} ms")


def expected_menus(seed):
    """Rebuild the registered draws independently of both drivers' proposal transforms."""
    native = [motion_check.body(name, seed).motors for name in BODIES]
    # All generated goals expose three motors. One seed and width determine the raw options.
    widths = native * len(TIMINGS) + [3] * GOAL_VISITS
    hashes = {}
    for width in set(widths):
        digest = hashlib.sha256()
        menus = command_interval.proposals(seed, width, TICKS, "budget")
        for i, menu in zip(range(250), menus, strict=True):
            if len(menu) != (19 if i % 2 == 0 else 21):
                raise ValueError("Unexpected menu width")
            transformed = menu * np.max(np.abs(menu), axis=1, keepdims=True)
            digest.update(transformed.astype("<f8", copy=False).tobytes())
        hashes[width] = digest.hexdigest()
    return [hashes[width] for width in widths]


def verify_live(data):
    rows = {(row["seed"], row["case"]): row for row in data["runs"]}
    for seed in SEEDS:
        expected = expected_menus(seed)
        if any(rows[seed, key]["menus"] != expected for key in CASES):
            raise ValueError(f"Different command menus at start {seed}")
    for test in REPLAYS:
        replay(rows, *test)


def samples(rows, key):
    """Reduce bodies or goal families within one start before any pairing or resampling."""
    values, _ = file_results.samples(rows, BODIES, TICKS, DIGESTS[key])
    for timing, prefix in zip(TIMINGS, ("", "delayed_"), strict=True):
        for group, bodies in (("transfer", [b for b in BODIES if b not in screen.BODIES]), ("all", BODIES)):
            values[prefix + group] = np.column_stack([values[prefix + b] for b in bodies])
        for body in transfer_check.FAILURES:
            values[prefix + body + "_failures"] = np.array([[r[timing][BODIES.index(body)]["crashes"]] for r in rows])
    return {name: scores.mean(axis=1, keepdims=True) for name, scores in values.items()}


def compare(data):
    """Keep each start intact and use the same bootstrap draws for every measured outcome."""
    validate(data)
    groups = {k: samples([r for r in data["runs"] if r["case"] == k], k) for k in CASES}
    draws = np.random.default_rng(BOOTSTRAP).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    changes = {
        (a, b): {
            metric: transfer_results.paired(value, groups[b][metric], draws, inits=SEEDS)
            for metric, value in groups[a].items()
        }
        for a, b in PAIRS
    }
    return groups, changes


def effect(change, *, failures=False):
    """Report differences in rewards or total event counts, with paired wins and ties."""

    def number(x):
        if failures:
            return f"{x * len(SEEDS):+.3f}".rstrip("0").rstrip(".")
        return f"{x:+.5f}"

    gain, low, high = [number(change[k]) for k in ("gain", "low", "high")]
    wins = change["negative" if failures else "positive"]
    return f"{gain} [{low}, {high}] · {wins}/{change['ties']}"


def tables(groups, changes):
    labels = {
        **file_results.NAMES,
        "transfer": "Four transfer bodies",
        "delayed_transfer": "Four transfer bodies, 40 ms delay",
        "all": "All eleven bodies",
        "delayed_all": "All eleven bodies, 40 ms delay",
    }
    for prefix in ("", "delayed_"):
        for body in transfer_check.FAILURES:
            labels[prefix + body + "_failures"] = labels[prefix + body]
    for body in (*BODIES, "tanks_after"):
        labels["delayed_" + body] = labels[body]
    sections = {
        "Whole visits": ("main", "delayed", "transfer", "delayed_transfer", "all", "delayed_all"),
        "By body, ordinary timing": (*BODIES, "tanks_after"),
        "By body, 40 ms delay": tuple("delayed_" + name for name in (*BODIES, "tanks_after")),
        "Crashes and falls": tuple(
            prefix + name + "_failures" for prefix in ("", "delayed_") for name in transfer_check.FAILURES
        ),
        "Goals in the final ten seconds": ("center", *file_results.GOALS),
    }
    for title, metrics in sections.items():
        yield f"### {title}"
        yield ""
        yield "| Measure | Default | Original | Ranking |"
        yield "| --- | ---: | ---: | ---: |"
        for name in metrics:
            x = [groups[k][name] for k in CASES]
            scores = [f"{v.sum():.0f}" if name.endswith("_failures") else f"{v.mean():.5f}" for v in x]
            yield f"| {labels[name]} | " + " | ".join(scores) + " |"
        yield ""
        yield "| Paired change | Ranking − Default | Original − Default | Ranking − Original |"
        yield "| --- | ---: | ---: | ---: |"
        for name in metrics:
            effects = [effect(changes[p][name], failures=name.endswith("_failures")) for p in PAIRS]
            yield f"| {labels[name]} | " + " | ".join(effects) + " |"
        yield ""


def links():
    for seed, body, delay, model, reference in REPLAYS:
        title = file_results.NAMES[body] + (", 40 ms delay" if delay else "")
        query = f"body={body}&model={model}&reference={reference}&seed={seed}&delay={delay}&stop=1"
        yield f"- [{title} · {CASES[model]} vs {CASES[reference]} · {seed}](http://127.0.0.1:8770/live.html?{query})"


def report(data):
    groups, changes = compare(data)
    direct, base, extra = (changes[pair] for pair in PAIRS)
    scores = "\n".join(tables(groups, changes))
    trace_links = "\n".join(links())
    digests = "\n".join(f"- `{MODELS[k].path.name}` · `{v}`" for k, v in HASHES.items())
    digest = hashlib.sha256(archive.encode(data)).hexdigest()
    return f"""{protocol()}
{SPLIT}

**Ranking scored higher than Default on the seven main bodies.** It won {direct["main"]["positive"]} of 96 paired starts at ordinary timing ({direct["main"]["gain"]:+.5f} mean reward) and {direct["delayed"]["positive"]} of 96 with 40 ms delay ({direct["delayed"]["gain"]:+.5f}). The telescoping arm accounts for over half of each average gain.

**How much did the learned rule contribute?** Original already gained {base["main"]["gain"]:+.5f} and {base["delayed"]["gain"]:+.5f} over Default. On that same predictor, adding Ranking changed ordinary reward by {extra["main"]["gain"]:+.5f}, with an interval spanning zero. The change was clearer with motor delay ({extra["delayed"]["gain"]:+.5f}) and after a goal reversal ({extra["reversal"]["gain"]:+.5f}). Those two intervals stayed above zero.

**Transfer still depends on timing.** Compared with Default, Ranking gained {direct["transfer"]["gain"]:+.5f} on the four transfer bodies at ordinary timing but lost ground with delay ({direct["delayed_transfer"]["gain"]:+.5f}), particularly on the crane and reaction wheel. The delayed cart and pole recorded {abs(direct["delayed_cartpole_failures"]["gain"]) * len(SEEDS):.0f} fewer falls. All three models still crashed or fell repeatedly on the planar drone, cart and pole, and quadcopter.

The three fixed presets completed all **10,368 visits**. These include 6,336 ordinary and delayed body visits and 4,032 generated goal visits. The controllers made 2,592,000 decisions in total. The default stays on fit 460.

**Reading the tables.** The first table in each section shows raw scores. Each change gives the difference in mean reward, its paired 95% interval and **wins / ties** out of 96 starts for the first file. A win means higher reward on that start. The failure tables use total events across 96 visits per body instead. There, a win means fewer events and a negative change is better. Interval endpoints can be fractional after interpolation. A feedback benefit measures how much the appropriate feedback improved that goal's score over center feedback.

{scores}
## Replay and verify

The [runner](../../lab/continual/trust/installed.py) loads frozen presets directly through the viewer registry. It records SHA-256 digests of the exact proposal menus and issued commands, in visit order as little-endian 64-bit floats. A separate check rebuilt the 19- and 21-option menus from the random draws by multiplying each command by its largest absolute motor value. All 10,368 menu streams matched, including both timings on the eleven bodies.

Six in-memory Live 3D comparisons cover every contrast at both timings. Across 3,000 controller decisions the inspector's highest score selected the issued command. The proposal and command digests, early, full and late rewards, and failure counts matched the independent rollouts exactly. To replay those comparisons with a local viewer, open any link below.

{trace_links}

The [compressed records](data/installed.json.gz) hold one entry for each of the 288 start and preset combinations. In each entry the traces follow the body order first at ordinary timing and then at 40 ms delay, then center, ring and reversal in each family, then moving and center feedback on the moving target. The Ranking records use a [combined identifier](../../lab/continual/trust/scoring.py) for the shared predictor, rule name and learned weights. The individual file hashes follow.

{digests}
- Protocol through the paragraph above the measurement heading · `{PROTOCOL}`
- Compact JSON before compression · `{digest}`

From the repository root, verify the checked-in records, recompute every table and replay the viewer pairs using NumPy and the installed weights. This works offline without training data or a running server.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -m lab.continual.trust.installed --check --live
.venv/bin/python -m unittest lab.tests.test_trust_installed
```

To simulate every visit again and rebuild this report, run the following two commands with the same environment. Add `--resume` to the first command to reuse completed start and preset pairs after an interruption.

```sh
nice -n 10 .venv/bin/python -m lab.continual.trust.installed --run --jobs 4
.venv/bin/python -m lab.continual.trust.installed --publish
```
"""


def check(*, live=False):
    data = archive.read_json(ARCHIVE)
    if report(data) != NOTE.read_text():
        raise ValueError("The fixed-file report does not match the archived records")
    if live:
        verify_live(data)


def publish():
    data = manifest([json.loads(run_path(*job).read_text()) for job in RUNS])
    text = report(data)
    verify_live(data)
    archive.save_json(ARCHIVE, data)
    tmp = NOTE.with_suffix(".part")
    tmp.write_text(text)
    tmp.replace(NOTE)
    check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="Simulate all 288 file and start combinations")
    mode.add_argument("--publish", action="store_true", help="Verify and export the complete cache")
    mode.add_argument("--check", action="store_true", help="Check the published records and report offline")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Reuse complete pairs in --run")
    parser.add_argument("--live", action="store_true", help="Replay six Live 3D pairs in --check")
    args = parser.parse_args()
    if (args.live and not args.check) or (args.resume and not args.run):
        parser.error("--live needs --check and --resume needs --run")
    if args.run:
        run(args.jobs, args.resume)
    elif args.publish:
        publish()
    else:
        check(live=args.live)
    print(f"Verified {len(RUNS)} preset and start combinations")
