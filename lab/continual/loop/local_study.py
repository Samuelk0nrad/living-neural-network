"""Paired development experiments for shared local policies, separate from the locked evaluation.

The controller has its usual four tensors at inference. The leading group axis batches
independent optimizations with common initial weights, lives, and exogenous noise.
"""

import argparse
import hashlib
import json
import math
import time
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import pulse, train
from .config import Recipe
from .dense_lesson import apply_dense, validate_readings
from .pulse import LESSONS, Lesson, LessonBatch, Packed, Shape
from .screen_archive import course, replay_boundary

BASIC = Shape("base", 6, 2)
FLIGHT = Shape("flight", 8, 2)
LINKS = Shape("arm", 8, 4)
MECHANISM = Shape("mechanism", 8, 3)
HIDDEN = Shape("hidden", 6, 2)
ROTOR = Shape("thrust", 12, 4)
DEFAULT = (BASIC, FLIGHT, LINKS)
FAMILIES = {s.family: s for s in (*DEFAULT, MECHANISM, HIDDEN, ROTOR, Shape("rotor", 12, 4), Shape("ranges", 20, 4))}
# Extra CLI shapes retain their true family in every experiment manifest.
FAMILIES.update(
    room=Shape("ranges", 38, 4),
    poles=Shape("ranges", 14, 4),
    oscillators=Shape("rotor", 38, 4),
    station=Shape("station", 38, 4),
    cold=Shape("cold", 38, 4),
    cold_clutter=Shape("cold_clutter", 38, 4),
    cold12=Shape("cold", 12, 4),
    cold_clutter12=Shape("cold_clutter", 12, 4),
)
VALIDATION = (Shape("base", 7, 3), Shape("mechanism", 5, 2), Shape("arm", 9, 3), FLIGHT, Shape("thrust", 14, 4))

# A reference with no additional gradient, a single prediction, paired examples,
# signed differences, and the same targets assigned to a different life.
RETENTION = (
    LESSONS[1],
    LESSONS[4],
    replace(LESSONS[1], name="keep_single", refresh=0.1),
    replace(LESSONS[4], name="keep_weak", refresh=0.01),
    replace(LESSONS[4], name="keep", refresh=0.1),
    replace(LESSONS[4], name="keep_strong", refresh=1),
    replace(LESSONS[4], name="keep_motion", refresh=0.1, feedback=0),
    replace(LESSONS[5], name="keep_shuffled", refresh=0.1),
)
MAGNITUDE = (
    Lesson("matched", twin=0.5),
    Lesson("relative", twin=0.5, effect=1, relative=1),
    Lesson("motion", twin=0.5, feedback=0),
    Lesson("direct", twin=0.5, effect=1, feedback=0),
    Lesson("eight", twin=0.5, effect=8, feedback=0),
    Lesson("eight_shuffled", twin=0.5, effect=8, feedback=0, exchange=True),
    Lesson("strong", twin=0.5, effect=32, feedback=0),
    Lesson("strong_shuffled", twin=0.5, effect=32, feedback=0, exchange=True),
)
_MOTION = RETENTION[6]
# Matched comparisons use a common pretrained checkpoint and no additional
# physics-only steps. Forecast learning is disabled in the reference row.
# Only the read_only controls prevent it from modifying the recurrent state.
PRECISION = (
    RETENTION[1],
    _MOTION,
    replace(_MOTION, name="small", compress=8),
    replace(_MOTION, name="finer", compress=32),
    replace(_MOTION, name="finer_shuffled", compress=32, exchange=True),
    replace(_MOTION, name="read", read_only=True),
    replace(_MOTION, name="read_finer", read_only=True, compress=32),
    replace(_MOTION, name="weak_motion", refresh=0.01),
)
QUICK = (PRECISION[0], PRECISION[1], PRECISION[3], PRECISION[-1])
PANELS = {
    "effect": LESSONS,
    "retain": RETENTION,
    "magnitude": MAGNITUDE,
    "precision": PRECISION,
    "quick": QUICK,
}

EVENTS = (
    "none",
    "sensor-steady",
    "sensor-swap",
    "sensor-reverse",
    "sensor-gain",
    "motor-steady",
    "motor-swap",
    "motor-reverse",
    "motor-strength",
    "change-mixed",
    "change-gain",
    "change-reverse",
    "change-delay",
    "change-steady",
)


@dataclass(frozen=True)
class Study:
    seed: int
    lessons: tuple[Lesson, ...] = LESSONS
    shapes: tuple[Shape, ...] = DEFAULT
    width: int = 64
    batch: int = 16
    steps: int = 16
    pre: int = 512
    goals: int = 1024
    stride: int = 4
    horizon: int = 1
    tape_extra: int = 3
    # Zero preserves the original one-step goal training and original random stream.
    # A positive setting reserves the same extra draws for every comparison.
    refresh_horizon: int = 0
    # Durations share the same targets, forecast readout and all trainable weights.
    held_ticks: tuple[int, ...] = ()
    pattern: str = "white"
    pre_rate: float = 0.003
    goal_rate: float = 0.003
    clip: float = 0.5
    bound: float = 4
    goal_shapes: tuple[Shape, ...] = ()
    event: str = "none"
    ramp: int = 0
    schedule: int = 0
    factored: bool = False
    attention: int = 1
    extra_readings: tuple[int, ...] = (0, 0, 0)
    extra_period: int = 1
    teacher_horizon: int = 16
    teacher_stride: int = 8
    teacher_iterations: int = 1
    # Positive window counts extend a visit while keeping the gradient horizon fixed.
    windows: tuple[int, ...] = ()
    coached: tuple[bool, ...] = ()
    restart_windows: bool = False
    replay_count: int = 0

    def layout(self):
        shapes = self.goal_shapes or self.shapes
        order = course(
            [s.family for s in shapes],
            self.windows,
            self.coached,
            steps=self.steps,
            goals=self.goals,
            augmented=any(self.extra_readings),
            unrelated=any(lesson.wrong_history for lesson in self.lessons),
            restart=self.restart_windows,
            event=self.event,
        )
        return tuple((shapes[i], size, coach) for i, size, coach in order for _ in range(size))

    def __post_init__(self):
        if type(self.attention) is not int or self.attention not in (1, 2):
            raise ValueError("Choose shared or separate attention")
        validate_readings(self.extra_readings, self.batch, self.event != "none")
        if type(self.extra_period) is not int or self.extra_period < 1:
            raise ValueError("Choose a positive interval for visiting sensors with extra readings")
        if not isinstance(self.factored, bool):
            raise TypeError("Choose dense or factored training arithmetic")
        if not self.shapes or not self.lessons or len({v.name for v in self.lessons}) != len(self.lessons):
            raise ValueError("Provide physical training shapes and unique lesson names")
        if any(lesson.corners for lesson in self.lessons) and (
            not all(lesson.corners for lesson in self.lessons)
            or not self.pre
            or not self.held_ticks
            or any(shape.motors < 2 for shape in self.shapes)
        ):
            raise ValueError("Four-command pretraining requires timed questions about at least two motors in every fit")
        if (
            type(self.replay_count) is not int
            or self.replay_count < 0
            or bool(self.replay_count) != any(x.replay for x in self.lessons)
        ):
            raise ValueError("Provide both a replay count and a replay weight")
        if self.replay_count and (
            self.pre
            or not self.goals
            or self.replay_count % (math.lcm(2, self.batch) if self.batch > 0 else 1)
            or self.restart_windows
            or any(self.extra_readings)
        ):
            raise ValueError("Replay needs whole paired batches, a fixed sensor interface and continuous goal practice")
        if self.event not in EVENTS or (self.event != "none" and self.batch % 2):
            raise ValueError("Choose a known hidden change with an even number of lives for matched twins")
        if any(lesson.event_credit for lesson in self.lessons) and (not self.goals or self.event == "none"):
            raise ValueError("Event credit requires paired changes during goal practice")
        if any(lesson.imitate or lesson.recovery for lesson in self.lessons) and (
            self.event not in {"motor-reverse", "motor-swap", "motor-steady"}
            or not self.goals
            or any(self.extra_readings)
        ):
            raise ValueError("Command copying needs paired motor remapping and an unchanged sensor interface")
        if any(type(x) is not int or x < 0 for x in (self.ramp, self.schedule)):
            raise ValueError("Invalid goal learning schedule")
        if self.schedule and not 0 < self.goals <= self.schedule:
            raise ValueError("A goal prefix cannot run past the schedule")
        if self.ramp and not 2 <= self.ramp <= (self.schedule or self.goals):
            raise ValueError("Provide at least two warmup updates within the goal schedule")
        if min(self.goals, self.pre, self.seed) < 0 or self.goals + self.pre == 0:
            raise ValueError("Provide a seed and at least one update")
        if self.batch < 2 or self.width < 1 or self.steps < 4 or not 1 <= self.stride <= self.steps:
            raise ValueError("Invalid training shape or query interval")
        if self.batch % 4 and any(lesson.wrong_history for lesson in self.lessons):
            raise ValueError("Mixing histories requires complete groups of four lives")
        if any(
            type(x) is not int or x < 1 for x in (self.teacher_horizon, self.teacher_stride, self.teacher_iterations)
        ):
            raise ValueError("Invalid teaching horizon, stride or search count")
        if any(lesson.teacher for lesson in self.lessons) and (
            not self.goals or self.teacher_horizon + self.teacher_stride - 1 > self.steps
        ):
            raise ValueError("Local teachers need a complete held question in goal practice")
        self.layout()
        if self.replay_count and self.windows and not replay_boundary(self.goals, self.windows):
            raise ValueError("Replay requires complete visits")
        if self.held_ticks:
            if pulse._hold_limit(self.held_ticks, self.horizon) > self.tape_extra + 1 or self.refresh_horizon > 1:
                raise ValueError("Reserve the entire held interval for both stages and choose a single duration scheme")
        elif not isinstance(self.held_ticks, tuple):
            raise ValueError("Provide a tuple of held durations")
        if type(self.refresh_horizon) is not int or not 0 <= self.refresh_horizon <= self.tape_extra + 1:
            raise ValueError("Reserve enough steps for the refresh horizon")
        if not 1 <= self.horizon <= self.tape_extra + 1:
            raise ValueError("The fixed generation length must cover every measurement")
        if self.pattern not in {"white", "balanced", "mixed", "smooth", "hold", "renew"}:
            raise ValueError("Unknown exploration pattern")
        if not all(math.isfinite(x) and x > 0 for x in (self.pre_rate, self.goal_rate, self.clip, self.bound)):
            raise ValueError("Rates and gradient limits must be finite and positive")

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        if "extra_readings" in data:
            data["extra_readings"] = tuple(data["extra_readings"])
        if "held_ticks" in data:
            data["held_ticks"] = tuple(data["held_ticks"])
        for k in ("windows", "coached"):
            if k in data:
                data[k] = tuple(data[k])
        for k in ("shapes", "goal_shapes"):
            if k in data:
                data[k] = tuple(Shape(**s) for s in data[k])
        if "lessons" in data:
            data["lessons"] = tuple(Lesson(**s) for s in data["lessons"])
        return cls(**data)

    def recipe(self):
        shape = self.shapes[0]
        return Recipe(
            seed=self.seed,
            width=self.width,
            attention=self.attention,
            change=40,
            steps=self.steps,
            batch=self.batch,
            updates=self.goals,
            pretrain=self.pre,
            lr=self.goal_rate,
            sensors=shape.sensors,
            motors=shape.motors,
            fast=1,
            bound=self.bound,
        )


def training_world(study, shape, length, device, *, windows=1):
    """Draw a world shared across lessons, optionally pairing changed and unchanged lives.

    Compare motor events with motor-steady and sensor events with sensor-steady.
    All events within one class consume the same number of draws, including the control.
    """
    if study.event == "none":
        return pulse.generate(shape, study.batch, length, device)
    from .actuator_lesson import apply_strength
    from .sensor_lesson import apply_sensor

    category, kind = study.event.split("-")
    world = pulse.generate(shape, study.batch // 2, length, device)
    if category == "change":
        from .motor_changes import apply_changes

        return apply_changes(world, kind, steps=windows * study.steps)
    apply = apply_sensor if category == "sensor" else apply_strength
    return apply(world, kind, steps=windows * study.steps, paired=True)


class Update:
    """Capture only the world, recurrent history, learning objective, and backward pass."""

    def __init__(
        self,
        models,
        study,
        spec,
        shape,
        physics,
        graph,
        *,
        wiring=None,
        windows=1,
        coached=True,
        frozen=None,
        examples=None,
    ):
        device = models.mix_weight.device
        self.graph = None
        # Timed physics questions do not require a separate forecasting loss
        # on the goal rollouts. Preserve the ordinary goal tape in that case.
        holds = study.held_ticks if physics or spec.rehearse else ()
        length = windows * study.steps + (study.tape_extra if physics or study.refresh_horizon or holds else 0)
        if not coached:
            # This copy still shares the optimizer schedule and every other loss weight.
            spec = copy(spec)
            spec.teacher = None
        visit = None
        reference = None
        if frozen is not None:
            from .command_copy import Reference

            reference = Reference(frozen, study.batch, shape, windows)
        if windows > 1:
            from .practice_stream import Visit

            template = training_world(study, shape, length, device, windows=windows)
            visit = Visit(template, models, study.steps, windows, restart=study.restart_windows)

        replay = None
        if examples is not None:
            from .practice_replay import Replay

            replay = Replay(models, study, shape, windows, examples)

        def backward():
            models.zero_grad(set_to_none=False)
            source = training_world(study, shape, length, device, windows=windows)
            if visit is not None:
                source = visit.window(source)
            source = apply_dense(source, study.extra_readings, generator=wiring, paired=study.event != "none")
            if physics:
                loss, stats = pulse.pretrain(
                    models,
                    source,
                    spec,
                    steps=study.steps,
                    horizon=study.horizon,
                    stride=study.stride,
                    pattern=study.pattern,
                    twins=study.event != "none",
                    held_ticks=holds,
                )
            else:
                loss, stats = pulse.control(
                    models,
                    source,
                    spec,
                    steps=study.steps,
                    bound=study.bound,
                    refresh_horizon=study.refresh_horizon or 1,
                    held_ticks=holds,
                    teacher_horizon=study.teacher_horizon,
                    teacher_stride=study.teacher_stride,
                    teacher_iterations=study.teacher_iterations,
                    visit=visit,
                    reference=reference,
                )
            loss.backward()
            # Accumulate at the same parameters, then clip and take just one optimizer step.
            if replay is not None:
                replay.loss(models).backward()
            return stats

        self.run = backward
        if graph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    backward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            if wiring is not None:
                self.graph.register_generator_state(wiring)
            with torch.cuda.graph(self.graph, stream=stream):
                self.stats = backward()
            if visit is not None:
                visit.reset()
            if replay is not None:
                replay.reset()

    def __call__(self):
        if self.graph is None:
            return self.run()
        self.graph.replay()
        return self.stats


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n")
    tmp.replace(path)


def goal_rate(cfg, j):
    """Truncate the *run* for early measurements without shortening its cosine."""
    steps = cfg.schedule or cfg.goals
    fraction = 0.1 + 0.9 * j / (cfg.ramp - 1) if j < cfg.ramp else 1.0
    return fraction * train._rate(cfg.goal_rate, j, steps)


def coaching(cfg, j):
    """Update zero has full teaching weight, also in truncated budget comparisons."""
    fraction = j / (cfg.schedule or cfg.goals)
    return tuple(
        lesson.teacher * (max(0.0, 1 - fraction / lesson.fade_teacher) if lesson.fade_teacher else 1.0)
        for lesson in cfg.lessons
    )


def phase(net, cfg, physics, graph, report, *, histories=None):
    """Start a fresh adaptive optimizer and random stream for each training phase."""
    device = net.mix_weight.device
    if bool(cfg.replay_count) != (histories is not None) or (physics and histories is not None):
        raise ValueError("Missing or unexpected replay trajectories")
    spec = LessonBatch(cfg.lessons, cfg.batch, device)
    prefix = spec.prefix.clone() if not physics and spec.prefix is not None else None
    jitter = spec.jitter.clone() if not physics and spec.jitter is not None else None
    taper = None
    if not physics and any(s.fade_teacher for s in cfg.lessons):
        taper = spec.teacher.new_tensor([coaching(cfg, j) for j in range(cfg.goals)])
    order = tuple((s, 1, True) for s in cfg.shapes) if physics else cfg.layout()
    rate = cfg.pre_rate if physics else cfg.goal_rate
    frozen = None
    if not physics and spec.copy_commands:
        from copy import deepcopy

        # Snapshot only the incoming weights. The deployed student remains an ordinary Loop.
        frozen = deepcopy(net).eval().requires_grad_(False)
    count = cfg.pre if physics else cfg.goals
    stage = "physics" if physics else "control"
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.0, fused=device.type == "cuda")
    wiring_seed = cfg.seed + (30_000_000 if physics else 40_000_000)
    wiring = torch.Generator(device=device).manual_seed(wiring_seed) if any(cfg.extra_readings) else None

    # Keep whole cycles of the layout list intact. Alternating on the raw
    # step index can give all extra readings to just one kind of body.
    def capture(settings):
        return {
            (s, n, coach): Update(
                net,
                settings,
                spec,
                s,
                physics,
                graph,
                wiring=wiring,
                windows=n,
                coached=coach,
                frozen=frozen,
                examples=None if histories is None else histories[s, n],
            )
            for s, n, coach in dict.fromkeys(order)
        }

    work = capture(cfg)
    clean = work
    if wiring is not None and cfg.extra_period > 1:
        plain = replace(cfg, extra_readings=(0, 0, 0))
        clean = capture(plain)
    if wiring is not None:
        wiring.manual_seed(wiring_seed)
    torch.manual_seed(cfg.seed + (10_000_000 if physics else 20_000_000))
    records = []
    measurements = []
    started = time.monotonic()
    for j in range(count):
        if prefix is not None:
            # Keep the captured address stable and leave the latter half fully on policy.
            torch.mul(prefix, max(0.0, 1 - 2 * j / (cfg.schedule or cfg.goals)), out=spec.prefix)
        if jitter is not None:
            torch.mul(jitter, max(0.0, 1 - 2 * j / (cfg.schedule or cfg.goals)), out=spec.jitter)
        if taper is not None:
            spec.teacher.copy_(taper[j])
        programs = work if (j // len(order)) % cfg.extra_period == 0 else clean
        result = programs[order[j % len(order)]]()
        norm = net.limit(cfg.clip)
        opt.param_groups[0]["lr"] = train._rate(rate, j, count) if physics else goal_rate(cfg, j)
        opt.step()
        # Copy from static CUDA outputs before replaying the graph.
        measurements.append(torch.cat((result, norm[:, None]), 1))
        if (j + 1) % report == 0 or j + 1 == count:
            mean = torch.stack(measurements).mean(0)
            if not torch.isfinite(mean).all() or not all(torch.isfinite(p).all() for p in net.parameters()):
                raise FloatingPointError(f"Nonfinite loss, gradient or parameters in {stage} at {j + 1}")
            records.append((j + 1, mean.tolist()))
            print(
                stage, j + 1, [round(x[0], 5) for x in records[-1][1]], round(time.monotonic() - started, 2), flush=True
            )
            measurements.clear()
    return records


def run(cfg, folder, *, device="cpu", graph=False, report=128, initial=None, previous=None):
    """Save both phase endpoints and enough information to replay the paired experiment."""
    if graph and device != "cuda" or report < 1:
        raise ValueError("CUDA is required for graphs, and reporting intervals must be positive")
    folder = Path(folder)
    recipe = cfg.recipe()
    first, source = train._initialize(recipe, initial, device)
    manifest = {
        "study": asdict(cfg),
        "parent": source,
        "device": device,
        "graph": graph,
        "report": report,
        "torch": str(torch.__version__),
        "files": {},
        "optimizer": "AdamW, zero weight decay, fresh per phase",
        "metrics": {
            "physics": ["loss", "mean_error", "main_error", "mixed_objective", "gradient_norm"]
            if cfg.lessons[0].corners
            else ["loss", "forecast", "sensor_effect", "reward_effect", "gradient_norm"],
            "control": ["reward", "late_reward", "power", "variation", "gradient_norm"],
        },
    }
    histories = None
    if bool(cfg.replay_count) != (previous is not None):
        raise ValueError("Provide the earlier snapshot exactly when replaying")
    if previous is not None:
        if initial is None or digest(previous) == source["sha256"]:
            raise ValueError("Replay needs distinct earlier and recent checkpoints")
        from .practice_replay import examples

        older, origin = train._initialize(recipe, previous, device)
        snapshots = Packed([older, first]).eval().requires_grad_(False)
        histories = {}
        receipts = []
        for i, (shape, windows) in enumerate(dict.fromkeys((s, n) for s, n, _ in cfg.layout())):
            data, receipt = examples(snapshots, shape, cfg.replay_count, cfg.steps * windows, cfg.seed + 50_000_000 + i)
            histories[shape, windows] = data
            receipts.append(receipt)
        manifest["replay"] = {"previous": origin, "records": receipts}
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", manifest)
    if cfg.factored:
        from .factor_training import Factored

        net = Factored([first] * len(cfg.lessons))
    else:
        net = Packed([first] * len(cfg.lessons))
    history = [[] for _ in cfg.lessons]
    for name, count, offset in (("physics", cfg.pre, 0), ("control", cfg.goals, cfg.pre)):
        if not count:
            continue
        records = phase(net, cfg, name == "physics", graph, report, histories=histories)
        if device == "cuda":
            train.release_graphs()
            print("peak MiB reserved", torch.cuda.max_memory_reserved() // 2**20, flush=True)
        for i, lesson in enumerate(cfg.lessons):
            path = folder / f"{name}-{lesson.name}.npz"
            history[i].extend([[step + offset, *row[i]] for step, row in records])
            train.save(path, net.unpack(i), recipe, offset + count, history[i], source)
            manifest["files"][path.name] = digest(path)
        write(folder / f"{name}.json", manifest)
    write(folder / "manifest.json", manifest)
    return net


def load(folder, endpoint, device="cpu"):
    folder = Path(folder)
    if endpoint not in {"physics", "control"}:
        raise ValueError("Unknown training stage")
    plan = json.loads((folder / "plan.json").read_text())
    manifest = json.loads((folder / f"{endpoint}.json").read_text())
    if {**manifest, "files": {}} != plan:
        raise ValueError("Experiment plan does not match endpoint metadata")
    cfg = Study.from_dict(manifest["study"])
    stages = [name for name, count in (("physics", cfg.pre), ("control", cfg.goals)) if count]
    if endpoint not in stages:
        raise ValueError("Unscheduled endpoint")
    inventory = {f"{s}-{lesson.name}.npz" for s in stages for lesson in cfg.lessons}
    required = {k for k in inventory if k.startswith((endpoint + "-", "physics-"))}
    if set(manifest.get("files", {})) != required:
        raise ValueError("Unexpected endpoint inventory")
    final = folder / "manifest.json"
    if final.exists() or endpoint == stages[-1]:
        if not final.exists():
            raise ValueError("Incomplete final endpoint")
        complete = json.loads(final.read_text())
        if {**complete, "files": {}} != plan or set(complete.get("files", {})) != inventory:
            raise ValueError("Final manifest does not match plan")
        if any(complete["files"][k] != v for k, v in manifest["files"].items()):
            raise ValueError("Final manifest does not match endpoint digests")
    expected = cfg.pre + (cfg.goals if endpoint == "control" else 0)
    report = plan["report"]
    boundaries = list(range(report, cfg.pre, report)) + ([cfg.pre] if cfg.pre else [])
    if endpoint == "control":
        boundaries.extend(range(cfg.pre + report, expected, report))
        boundaries.append(expected)
    nets = []
    for lesson in cfg.lessons:
        path = folder / f"{endpoint}-{lesson.name}.npz"
        if digest(path) != manifest["files"].get(path.name):
            raise ValueError(f"Unrecognized model {path}")
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["recipe"] != asdict(cfg.recipe()) or meta.get("source") != plan["parent"]:
                raise ValueError(f"Unexpected recipe or parent for {path}")
            history = np.asarray(meta["history"])
            if (
                history.shape != (len(boundaries), 6)
                or not np.isfinite(history).all()
                or not np.array_equal(history[:, 0], boundaries)
            ):
                raise ValueError(f"Missing training records for {path}")
            names = {"mix.weight", "mix.bias", "read.weight", "read.bias"}
            if set(data.files) != names | {"meta"} or any(
                data[k].dtype != np.float32 or not np.isfinite(data[k]).all() for k in names
            ):
                raise ValueError(f"Expected four finite float32 weight arrays in {path}")
        net, source = train._initialize(cfg.recipe(), path, device)
        if source["step"] != expected or source["seed"] != cfg.seed:
            raise ValueError(f"Different training budget or seed for {path}")
        nets.append(net)
    return Packed(nets), cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", type=Path, help="A Study dictionary, or one of the emitted plan files")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--event", choices=EVENTS)
    parser.add_argument("--attention", type=int, choices=(1, 2))
    parser.add_argument("--held-ticks", type=int, nargs="+")
    parser.add_argument("--factored", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--shapes", choices=FAMILIES, nargs="+")
    parser.add_argument("--goal-shapes", choices=FAMILIES, nargs="+")
    parser.add_argument("--report", type=int, default=128)
    for name in (
        "seed",
        "width",
        "batch",
        "steps",
        "pre",
        "goals",
        "stride",
        "horizon",
        "refresh_horizon",
        "tape_extra",
        "ramp",
        "schedule",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("pre_rate", "goal_rate", "bound", "clip"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    parser.add_argument("--pattern")
    args = parser.parse_args()
    defaults = {"seed": 2260000}
    if args.config:
        data = json.loads(args.config.read_text())
        defaults = data.get("study", data)
    cfg = Study.from_dict(defaults)
    overrides = {k: v for k, v in vars(args).items() if v is not None and k in vars(cfg)}
    if args.held_ticks:
        overrides["held_ticks"] = tuple(args.held_ticks)
    if args.panel:
        overrides["lessons"] = PANELS[args.panel]
    for key in ("shapes", "goal_shapes"):
        if key in overrides:
            overrides[key] = tuple(FAMILIES[k] for k in overrides[key])
    cfg = replace(cfg, **overrides)
    if args.panel == "precision" and (cfg.pre != 0 or args.initial is None or not cfg.goals):
        parser.error("Use --panel precision with --pre 0, --initial and positive goal updates")
    if args.fraction is not None:
        if args.device != "cuda" or not 0 < args.fraction <= 1:
            parser.error("Use a positive CUDA allocation fraction up to one")
        torch.cuda.set_per_process_memory_fraction(args.fraction)
    torch.set_num_threads(1)
    run(
        cfg,
        args.folder,
        device=args.device,
        graph=args.device == "cuda" and not args.eager,
        report=args.report,
        initial=args.initial,
        previous=args.previous,
    )


if __name__ == "__main__":
    main()
