"""Measure CPU work for two fixed controllers or check the published observations offline."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import weakref
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[3] / "research" / "round-12"
FILE = ROOT / "channel-scale.json"
PUBLISHED = "e7f2e3f4bb22d626604881b2766b1dcd71b91d6aa9ecef981c727772044ea231"
MODELS = {
    128: ("models/post-physics-1240.npz", "35ccc6213ba3a3320cdbd1372d4a1f7721a419ef4652c95484ebcec8ec2342c8"),
    256: ("capacity/models/wider-1240-online.npz", "9fa309b697386c68f8e833e9455803330658ac4527b6a3bad52d9e2151e3954d"),
}
SHAPES = ((4, 2), (8, 2), (38, 4), (38, 8), (76, 16), (128, 24))
BATCH, STEPS, REPEATS, SEED = 2, 2, 7, 5011900
PROTOCOL = {
    "batch": BATCH,
    "steps": STEPS,
    "repeats": REPEATS,
    "clock": "thread_time_ns",
    "threads": 1,
    "checkpoints": {str(d): list(model) for d, model in MODELS.items()},
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_models():
    for path, digest in MODELS.values():
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, f"Changed checkpoint {path}")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def check_row(row, d, i, lower):
    s, m = SHAPES[i]
    label = f"width {d}, {s} × {m}"
    require(isinstance(row, dict), f"Invalid row for {label}")
    # Four factored mix products, attention logits and the eight-output readout.
    mix = 2 * d * (s * m * d + m * d + s * (d + 2) + 6 * m)
    expected = {
        "width": d,
        "sensors": s,
        "motors": m,
        "seed": SEED + i,
        "parameters": 2 * d * (3 * d + 9) + 8 * (d + 1),
        "state_bytes": 4 * BATCH * s * m * d,
        "projections": 6 * STEPS,
        "projection_macs": BATCH * STEPS * (mix + 9 * s * m * d),
    }
    for key, value in expected.items():
        require(type(row.get(key)) is int and row[key] == value, f"Wrong {key} for {label}")
    # At least the two full-size nonlinear outputs per step must survive to backward.
    saved, logical = row.get("saved_bytes"), row.get("logical_bytes")
    require(
        type(saved) is int
        and type(logical) is int
        and saved > lower
        and logical > saved >= 2 * STEPS * row["state_bytes"],
        f"Invalid retained storage for {label}",
    )
    delta = row.get("max_command_delta")
    require(finite(delta) and 0 <= delta <= 2e-5, f"Bad command agreement for {label}")
    require(finite(row.get("loss")), f"Bad loss for {label}")
    for key in ("policy_cpu_ms", "train_cpu_ms"):
        samples = row.get(key)
        require(
            isinstance(samples, list) and len(samples) == REPEATS and all(finite(v) and v > 0 for v in samples),
            f"Invalid {key} for {label}",
        )
    return saved


def check(report):
    """Check the workload independently of the measured times and the autograd implementation."""
    require(isinstance(report, dict), "Expected a measurement object")
    for key, value in PROTOCOL.items():
        require(type(report.get(key)) is type(value) and report[key] == value, f"Wrong {key}")
    require(finite(report.get("cpu_seconds")) and report["cpu_seconds"] > 0, "Invalid process CPU time")
    peak = report.get("peak_rss_bytes")
    require(peak is None or type(peak) is int and peak > 0, "Invalid peak RSS")
    rows = report.get("rows")
    require(isinstance(rows, list) and len(rows) == len(MODELS) * len(SHAPES), "Incomplete channel grid")
    # Each layout retains more than the preceding layout and than the same layout at lower width.
    narrower = [0] * len(SHAPES)
    for group, d in enumerate(MODELS):
        previous = 0
        for i in range(len(SHAPES)):
            row = rows[group * len(SHAPES) + i]
            previous = narrower[i] = check_row(row, d, i, max(previous, narrower[i]))


def validate(path=FILE, *, published=True):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    report = json.loads(raw)
    check(report)
    if published:
        require(hashlib.sha256(raw).hexdigest() == PUBLISHED, "Changed published observations")
    verify_models()
    return report


def packets(agent, source):
    """Replay the same initial conditions, observations and noise as the control lesson."""
    import torch

    world, reward = source.start(), torch.zeros_like(source.elapsed)
    tape, commands = [], []
    for t in range(STEPS):
        packet = {
            "observation": source.observe(world, t).numpy(),
            "reward": reward[:, 0].numpy(),
            "noise": source.noise[t - t % 2].numpy(),
            "price": 0.25,
            "elapsed": 0.5 if t else 1.0,
        }
        agent.receive(**packet)
        command = agent.issue()
        tape.append(packet)
        commands.append(command)
        world, result = source.step(world, torch.from_numpy(command), t)
        reward = source.feedback(result, t + 1)
    return tape, commands, agent.h.nbytes


def audit(net, control, commands, state_bytes):
    """Count live saves immediately before backward without extending tensor lifetimes."""
    import numpy as np
    import torch

    params = {p.untyped_storage().data_ptr() for p in net.parameters()}
    refs, actions, products = [], [], []

    def pack(tensor):
        value = tensor.detach()
        refs.append(weakref.ref(value))
        return value

    @torch.no_grad()
    def observe(module, args, outputs):
        require(outputs[0].nbytes == state_bytes, "Training and policy states differ in size")
        actions.append(module.motor(outputs[1]).numpy())

    project = net._project

    def trace(x, weight, bias=None):
        products.append(x.numel() * weight.shape[1])
        return project(x, weight, bias)

    net._project = trace
    hook = net.register_forward_hook(observe)
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
            loss = control()
        storage, logical = {}, 0
        for ref in refs:
            value = ref()
            if value is not None:
                block = value.untyped_storage()
                logical += value.nbytes
                if block.data_ptr() not in params:
                    storage[block.data_ptr()] = block.nbytes()
        loss.backward()
    finally:
        del net._project
        hook.remove()
    require(len(actions) == STEPS, "Unexpected number of recurrent calls")
    require(
        all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        and net.mix_weight.grad.norm() > 0
        and net.read_weight.grad.norm() > 0,
        "Invalid gradients",
    )
    return {
        "saved_bytes": sum(storage.values()),
        "logical_bytes": logical,
        "projections": len(products),
        "projection_macs": sum(products),
        "max_command_delta": float(np.max(np.abs(np.subtract(actions, commands)))),
        "loss": float(loss.detach()),
    }


def measure(d, index):
    import numpy as np
    import torch

    from . import policy, pulse
    from .cell import Loop
    from .factor_training import Factored

    s, m = SHAPES[index]
    seed = SEED + index
    w, meta = policy.load(ROOT / MODELS[d][0])
    require((w.width, w.attention, w.time_feature, meta["step"]) == (d, 1, False, 3072), "Wrong controller")
    cell = Loop(d, attention=w.attention, change=w.change)
    keys = ("mix.weight", "mix.bias", "read.weight", "read.bias")
    cell.load_state_dict({k: torch.from_numpy(a.copy()) for k, a in zip(keys, w.arrays, strict=True)})
    net = Factored([cell]).train()
    require(sum(p.numel() for p in net.parameters()) == w.count, "Parameter count changed")
    torch.random.default_generator.manual_seed(seed)
    source = pulse.generate(pulse.Shape("mechanism", s, m), BATCH, STEPS, "cpu")
    spec = pulse.LessonBatch([pulse.Lesson("screen", power=0.01, smooth=0.01)], BATCH, "cpu")

    def stream():
        return policy.Stream(w, s, m, range(SEED, SEED + BATCH))

    def control():
        return pulse.control(net, source, spec, steps=STEPS)[0]

    tape, commands, state = packets(stream(), source)
    stats = audit(net, control, commands, state)
    reference = [p.grad.clone() for p in net.parameters()]
    policy_ms, train_ms = [], []
    clock = time.thread_time_ns
    for k in range(REPEATS + 1):
        agent = stream()
        start = clock()
        for packet in tape:
            agent.receive(**packet)
            agent.issue()
        forward = clock() - start
        del agent
        net.zero_grad(set_to_none=True)
        start = clock()
        loss = control()
        loss.backward()
        train = clock() - start
        require(float(loss.detach()) == stats["loss"], "Loss changed on replay")
        if k:
            policy_ms.append(forward / 1e6)
            train_ms.append(train / 1e6)
        else:
            same = all(torch.equal(p.grad, g) for p, g in zip(net.parameters(), reference, strict=True))
            require(same, "Saved tensor hooks changed gradients")
    for p, a in zip(net.parameters(), w.arrays, strict=True):
        require(np.array_equal(p[0].detach().numpy(), a), "Checkpoint weights changed")
    return dict(
        width=d,
        sensors=s,
        motors=m,
        seed=seed,
        parameters=w.count,
        state_bytes=state,
        policy_cpu_ms=policy_ms,
        train_cpu_ms=train_ms,
        **stats,
    )


def generate():
    verify_models()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    require(torch.get_default_dtype() == torch.float32 and not torch.cuda.is_initialized(), "Expected float32 CPU")
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    load = getattr(os, "getloadavg", lambda: None)
    report = dict(
        **PROTOCOL,
        utc=datetime.now(UTC).isoformat(),
        cpu=next(iter(affinity)) if len(affinity) == 1 else None,
        processor=platform.processor() or platform.machine(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        load_start=load(),
    )
    report["rows"] = [measure(d, i) for d in MODELS for i in range(len(SHAPES))]
    require(not torch.cuda.is_initialized(), "Unexpected GPU initialization")
    report.update(cpu_seconds=time.process_time(), load_end=load(), peak_rss_bytes=None)
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_rss_bytes"] = peak * (1024 if sys.platform == "linux" else 1)
    check(report)
    return report


def table(rows):
    yield "| Width | Sensors × motors | Parameters | State B | Saved B | Policy ms | Train ms |"
    yield "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for r in rows:
        yield (
            f"| {r['width']} | {r['sensors']} × {r['motors']} | {r['parameters']:,} | "
            f"{r['state_bytes']:,} | {r['saved_bytes']:,} | "
            f"{median(r['policy_cpu_ms']):.3f} | {median(r['train_cpu_ms']):.3f} |"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    read = commands.add_parser("validate", help="Check the published data and both checkpoints offline")
    source = read.add_mutually_exclusive_group()
    source.add_argument("file", type=Path, nargs="?", default=FILE)
    source.add_argument("--rerun", type=Path, metavar="FILE", help="Check a fresh run without comparing timings")
    write = commands.add_parser("generate", help="Run the CPU measurement and create a new JSON file")
    write.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    if args.action == "generate":
        if args.file.exists():
            parser.error("Choose a new output file")
        report = generate()
        data = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.file.open("x", encoding="utf-8", newline="\n") as out:
            out.write(data)
    else:
        report = validate(args.rerun or args.file, published=args.rerun is None)
    print(*table(report["rows"]), sep="\n")


if __name__ == "__main__":
    main()
