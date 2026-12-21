"""Vary temporal context or dynamics width in the same 80 ms controller."""

import json
from itertools import product
from pathlib import Path
from time import process_time, process_time_ns

import numpy as np

from ..worlds.base import DT
from . import (
    balanced,
    command_interval,
    control_selection,
    demo,
    latency_selection,
    latency_training,
    rank_training,
    reached_branches,
    ring,
    screen,
    selection,
    timing_check,
)
from .context import ContextAgent
from .core import train
from .data import LENGTH, SHAPES
from .run import arguments, run

CASES = {
    "base": (8, 48),
    "h4": (4, 48),
    "h6": (6, 48),
    "h12": (12, 48),
    "h16": (16, 48),
    "w24": (8, 24),
    "w72": (8, 72),
    "w96": (8, 96),
}
REFERENCE = Path(__file__).resolve().parents[2] / "research" / "round-6" / "data" / "control-selection.json"


def model(init, case):
    if case not in CASES:
        raise ValueError("Unknown capacity setting")
    history, width = CASES[case]
    return balanced.BalancedProbe(init, "motion", True, history=history, width=width, features=24)


def fit(init, case, *, episodes=4096, epochs=8):
    """Same examples and optimizer as latency_training.fit(init, 'ends', ticks=4)."""
    net = model(init, case)
    if episodes < 1 or episodes % len(SHAPES):
        raise ValueError("Use equally many episodes per layout")
    n = episodes // len(SHAPES)
    rows = []
    for layout in range(len(SHAPES)):
        delays = latency_training.delays(init, layout, n, "ends")
        labels = reached_branches.labelled(
            init, layout, n, net.history, variant="future", ticks=4, delay_ticks=delays
        )
        rows.append(rank_training.pack_branches(*labels, net.history, zero=True))
    updates = train(rank_training.RankLoss(net, 60.0), rows, init, epochs=epochs, batch=32)
    return net, updates


def save(net, path):
    """Local research weights. The live demo format assumes a fixed history and width."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, history=net.history, width=net.width, **{f"w{i}": w for i, w in enumerate(net.weights)})


def load(path):
    with np.load(path, allow_pickle=False) as data:
        dims = data["history"].item(), data["width"].item()
        case = next((k for k, shape in CASES.items() if dims == shape), None)
        if case is None:
            raise ValueError("Unknown archived dimensions")
        net = model(selection.INITS[0], case)
        for i, w in enumerate(net.weights):
            saved = data[f"w{i}"]
            if saved.shape != w.shape or saved.dtype != w.dtype or not np.isfinite(saved).all():
                raise ValueError("Invalid parameter array")
            w[:] = saved
    return net


def check_reference(net, init, scores, reference):
    """The original setting must reproduce every saved visit and goal score."""
    rows = json.loads(REFERENCE.read_text())["runs"]
    original, = (r for r in rows if r["case"] == "p0.001/radius-square" and r["init"] == init)
    if {"init": init, "case": original["case"], **scores} != original:
        raise ValueError(f"Original scores changed at initialization {init}")
    if reference is not None:
        old = demo.load(reference / f"ends-4-{init}.npz", centered=True)
        if any(a.tobytes() != b.tobytes() for a, b in zip(net.weights, old.weights, strict=True)):
            raise ValueError(f"Original weights changed at initialization {init}")


def measure(init, case, archives, reference):
    draws = latency_selection.seeds(init)
    start = process_time()
    net, updates = fit(init, case)
    training = process_time() - start
    if updates != 8192 or (net.history, net.width) != CASES[case]:
        raise ValueError("Changed architecture or optimizer budget")
    if archives:
        save(net, archives / f"{case}-{init}.npz")
    configured = selection.configure(net, "p0.001")
    start = process_time()
    scores = control_selection.assess(configured, 4, "radius-square", draws)
    assessment = process_time() - start
    if case == "base":
        check_reference(net, init, scores, reference)
    row = {
        "init": init,
        "case": case,
        "history": net.history,
        "width": net.width,
        "parameters": sum(w.size for w in net.weights),
        "updates": updates,
        "fit_cpu_s": training,
        "assessment_cpu_s": assessment,
        **scores,
    }
    if archives:
        (archives / f"{case}-{init}.json").write_text(json.dumps(row, allow_nan=False) + "\n")
    means = [np.mean([t["mean"] for t in scores[key]]) for key in ("trials", "delayed")]
    print(f"{case} {init} ordinary {means[0]:+.5f} delayed {means[1]:+.5f}", flush=True)
    return row


def choice_cost(init, archives):
    """Interleave frozen decisions on the same recorded two-sensor, two-motor history."""
    seed = latency_selection.seeds(init)[0]
    layout, n = SHAPES.index((2, 2)), 4096 // len(SHAPES)
    readings, commands, _, rewards = reached_branches.labelled(
        init, layout, n, 16, variant="future", ticks=4, delay_ticks=latency_training.delays(init, layout, n, "ends")
    )
    menus = [
        control_selection.transform(menu, "radius-square")
        for menu in command_interval.proposals(seed, 2, 4, "budget")
    ]
    agents = {}
    for case in CASES:
        net = selection.configure(load(archives / f"{case}-{init}.npz"), "p0.001")
        agent = agents[case] = ContextAgent(net, "frozen", seed)
        agent.connect(3, 2)
        # Replay the prefix before the final fork of the first training
        # episode. No timed choice or result can change this history.
        before = np.append(readings[0, 0], 0.0)
        for t in range(LENGTH - 1):
            after = np.append(readings[0, t + 1], rewards[0, t])
            agent.observe(commands[0, t], after - before, before=before)
            before = after
        for menu in menus[:2]:
            agent.choose(before, menu, horizon=2)

    cost = {case: [] for case in agents}
    order = list(agents)
    for start in range(0, len(menus), 10):
        block = menus[start : start + 10]
        for case in order:
            agent = agents[case]
            begin = process_time_ns()
            for menu in block:
                agent.choose(before, menu, horizon=2)
            cost[case].append((process_time_ns() - begin) / (1000 * len(block)))
        order = order[1:] + order[:1]
    return {"init": init, "menu_seed": seed, "us_per_choice": cost}


def add_choice_cost(output, archives):
    """Measure after the parallel jobs finish so each model uses the same process."""
    report = json.loads(output.read_text())
    report["choice_cost"] = [choice_cost(i, archives) for i in report["inits"]]
    temporary = output.with_suffix(".json.part")
    temporary.write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(output)


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, help="Optional output directory for weights and per-fit results")
    parser.add_argument("--verify-against", type=Path, help="Also compare baseline weights with latency-selection")
    args = parser.parse_args()
    run(
        args,
        [(i, k, args.archives, args.verify_against) for k, i in product(CASES, selection.INITS)],
        measure,
        cases=CASES,
        inits=selection.INITS,
        bodies=screen.BODIES,
        families=ring.FAMILIES,
        lives=selection.LIVES,
        dt=DT,
        duration=command_interval.DURATION,
        delay=timing_check.DELAY,
        training="ends",
        ticks=4,
        proposals="radius-square",
        calibration="p0.001",
        features=24,
        episodes=4096,
        epochs=8,
        checked_weights=args.verify_against is not None,
    )
    if args.archives:
        add_choice_cost(args.output, args.archives)
