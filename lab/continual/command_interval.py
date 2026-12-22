"""Hold physics time and weights fixed while changing how often control is updated."""

from itertools import product
from pathlib import Path

import numpy as np

from ..transfer import TICKS
from ..worlds.base import DT
from . import screen, soft_planning
from .context import ContextAgent
from .lifetime import STEPS, schedule
from .run import arguments, run

DURATION = STEPS * TICKS
INTERVALS = (1, 2, 4, 5, 8, 10, 20)
CASES = [(t, "fixed") for t in INTERVALS] + [(t, "budget") for t in INTERVALS if t != TICKS]


def proposals(seed, motors, ticks, mode, *, visit=0):
    """Match random directions at coinciding times. Preserve the exact published 100 ms menus."""
    if type(ticks) is not int or ticks not in INTERVALS or mode not in ("fixed", "budget"):
        raise ValueError("Choose a supported interval and proposal budget")
    original = schedule(seed, visit, motors, STEPS, grid=False)
    # Reserve fifty random vectors at each physics tick. Use the same first
    # twelve as the live planner at every multiple of the reference interval.
    rng = np.random.default_rng([seed, 1646, visit] if visit else [seed, 1646])
    bank = rng.uniform(-1, 1, (DURATION, 50, motors))
    bank[::TICKS, :12] = np.asarray([row[2][1:13] for row in original])
    for step, vectors in enumerate(bank[::ticks]):
        if mode == "fixed":
            n = 12
        else:
            # One zero plus +/- pairs. Alternate around an even budget to
            # preserve symmetry. At 160 ms, 125 odd menus sum to 4,999
            # proposals. Every other supported rate totals exactly 5,000.
            n = (5 * ticks - 1 + step % 2) // 2
        yield np.concatenate((np.zeros((1, motors)), vectors[:n], -vectors[:n]))


def visit(model, body, seed, ticks, mode, *, transform=None):
    """Run a full 20 s visit. Dump no state from the simulator into the model."""
    factory = getattr(model, "make_agent", None)
    agent = ContextAgent(model, "frozen", seed) if factory is None else factory(seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    initial_crashes = body.crashes
    rewards = []
    count = 0
    for menu in proposals(seed, body.motors, ticks, mode):
        if transform is not None:
            menu = transform(menu)
        command = agent.choose(before, menu, horizon=2, reward=True)
        reward = body.step(command, ticks=ticks)
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        rewards.append(reward)
        count += len(menu)
    # Whole-visit means are exact. A partial interval contributes its mean
    # in proportion to overlap when a quarter boundary falls within it.
    scores = np.repeat(rewards, ticks)
    return {
        "mean": float(np.mean(rewards)),
        "early": float(scores[: DURATION // 4].mean()),
        "late": float(scores[DURATION // 2 :].mean()),
        "crashes": body.crashes - initial_crashes,
        "decisions": len(rewards),
        "proposals": count,
    }


def measure(init, ticks, mode, archives):
    net = soft_planning.load(init, archives)
    trials = [
        {"body": name, "seed": seed, **visit(net, screen.body(name, seed), seed, ticks, mode)}
        for name, seed in product(screen.BODIES, screen.seeds(init))
    ]
    return {"init": init, "ticks": ticks, "mode": mode, "trials": trials}


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path, default=soft_planning.ARCHIVES)
    args = parser.parse_args()
    jobs = [(i, t, m, args.archives) for (t, m), i in product(CASES, screen.INITS)]
    run(args, jobs, measure, cases=CASES, bodies=screen.BODIES, dt=DT, duration=DURATION, lives=screen.LIVES)
