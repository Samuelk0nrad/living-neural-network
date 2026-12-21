"""Learn delayed consequences from longer forks while preserving two-step live planning."""

from itertools import product
from pathlib import Path

import numpy as np

from . import (
    balanced,
    demo,
    rank_training,
    reached_branches,
    ring,
    screen,
    selection,
    transfer_check,
)
from .core import train
from .data import LENGTH, SHAPES
from .run import arguments, run

# Development only. Compare the chosen recipe against three tail policies
# and a mixture of the immediate and one-second return contrasts.
CASES = (
    (2, "zero", 1.0),
    (5, "zero", 1.0),
    (5, "random", 1.0),
    (10, "zero", 1.0),
    (10, "random", 1.0),
    (10, "hold", 1.0),
    (10, "zero", 0.25),
)
FOLLOW_UP = ((10, "zero", 0.25), (5, "zero", 0.25), (5, "random", 1.0), (10, "zero", 0.5))
STRENGTH = 60.0


def shift_targets(labels, tail, mix, strength=STRENGTH):
    """Distill a longer reward difference into the existing four endpoint labels.

    Let s = (+,+,-,-), d = (values - rewards) @ s / 4 and z be the
    desired change to the true half-gap. The original reward loss uses
    ||values-rewards||²/8 + strength*d²/2. Replacing only the second term
    by strength*(d-z)²/2 gives exactly the same gradients as shifting the
    rewards by s * strength*z/(1+strength) before both terms. The two
    objectives differ by a label-only constant. Keep the two-branch mean,
    observed history, sensor labels and within-branch reward changes intact.
    """
    if not 0 <= mix <= 1 or strength < 0 or not np.isfinite(strength):
        raise ValueError("Invalid mixing fraction or contrast weight")
    if labels.ndim != 4 or labels.shape[1:3] != (2, 2) or tail.ndim != 3 or tail.shape[::2] != (len(labels), 2):
        raise ValueError("Expected two immediate endpoints and paired delayed rewards")
    if not tail.shape[1] or not mix or not strength:
        return labels
    scores = labels[..., -1]
    current = (scores[:, 0].mean(axis=-1) - scores[:, 1].mean(axis=-1)) / 2
    future = (tail[:, :, 0] - tail[:, :, 1]).mean(axis=1) / 2
    z = mix * (future - current) * tail.shape[1] / (tail.shape[1] + 2)
    shifted = labels.copy()
    offset = z[:, None] * (strength / (1 + strength))
    shifted[:, 0, :, -1] += offset
    shifted[:, 1, :, -1] -= offset
    return shifted


def dataset(init, shape, episodes, history, horizon, continuation, mix):
    observations, actions, ends, rewards = reached_branches.labelled(
        init, shape, episodes, history, variant="future", horizon=horizon, continuation=continuation
    )
    scores = rewards[:, LENGTH:].reshape(episodes, len(rank_training.PREFIXES), horizon * 2)
    base = np.concatenate((rewards[:, :LENGTH], scores[:, :, :4].reshape(episodes, -1)), axis=1)
    packed, commands, labels = rank_training.pack_branches(
        observations, actions, ends[:, :, :4], base, history, zero=True
    )
    delayed = scores[:, :, 4:].reshape(len(labels), horizon - 2, 2)
    return packed, commands, shift_targets(labels, delayed, mix)


def fit(init, horizon, continuation, mix, *, episodes=4096, epochs=8):
    if episodes % len(SHAPES):
        raise ValueError("Provide equal numbers of episodes per layout")
    model = balanced.BalancedProbe(init, "motion", True)
    data = [
        dataset(init, j, episodes // len(SHAPES), model.history, horizon, continuation, mix) for j in range(len(SHAPES))
    ]
    steps = train(rank_training.RankLoss(model, STRENGTH), data, init, epochs=epochs, batch=32)
    return model, steps


def measure(init, horizon, continuation, mix, archives=None):
    if init in selection.INITS:
        start = 44000 + (init - selection.INITS[0]) * selection.LIVES
        draws = range(start, start + selection.LIVES)
    else:
        draws = screen.seeds(init)
    base, steps = fit(init, horizon, continuation, mix)
    if archives is not None:
        demo.save(base, Path(archives) / f"{horizon}-{continuation}-{mix}-{init}.npz")
    net = selection.configure(base, transfer_check.CALIBRATION)
    return {
        "init": init,
        "horizon": horizon,
        "tail": continuation,
        "mix": mix,
        "updates": steps,
        "parameters": sum(w.size for w in net.weights),
        **selection.evaluate(net, draws),
    }


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--archives", type=Path)
    parser.add_argument("--selection", action="store_true", help="Follow up the partial delayed target and cart gains")
    args = parser.parse_args()
    inits, cases = (selection.INITS, FOLLOW_UP) if args.selection else (screen.INITS, CASES)
    jobs = [(i, *case, args.archives) for i, case in product(inits, cases)]
    run(args, jobs, measure, bodies=screen.BODIES, families=ring.FAMILIES, cases=cases, lives=screen.LIVES)
