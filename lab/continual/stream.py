"""Test carrying the shared GRU training state between minibatches."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from .gated import GatedModel, RecurrentAgent, fit, rmse
from .lifetime import ROUTE
from .memory import samples
from .memory_probe import return_life
from .progression import progression
from .run import arguments, run
from .switch_training import mix_suffixes

INITS = range(180, 186)
EPISODES = 4096
EPOCHS = 6
CONDITIONS = ("ordinary", "single", "stream", "both")
METHODS = ("frozen", "slow")


def episode_data(init, condition, episodes):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    obs, actions = samples(init, 1, episodes)
    if condition in ("single", "both"):
        return mix_suffixes(obs, actions, init)
    return obs, actions


def terminal_state(model, actions, delta, initial):
    """Return this batch's terminal state from one explicit forward pass."""
    _, _, caches = model.predict_sequence(actions, delta, initial)
    return caches[-1][-1].copy()


def fit_carried(observations, actions, seed, *, epochs=EPOCHS, width=32, trace=None):
    """Train with batch-truncated gradients and a detached state stream."""
    obs, acts = np.asarray(observations), np.asarray(actions)
    if (
        obs.ndim != 3
        or acts.ndim != 3
        or obs.shape[:2] != (acts.shape[0], acts.shape[1] + 1)
        or obs.shape[2:] != (2,)
        or acts.shape[2:] != (2,)
        or len(acts) % 32
    ):
        raise ValueError("expected 32-step two-wire episodes in complete batches of 32")
    if epochs < 1 or width < 1:
        raise ValueError("epochs and width must be positive")
    delta = np.diff(obs, axis=1)
    model = GatedModel(seed, width)
    from .plasticity import GradientAdam

    opt = GradientAdam(model, 0.002)
    rng = np.random.default_rng([seed, 5])
    model.fit_losses = []
    hidden = np.zeros((32, width))
    for epoch in range(epochs):
        order = rng.permutation(len(obs))
        losses = []
        for batch, start in enumerate(range(0, len(order), 32)):
            ids = order[start : start + 32]
            batch_actions, batch_delta = acts[ids], delta[ids]
            initial = hidden.copy()
            terminal = terminal_state(model, batch_actions, batch_delta, initial)
            loss, gradients = model.loss_and_gradients(batch_actions, batch_delta, initial)
            opt.step(gradients)
            if trace is not None:
                trace(epoch, batch, initial.copy(), terminal.copy())
            # NumPy state has no gradient history: TBPTT stops at this batch.
            hidden = terminal
            losses.append(loss)
        model.fit_losses.append(float(np.mean(losses)))
    return model


def fit_condition(init, condition, *, episodes=EPISODES, epochs=EPOCHS, trace=None):
    obs, actions = episode_data(init, condition, episodes)
    if condition in ("ordinary", "single"):
        return fit(obs, actions, init, epochs=epochs, width=32)
    return fit_carried(obs, actions, init, epochs=epochs, width=32, trace=trace)


def measure(init, condition, *, episodes=EPISODES, epochs=EPOCHS):
    model = fit_condition(init, condition, episodes=episodes, epochs=epochs)
    source = samples(init, 3, 32)
    before = rmse(model, *source)
    return_base = 25000 + (init - 180) * 4
    arrival_base = 25100 + (init - 180) * 4
    returns = [
        return_life(model, method, seed, source) for method in METHODS for seed in range(return_base, return_base + 4)
    ]
    arrivals = [
        {"seed": seed, "method": method, "visits": progression(RecurrentAgent(deepcopy(model), method, seed), seed)}
        for method in METHODS
        for seed in range(arrival_base, arrival_base + 4)
    ]
    return {
        "init": init,
        "condition": condition,
        "parameters": sum(w.size for w in model.weights),
        "episodes": episodes,
        "epochs": epochs,
        "before": before,
        "returns": returns,
        "arrivals": arrivals,
    }


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    if args.episodes < 32 or args.episodes % 32 or args.epochs < 1:
        parser.error("--episodes must be a positive multiple of 32 and --epochs must be positive")
    jobs = list(product(INITS, CONDITIONS))
    run(
        args,
        jobs,
        measure,
        episodes=args.episodes,
        epochs=args.epochs,
        conditions=CONDITIONS,
        methods=METHODS,
        route=ROUTE,
        arrival_count=6,
        extra_forwards_per_carried_model=args.episodes // 32 * args.epochs,
    )


if __name__ == "__main__":
    main()
