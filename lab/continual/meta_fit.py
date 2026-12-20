"""First-order meta-fit of a predictor initialization for one recent-data update."""

from __future__ import annotations

from copy import deepcopy
from itertools import product

import numpy as np

from ..transfer.model import SCALE
from .core import Agent, Temporal, prediction_error
from .data import datasets
from .lifetime import ROUTE, lifetime, standard_bodies
from .plasticity import GradientAdam
from .progression import progression
from .run import arguments, run

INITS = range(110, 116)
EPISODES = 4096
EPOCHS = 6
INNER_RATES = {"meta_001": 0.001, "meta_01": 0.01}
BATCH = 32
CONDITIONS = (*INNER_RATES, "ordinary", "sham")


def _copy_weights(weights):
    return [weight.copy() for weight in weights]


def _loss_grad(weights, past, actions, delta):
    model = Temporal(0)
    model.weights = weights
    return model.loss_and_gradients(past, actions, delta)


def meta_gradients(weights, support, query, *, inner_rate=0.001, sham=False):
    """Return query gradients at one-step-adapted weights (or unadapted sham)."""
    _, support_grad = _loss_grad(weights, *support)
    adapted = _copy_weights(weights)
    if not sham:
        for value, grad in zip(adapted, support_grad, strict=True):
            value -= inner_rate * grad
    _, query_grad = _loss_grad(adapted, *query)
    return query_grad, support_grad, adapted


def _batched_grad(weights, past, actions, delta):
    """Independent per-task predictor gradients, vectorized over task axis."""
    w, b, v, c = weights
    past = past.reshape(*past.shape[:2], -1)
    if w.ndim == 2:
        hidden = np.tanh(np.einsum("bri,ih->brh", past, w) + b)
        response = (np.einsum("brh,hk->brk", hidden, v) + c).reshape(*hidden.shape[:2], 3, 2)
    else:
        hidden = np.tanh(np.einsum("bri,bih->brh", past, w) + b[:, None, :])
        response = (np.einsum("brh,bhk->brk", hidden, v) + c[:, None, :]).reshape(*hidden.shape[:2], 3, 2)
    query = np.concatenate((np.ones((*actions.shape[:2], 1)), actions), axis=-1)
    error = np.einsum("brk,brkj->brj", query, response) - delta / SCALE
    norm = np.sqrt(1 + error**2)
    grad = error / (norm * (error.shape[1] * error.shape[2]))
    output = (query[..., :, None] * grad[..., None, :]).reshape(*grad.shape[:2], 6)
    if v.ndim == 2:
        inner = np.einsum("brk,hk->brh", output, v) * (1 - hidden**2)
        return [
            np.einsum("bri,brh->bih", past, inner),
            inner.sum(axis=1),
            np.einsum("brh,brk->bhk", hidden, output),
            output.sum(axis=1),
        ]
    inner = np.einsum("brk,bhk->brh", output, v) * (1 - hidden**2)
    return [
        np.einsum("bri,brh->bih", past, inner),
        inner.sum(axis=1),
        np.einsum("brh,brk->bhk", hidden, output),
        output.sum(axis=1),
    ]


def fit(init, condition, *, episodes=EPISODES, epochs=EPOCHS):
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    model = Temporal(init)
    data = datasets(init, episodes, history=8, shapes=((2, 2),), rich=True, varied=True)[0]
    rows = len(data[1]) // episodes
    if rows != 32:
        raise ValueError("meta-fit expects 32 transitions per episode")
    optimizer = GradientAdam(model, 0.002)
    rng = np.random.default_rng([init, 181])
    task_data = [column.reshape(episodes, rows, *column.shape[1:]) for column in data]
    for _ in range(epochs):
        order = rng.permutation(episodes)
        for start in range(0, episodes, BATCH):
            ids = order[start : start + BATCH]
            frames, acts, targets = (column[ids] for column in task_data)
            if condition == "ordinary":
                grads = _batched_grad(model.weights, frames, acts, targets)
            else:
                split = rows // 2
                support = _batched_grad(model.weights, frames[:, :split], acts[:, :split], targets[:, :split])
                rate = INNER_RATES.get(condition, 0.0)
                adapted = [weight[None, ...] - rate * grad for weight, grad in zip(model.weights, support, strict=True)]
                if condition == "sham":
                    adapted = [np.broadcast_to(weight, (len(ids), *weight.shape)) for weight in model.weights]
                grads = _batched_grad(adapted, frames[:, split:], acts[:, split:], targets[:, split:])
            optimizer.step([part.mean(axis=0) for part in grads])
    return model, {
        "outer_updates": optimizer.steps,
        "outer_minibatches": optimizer.steps,
        "inner_steps": episodes * epochs if condition.startswith("meta_") else 0,
        "unique_rows": episodes * rows,
        "row_presentations": episodes * rows * epochs,
        "support_gradient_evaluations": episodes * epochs if condition != "ordinary" else 0,
        "query_gradient_evaluations": episodes * epochs,
    }


def measure(init, condition, *, episodes=EPISODES, epochs=EPOCHS):
    model, accounting = fit(init, condition, episodes=episodes, epochs=epochs)
    source = datasets(init + 50_000, 32, history=8, shapes=((2, 2),), rich=True, varied=True)[0]
    before = prediction_error(model, source)
    fresh = datasets(init + 90_000, 32, history=8, shapes=((2, 2),), rich=True, varied=True)[0]
    fresh_rows = 32
    fresh_loss = []
    for rate in INNER_RATES.values():
        post = []
        for episode in range(32):
            start = episode * fresh_rows
            split = start + 16
            end = start + fresh_rows
            support = tuple(part[start:split] for part in fresh)
            query = tuple(part[split:end] for part in fresh)
            _, _, adapted = meta_gradients(model.weights, support, query, inner_rate=rate)
            # Report the actual normalized pseudo-Huber loss using a temporary model.
            loss, _ = _loss_grad(adapted, *query)
            post.append(float(loss))
        pre = [
            model.loss_and_gradients(*(part[e * fresh_rows + 16 : (e + 1) * fresh_rows] for part in fresh))[0]
            for e in range(32)
        ]
        fresh_loss.append({"rate": rate, "before": float(np.mean(pre)), "after": float(np.mean(post))})
    arrivals = [
        {"seed": seed, "visits": progression(Agent(deepcopy(model), "slow", seed), seed, count=6, steps=200)}
        for seed in range(18000 + (init - 110) * 4, 18004 + (init - 110) * 4)
    ]
    returns = []
    for seed in range(18100 + (init - 110) * 4, 18104 + (init - 110) * 4):
        agent = Agent(deepcopy(model), "slow", seed)
        visits = lifetime(agent, seed, standard_bodies(seed))
        returns.append({"seed": seed, "visits": visits, "after": prediction_error(agent.model, source)})
    return {
        "init": init,
        "condition": condition,
        "parameters": sum(w.size for w in model.weights),
        "before": before,
        "fresh_adaptation": fresh_loss,
        "arrivals": arrivals,
        "returns": returns,
        **accounting,
    }


def main(argv=None):
    parser = arguments(__doc__)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args(argv)
    if args.episodes < BATCH or args.episodes % BATCH or args.epochs < 1:
        parser.error("--episodes must be a positive multiple of 32 and --epochs must be positive")
    jobs = list(product(INITS, CONDITIONS))
    run(
        args,
        jobs,
        measure,
        episodes=args.episodes,
        epochs=args.epochs,
        conditions=CONDITIONS,
        route=ROUTE,
        inner_rates=INNER_RATES,
        batch=BATCH,
        online_rate=0.0001,
    )


if __name__ == "__main__":
    main()
