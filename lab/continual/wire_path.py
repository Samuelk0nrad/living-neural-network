"""Train the existing flexible recurrent model on four-step motion and reward forecasts."""

from itertools import product

import numpy as np

from ..transfer.model import SCALE
from . import joint
from .core import train
from .data import SHAPES, datasets
from .gated import cell_backward, cell_step
from .mixed import ROUTES
from .mixed_horizon import schedules
from .run import arguments, run
from .wire_memory import WireMemory

INITS = range(190, 196)
CASES = ("teacher", "mixed", "path")
DEPTH = 4
LIVES = 4


def add_into(total, gradients):
    for dst, grad in zip(total, gradients, strict=True):
        dst += grad


def path_loss(model, readings, commands, targets, *, depth=DEPTH):
    """Use a measured prefix once per block. Everything inside a block is forecast."""
    n, steps, motors = commands.shape
    if depth < 1 or steps % depth:
        raise ValueError("A training sequence must contain complete forecast blocks")
    sensors = readings.shape[2]
    states, real = model.measured_states(readings, commands, targets)
    wires, width = states.shape[2:]
    blocks = n * (steps // depth)
    actions = commands.reshape(blocks, depth, motors)
    labels = targets.reshape(blocks, depth, sensors + 1)
    start = readings[:, ::depth].reshape(blocks, sensors)
    state = states[:, ::depth].reshape(blocks, wires, width)
    measured = labels[:, :, :-1].cumsum(axis=1) / SCALE
    terms = measured.size
    normalized = np.zeros_like(start)
    cache, updates = [], []
    loss = 0.0
    for t in range(depth):
        predicted, physical = model.dynamics._forward(state.swapaxes(1, 2), actions[:, t])
        normalized += predicted
        x = start + SCALE * normalized
        reward, features = model._value(x, state[:, motors:])
        error = normalized - measured[:, t]
        norm = np.hypot(1, error)
        residual = reward - labels[:, t, -1]
        loss += (norm - 1).sum() / terms + 0.5 * (residual**2).sum() / (blocks * depth)
        cache.append(
            (
                state,
                predicted,
                physical,
                x,
                features,
                error / (terms * norm),
                residual * (1 - reward**2) / (blocks * depth),
            )
        )
        if t + 1 < depth:
            frame = np.concatenate((actions[:, t], np.clip(predicted, -4, 4)), axis=1)
            new, saved = cell_step(model.cell, state.reshape(-1, width), frame.reshape(-1, 1))
            updates.append(saved)
            state = new.reshape(blocks, wires, width)

    physical_grad = [np.zeros_like(w) for w in model.dynamics.weights]
    value_grad = [np.zeros_like(w) for w in model.readout]
    cell_grad = [np.zeros_like(w) for w in model.cell]
    dstate = np.zeros_like(state)
    position_grad = np.zeros_like(start)
    for t in reversed(range(depth)):
        prior, predicted, physical, x, features, error_grad, logit_grad = cache[t]
        gradients, dx, inner = model._value_backward(x, prior[:, motors:], *features, logit_grad)
        add_into(value_grad, gradients)
        # A change affects every later reading and every later reward.
        position_grad += error_grad + SCALE * dx
        delta_grad = position_grad.copy()
        if t + 1 < depth:
            carry, frame_grad = cell_backward(
                model.cell, cell_grad, prior.reshape(-1, width), updates[t], dstate.reshape(-1, width), with_input=True
            )
            dstate = carry.reshape(blocks, wires, width)
            delta_grad += frame_grad.reshape(blocks, wires)[:, motors:] * (np.abs(predicted) < 4)
        gradients, hidden_grad = model.dynamics._backward(physical, delta_grad, with_history=True)
        add_into(physical_grad, gradients)
        dstate += hidden_grad.swapaxes(1, 2)
        dstate[:, motors:] += inner @ model.readout[4].T
    # Every block starts from a measured prefix. The same cell also built those prefixes.
    direct = np.zeros_like(states)
    direct[:, ::depth] = dstate.reshape(n, steps // depth, wires, width)
    add_into(cell_grad, model.through_history(states, real, direct))
    return float(loss), physical_grad + value_grad + cell_grad


class Scheduled:
    def __init__(self, model, schedule):
        self.model, self.weights = model, model.weights
        self.schedule = iter(schedule.flat)

    def loss_and_gradients(self, *batch):
        if next(self.schedule):
            return path_loss(self.model, *batch)
        return self.model.loss_and_gradients(*batch)


def fit(init, case, *, episodes=joint.EPISODES, epochs=joint.PASSES):
    model = WireMemory(init)
    data = datasets(init, episodes, shapes=SHAPES, prepare=joint.sequences(init, True, block=DEPTH))
    schedule = schedules(init, epochs, episodes // 4)[case]
    updates = train(Scheduled(model, schedule), data, init, epochs=epochs, batch=4)
    if updates != schedule.size:
        raise ValueError("Incomplete training schedule")
    return model, updates


def measure(init, case, *, confirm=False, archive=None):
    model, steps = fit(init, case)
    if archive and confirm and init == 230 and case == "mixed":
        from .demo import save

        save(model, archive)
    methods = (*joint.METHODS, "neutral") if case == "teacher" else joint.METHODS
    lives = []
    base, first, count = (30000, 230, 8) if confirm else (26000, INITS.start, LIVES)
    for route, offset in (("lab", base), ("generated", base + 100)):
        start = offset + (init - first) * count
        for seed, method in product(range(start, start + count), methods):
            lives.append(joint.evaluate(model, method, route, seed))
    return {
        "init": init,
        "case": case,
        "parameters": sum(w.size for w in model.weights),
        "updates": steps,
        "lives": lives,
    }


if __name__ == "__main__":
    from functools import partial

    parser = arguments(__doc__)
    parser.add_argument("--confirm", action="store_true", help="Repeat the two fixed conditions with new trials")
    parser.add_argument("--archive", help="Save the first mixed confirmation model for replay")
    args = parser.parse_args()
    if args.archive and not args.confirm:
        parser.error("--archive requires --confirm")
    seeds = range(230, 236) if args.confirm else INITS
    cases = ("teacher", "mixed") if args.confirm else CASES
    run(
        args,
        [(i, c) for c in cases for i in seeds],
        partial(measure, confirm=args.confirm, archive=args.archive),
        depth=DEPTH,
        cases=cases,
        episodes=joint.EPISODES,
        epochs=joint.PASSES,
        shapes=SHAPES,
        routes=ROUTES,
    )
