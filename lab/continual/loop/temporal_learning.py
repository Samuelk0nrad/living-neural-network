"""Use the next batch's control loss to train the time span of one existing forecast."""

import math
from copy import deepcopy

import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from . import effect_learning, interference, teaching
from .temporal import EVENTS


def packet_index(alternatives, steps):
    """Draw a packet for the whole batch independently of the five commands used at it."""
    if steps < EVENTS or len(alternatives) < 2:
        raise ValueError("A complete future and an independent uniform draw are required")
    sample = (float(alternatives[1, 0, 0, 0]) + 1) / 2
    if not 0 <= sample < 1:
        raise ValueError("Expected a draw in [-1, 1)")
    return int(sample * (steps - EVENTS + 1))


def question(net, cfg, sample, *, measure=True):
    """Run the entire real trajectory, privately following six choices at one sampled packet."""
    env, price, alternatives = sample
    at = packet_index(alternatives, cfg.steps)
    nodes, queries, actual = [], [], []

    def capture(i, world, before, packet, h, sent, score):
        if i == at:
            x, _, r, *_ = packet
            commands = torch.cat((sent[None], alternatives[0]))
            trace, motion = effect_learning.continuations(
                net, env, world, i, h, x, r, price, commands, events=EVENTS, serial=True
            )
            inputs = tuple(z.detach() for z in (before, *packet))
            queries.append((inputs, commands[:3], motion[:3], trace))
        if at <= i < at + EVENTS:
            actual.append(score.detach())

    reward, _ = interference.rollout(net, env, price, nodes=nodes, capture=capture)
    raw, bounded = interference.motor_gradients(net, cfg, reward, nodes, measure=measure)
    (query,) = queries
    if not torch.equal(query[-1][0], torch.stack(actual)):
        raise ValueError("The original command did not reproduce the uninterrupted return")
    return at, reward.detach(), raw, bounded, query


def labels(trace, weights):
    """Mix the centered returns and win probabilities for every prefix of the same future."""
    if trace.shape[:2] != (6, EVENTS) or weights.shape != (EVENTS,):
        raise ValueError("Expected six interventions with weights for all durations")
    with torch.no_grad():
        scores = torch.stack([trace[:, :end].mean(1) for end in range(1, EVENTS + 1)])
        effects = scores[:, :3] - scores[:, 3:].mean(1, keepdim=True)
        win = 0.5 + 0.5 * (scores[:, :1] - scores[:, 1:]).sign().mean(1)
    return (weights[:, None, None, None] * effects).sum(0), (weights[:, None, None] * win).sum(0)


def auxiliary(net, query, weights):
    inputs, commands, motion, trace = query
    change, win = labels(trace, weights)
    tape = (*inputs, win, commands, motion, change)
    # The next batch sees updated parameters. A retained derivative must
    # still refer to the old values, even after vector_to_parameters.
    snapshot = deepcopy(net) if weights.requires_grad else net
    terms, _ = interference.forecasts(snapshot, tape)
    _, gap, total = terms
    loss = total + (teaching.AMPLIFY - 1) * gap
    gradient = interference.vector_gradient(snapshot, loss, create_graph=weights.requires_grad)
    return gradient, torch.stack(terms).detach()


def optimize(net, cfg, control=None):
    """Learn a schedule or replay a fixed one starting with the same parent and training draws."""
    if (
        cfg.variety != 4
        or cfg.fast != 1
        or cfg.availability != 1
        or cfg.cost
        or cfg.steps != 64
        or cfg.clock not in ("amplify", "motor_only")
        or (cfg.clock == "motor_only" and control is None)
    ):
        raise ValueError("Expected the matched 64-event training schedule")
    layouts = cfg.shapes()
    theta = parameters_to_vector(net.parameters()).detach()
    moments = (torch.zeros_like(theta), torch.zeros_like(theta))
    logits = theta.new_zeros(EVENTS, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=teaching.META_LR, foreach=False) if control is None else None
    if control is not None:
        control = torch.as_tensor(control, dtype=theta.dtype)
        if control.shape != (cfg.updates, EVENTS):
            raise ValueError("Incompatible duration schedule")
    previous = None
    applied, derivatives, history, packets = [], [], [], []
    for j in range(cfg.updates):
        layout = layouts[j % len(layouts)]
        sample = interference.draw(cfg, layout, cfg.stream + j)
        at, reward, raw, bounded, query = question(net, cfg, sample, measure=previous is not None)
        if previous is not None:
            (direction,) = torch.autograd.grad(previous, logits, grad_outputs=raw)
            if not torch.isfinite(direction).all():
                raise FloatingPointError("Nonfinite derivative through optimizer")
            derivatives.append(direction.tolist())
            logits.grad = direction
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        weights = logits.softmax(0) if control is None else control[j]
        prediction, terms = auxiliary(net, query, weights)
        g = bounded + cfg.auxiliary * prediction
        rate = cfg.lr * (0.55 + 0.45 * math.cos(math.pi * j / cfg.updates))
        candidate, moments, norm = teaching.step(theta, g, moments, j + 1, rate)
        if not torch.isfinite(candidate).all():
            raise FloatingPointError("Nonfinite neural update")
        previous = candidate if control is None else None
        theta = candidate.detach()
        vector_to_parameters(theta, net.parameters())
        applied.append(weights.detach().tolist())
        history.append([reward.item(), *terms.tolist(), bounded.norm().item(), norm.item()])
        packets.append(at)
    return {"applied": applied, "derivatives": derivatives, "history": history, "packets": packets}
