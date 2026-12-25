"""Numerical check of one 80-row pass versus two 40-row passes at fixed weights.

Run on one CPU thread. Changing the shape can change rounding, so replay the
same single-precision example draws at both precisions. No optimizer steps.
"""

from copy import copy
from dataclasses import replace

import torch

from . import coverage, online, practice_order, rigs
from .paired_batches import PairedBatches, _half


def _draw(batches, slot, dtype):
    """Split the original Lag tapes only after all float32 draws, even for float64."""
    _, cfg, original, prices, tapes = batches._draw(slot)
    env = copy(original)
    for k, v in vars(original).items():
        if torch.is_tensor(v) and v.is_floating_point():
            setattr(env, k, v.to(dtype))
    halves = [_half(env, side) for side in (0, 1)]
    for name, value in vars(env).items():
        if torch.is_tensor(value):
            axis = 1 if value.ndim == 3 and name != "axes" else 0
            joined = torch.cat([getattr(part, name) for part in halves], axis)
            if not torch.equal(joined, value):
                raise ValueError(f"Different exogenous draws for {name}")
    return cfg, (env, *halves), torch.cat(prices).to(dtype), torch.cat(tapes, 1).to(dtype)


def _run(net, sample, index, state=None):
    cfg, worlds, prices, draws = sample
    env = worlds[index]
    flight = isinstance(env, rigs.Rig)
    if index:
        prices = prices.chunk(2)[index - 1]
        draws = draws.chunk(2, 1)[index - 1]
    contacts, commands, end = [], [], []

    def gate(hit, rest):
        # The auxiliary forecast also calls the simulator under no_grad.
        hit = original(hit, rest)
        if torch.is_grad_enabled():
            contacts.append(hit & (rest <= 0))
        return hit

    def record(packet, midpoint, use, first, last):
        commands.extend((first.detach(), last.detach()))

    if flight:
        original = env.gate
        env.gate = gate
    loss, stats, rewards, _ = online.trajectory(
        net,
        env,
        cfg,
        price=prices,
        draws=draws,
        entry=state,
        record=end.append if flight else None,
        mimic=record if flight else None,
    )
    if not torch.isfinite(stats).all() or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training outcome")
    if not flight:
        return loss
    hits = torch.stack(contacts)
    actions = torch.stack(commands)
    if (
        hits.shape != (2 * cfg.steps, len(env.u), 1)
        or actions.shape != (cfg.steps, len(env.u), 2)
        or rewards.shape != (cfg.steps, len(env.u), 1)
        or (hits[::2] & ~hits[1::2]).any()
        or not torch.isfinite(actions).all()
        or not torch.isfinite(rewards).all()
    ):
        raise ValueError("Invalid active contact, command or reward trace")
    return loss, rigs.boundary(end[0], "lag"), (hits, actions, rewards)


def _gradient(net, loss):
    net.zero_grad(set_to_none=False)
    loss.backward()
    gradient = torch.cat([p.grad.flatten() for p in net.parameters()])
    if not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite gradient")
    return gradient


def check(cfg, dtype):
    net, _ = practice_order.initialize(cfg)
    net.to(dtype)
    batches = PairedBatches(net, cfg, "blended")
    print(f"{dtype} · relative L2 difference of summed gradients before the optimizer clip", flush=True)
    records = []
    for start in (0, 8):
        # One full group, then two disjoint halves. Keep every carried field
        # separate through all four windows, including delayed commands.
        states = [None] * 3
        for draw in range(start, start + 4):
            flight, ordinary = (_draw(batches, j, dtype) for j in (draw, draw + 4))
            grads, rows = [], []
            for index in range(3):
                loss, states[index], trace = _run(net, flight, index, states[index])
                rows.append(trace)
                if index == 0:
                    full = _gradient(net, loss) + _gradient(net, _run(net, ordinary, index))
                else:
                    grads.append(_gradient(net, 0.5 * (loss + _run(net, ordinary, index))))
            difference = grads[0] + grads[1] - full
            relative = difference.norm() / full.norm()
            if not torch.isfinite(relative):
                raise FloatingPointError("Undefined relative gradient difference")
            print(
                f"Draws {draw:2d} + {draw + 4:2d}   {relative.item():.9g}   max component {difference.abs().max().item():.9g}",
                flush=True,
            )
            records.append(tuple((a, torch.cat((b, c), 1)) for a, b, c in zip(*rows, strict=True)))

    # Concatenate windows in time and independent groups by row.
    def series(field, side):
        return torch.cat([torch.cat([row[field][side] for row in group]) for group in (records[:4], records[4:])], 1)

    full, split = (series(0, i) for i in (0, 1))
    print("160 generated lives · 256 commands each · 10.24 seconds")
    for label, a, b in (("20 ms active hits", full, split), ("40 ms falls", full[1::2], split[1::2])):
        changed = a != b
        print(
            f"{label} · full {a.sum()}, halves {b.sum()}, {changed.sum()} of {a.numel()} flags differ in {changed.any(0).sum()} lives"
        )
        print(
            "Cumulative lives differing by window",
            [int(x.any(0).sum()) for x in (changed[: n * len(a) // 4] for n in range(1, 5))],
        )
    command = (series(1, 0) - series(1, 1)).abs()
    gain = series(2, 0) - series(2, 1)
    print(f"Max command difference · first {command[0].max():.9g}, entire visit {command.max():.9g}")
    print(
        f"Mean reward full minus halves {gain.mean():+.12g} · mean absolute per-life change {gain.mean(0).abs().mean():.12g}",
        flush=True,
    )


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    cfg = replace(coverage.schedule("lag", 1240), updates=16, stream=1930885)
    coverage.model("parent", cfg.seed)
    if (cfg.width, cfg.batch, cfg.steps, len(cfg.shapes())) != (128, 80, 64, 16):
        raise ValueError("Expected the original Lag dimensions")
    print(f"Long Changing {cfg.seed} · stream {cfg.stream} · {cfg.batch} rows · {cfg.steps} ticks per window")
    for dtype in (torch.float32, torch.float64):
        torch.random.default_generator.manual_seed(1957287)
        check(cfg, dtype)


if __name__ == "__main__":
    main()
