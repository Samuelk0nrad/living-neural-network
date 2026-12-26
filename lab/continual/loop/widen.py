"""Warm-start an ordinary wider Loop by duplicating hidden coordinates."""

import hashlib
import math
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import torch

from .cell import Loop


@torch.no_grad()
def widen(net, width, *, seed=0, spread=0.5):
    """Return an independent Loop. Hidden coordinate j initially equals j % net.width.

    For each outgoing edge, distribute (1 - spread) evenly and give the
    remainder to one randomly chosen copy. Each destination draws separately,
    so even two copies of the same destination can learn different functions.
    Zero spread is the tied-gradient control. No global RNG is advanced.
    """
    if type(net) is not Loop:
        raise TypeError("Widen an unpacked Loop")
    d = net.width
    if type(width) is not int or width <= d:
        raise ValueError("Choose a larger integer width")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Choose an unsigned 64-bit seed")
    if type(spread) not in (int, float) or not math.isfinite(spread) or not 0 <= spread <= 1:
        raise ValueError("Choose a finite spread between zero and one")

    # Morph on CPU once, before packing or graph capture. The cyclic order
    # also works when only a subset of features gets one more copy.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    old = torch.arange(d, device="cpu")
    index = torch.arange(width, device="cpu") % d
    counts = 1 + (width - 1 - old) // d

    def split(weights):
        common = weights * (1 - spread) / counts
        expanded = common.index_select(-1, index)
        if spread:
            draw = torch.rand(weights.shape, device="cpu", dtype=torch.float64, generator=generator)
            chosen = old + d * (draw * counts).long()
            expanded.scatter_(-1, chosen, weights - (counts - 1) * common)
        return expanded

    row = torch.cat((index, index + d))  # Keep candidate and update rows paired.
    mix = net.mix.weight.detach().cpu().index_select(0, row)
    blocks = mix[:, : 3 * d].reshape(2 * width, 3, d)
    state = {
        "mix.weight": torch.cat((split(blocks).flatten(1), mix[:, 3 * d :]), dim=1),
        "mix.bias": net.mix.bias.detach().cpu().index_select(0, row),
        "read.weight": split(net.read.weight.detach().cpu()),  # Includes separate memory logits.
        "read.bias": net.read.bias.detach().cpu().clone(),
    }
    with torch.device("meta"):
        wide = Loop(width, attention=net.attention, change=net.change, time_feature=net.time_feature)
    wide.load_state_dict(state, assign=True)
    for param, original in zip(wide.parameters(), net.parameters(), strict=True):
        param.requires_grad_(original.requires_grad)
    return wide.to(net.mix.weight.device).train(net.training)


def widen_checkpoint(initial, destination, width, *, seed=0, spread=0.5):
    """Save a fresh step-zero initial file with provenance for local_study.run."""
    from . import policy, train
    from .config import Recipe

    initial, destination = Path(initial), Path(destination)
    if destination.suffix != ".npz" or destination.exists() or destination.with_suffix(".part").exists():
        raise ValueError("Choose a fresh .npz destination")
    snapshot = initial.read_bytes()
    weights, meta = policy.load(BytesIO(snapshot))
    recipe = Recipe(**meta["recipe"])
    with torch.device("meta"):
        net = Loop(weights.width, attention=weights.attention, change=weights.change, time_feature=weights.time_feature)
    names = ("mix.weight", "mix.bias", "read.weight", "read.bias")
    state = {k: torch.from_numpy(a.copy()) for k, a in zip(names, weights.arrays, strict=True)}
    net.load_state_dict(state, assign=True)
    wide = widen(net, width, seed=seed, spread=spread)
    source = {
        "sha256": hashlib.sha256(snapshot).hexdigest(),
        "seed": recipe.seed,
        "step": meta["step"],
        "widen": {"from": recipe.width, "to": width, "seed": seed, "spread": spread},
    }
    train.save(destination, wide, replace(recipe, width=width), 0, [], source)
    return destination
