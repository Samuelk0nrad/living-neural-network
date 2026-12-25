"""Change one generator assumption at a time on identical held-out random mechanisms."""

import argparse
from copy import copy
from pathlib import Path

import numpy as np
import torch

from .policy import Stream, load
from .practice import Practice

EFFECTS = {
    "reference": (),
    "show-velocity": ("view",),
    "velocity-units": ("velocity_scale",),
    "offset-units": ("zoom",),
    "visible-rate": ("view", "velocity_scale", "zoom"),
    "instant-score": ("sample",),
    "full-actuation": ("loss_axis",),
    "fixed-heading": ("twist",),
    "no-curvature": ("turn",),
    "unsaturated": ("curve",),
    "unit-feedback": ("report",),
    "constant-radius": ("scale",),
    "broad-score": ("curve", "report", "scale"),
    "simple": ("view", "velocity_scale", "zoom", "sample", "loss_axis", "twist", "curve", "report"),
}


def edit(original, keys):
    clone = copy(original)
    for k in keys:
        v = getattr(clone, k)
        if k == "view":
            v = torch.arange(2)[None].expand_as(v)
        elif k in {"curve", "turn", "twist"}:
            v = torch.zeros_like(v)
        else:
            v = torch.full_like(v, {"scale": 0.6, "velocity_scale": 3.0}.get(k, 1.0))
        setattr(clone, k, v)
    return clone


def play(net, env, *, depth=1):
    state = env.start()
    stream = Stream(net, env.sensors, env.u.shape[-1], range(env.batch))
    rewards = []
    reward = np.zeros(env.batch)
    for t, noise in enumerate(env.noise):
        cmd = stream.step(env.observe(state).numpy(), reward, noise=noise.numpy(), depth=depth)
        state, result = env.step(state, torch.from_numpy(cmd), t)
        reward = result[:, 0].numpy()
        # Use the same physical ruler even if the feedback law changes.
        # Positive numbers are better. This is negative endpoint distance.
        rewards.append(-torch.linalg.vector_norm(state[0] - state[4], dim=1).numpy())
    x = np.array(rewards)
    return np.stack((x.mean(0), x[:12].mean(0), x[-12:].mean(0)), 1)


def diagnose(path, size, steps, seed):
    net, _ = load(path)
    torch.manual_seed(seed)
    template = Practice(size, steps, 4, 2, "cpu", variety=2)
    return np.stack([play(net, edit(template, keys)) for keys in EFFECTS.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=380000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(tuple(EFFECTS))
    values = []
    for path in args.paths:
        vals = diagnose(path, args.size, args.steps, args.seed)
        print(path, vals[..., 0].mean(1).round(4))
        values.append(vals)
    if args.out:
        np.savez_compressed(args.out, values=values, paths=list(map(str, args.paths)), cases=list(EFFECTS))


if __name__ == "__main__":
    main()
