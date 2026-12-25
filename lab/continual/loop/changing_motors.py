"""Change motor effects or rewarded locations without signalling the event."""

from dataclasses import replace

CASES = ("rewire", "flips", "both_changes", "quiet")
OFFSETS = ("fixed_offset", "new_offset")
ALL = (*CASES, *OFFSETS)
SHIFT = 0.25
CHANCE = 0.60
SEED = 919_000_000
BASE = 1_290_000
STRIDE = 100_000
REWIRE = 0.15
FLIP = 0.255
START = 0.25
SPAN = 0.45


def setting(case):
    """Portable training metadata, also read in the NumPy-only environment."""
    if case in OFFSETS:
        return {
            "version": 6,
            "case": case,
            "windows": 4,
            "base": "lag",
            "seed": SEED,
            "stream_base": BASE,
            "stride": STRIDE,
            "offset_probability": CHANCE,
            "relative_half_extent": SHIFT,
            "independent_redraw": case == "new_offset",
            "offset_schedule": "one uniform interior boundary per selected life",
        }
    if case not in CASES:
        raise ValueError("Unknown motor change schedule")
    return {
        "version": 6,
        "case": case,
        "windows": 4,
        "base": "lag",
        "seed": SEED,
        "stream_base": BASE,
        "stride": STRIDE,
        "rig_boundary_probability": REWIRE if case in ("rewire", "both_changes") else 0.0,
        "rig_effect": "reverse both signs on continuing windows, keep raw queue and lag",
        "ordinary_probability_if_unchanged": FLIP if case in ("flips", "both_changes") else 0.0,
        "ordinary_start": START,
        "ordinary_span": SPAN,
        "ordinary_effect": "preserve existing events, no impulse for new reversals",
        "rig_auxiliary": 0.0 if case == "quiet" else None,
    }


def modify(env, cfg, case, j, *, rig: bool):
    """Apply one window's change in place. Return the recipe for this window only."""
    if case not in ALL or cfg.stream < BASE or j < 0:
        raise ValueError("Invalid motor change window")
    if case == "quiet":
        return replace(cfg, auxiliary=0.0) if rig else cfg
    if case in OFFSETS and not rig:
        return cfg
    if case in CASES and ((rig and (case == "flips" or j % 4 == 0)) or (not rig and case == "rewire")):
        return cfg

    import torch

    # Reconstruct a group's same latent task on each window. Rig.window()
    # reserves the original exogenous draws, including the visible target.
    index = j - j % 4 if case in OFFSETS else j
    generator = torch.Generator(device="cpu").manual_seed(SEED + STRIDE * (cfg.stream - BASE) + index)

    def uniform():
        return torch.rand(cfg.batch, 1, generator=generator, device="cpu")

    if case in OFFSETS:
        selected = uniform() < CHANCE
        boundary = torch.randint(1, 4, (cfg.batch, 1), generator=generator, device="cpu")
        before, after = torch.rand((2, cfg.batch, 2), generator=generator, device="cpu").unbind()
        offset = torch.where(boundary <= j % 4, after, before) if case == "new_offset" else before
        env.reward_offset = torch.where(selected, (2 * offset - 1) * SHIFT * env.region, 0.0)
    elif rig:
        # A later reversal can undo an earlier one, even with a command in flight.
        env.flip = torch.where(uniform() < REWIRE, -env.flip, env.flip)
    else:
        extra = (uniform() < FLIP) & (env.change < 0)
        when = ((START + SPAN * uniform()) * cfg.steps).floor()
        env.change = torch.where(extra, when, env.change)
        env.consequence = torch.where(extra, 0.0, env.consequence)
    return cfg
