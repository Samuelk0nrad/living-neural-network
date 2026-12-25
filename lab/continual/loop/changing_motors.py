"""Change motor effects or rewarded locations without signalling the event."""

from dataclasses import replace

CASES = ("rewire", "flips", "both_changes", "quiet")
OFFSETS = ("fixed_offset", "new_offset")
ALL = (*CASES, *OFFSETS)
# Demonstration continuations have separate schedules and files.
MIXED = ("both_one", "both_long_one")
PILOT = ("both_long", *MIXED)
SHIFT = 0.25
CHANCE = 0.60
SEED = 919_000_000
MASK_SEED = 923_000_000
FULL = 0.5
BASE = 1_290_000
STRIDE = 100_000
REWIRE = 0.15
FLIP = 0.255
START = 0.25
SPAN = 0.45


def setting(case):
    """Portable training metadata, also read in the NumPy-only environment."""
    if case in PILOT:
        data = {**setting("both_changes"), "case": case, "version": 7}
        if case in ("both_long", "both_long_one"):
            data.update(
                ordinary_windows=4,
                ordinary_offsets="60% eligible per life, one independent interior change per eligible window",
            )
        if case in MIXED:
            data.update(
                version=8,
                scope_seed=MASK_SEED,
                all_motors_probability=FULL,
                motor_scope="all or one uniformly sampled motor at every rig and ordinary reversal",
                rig_effect="reverse selected signs on continuing windows, keep raw queue and lag",
            )
        return data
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


def _scope(env, cfg, j):
    """Choose the affected wires without consuming a draw from the event stream."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(MASK_SEED + STRIDE * (cfg.stream - BASE) + j)
    motors = env.u.shape[1]
    all_motors = torch.rand(cfg.batch, 1, generator=g, device="cpu") < FULL
    one = torch.randint(motors, (cfg.batch, 1), generator=g, device="cpu")
    return all_motors | (one == torch.arange(motors, device="cpu"))


def modify(env, cfg, case, j, *, rig: bool):
    """Apply one window's change in place. Return the recipe for this window only."""
    mixed = case in MIXED
    if case in PILOT:
        case = "both_changes"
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
        event = uniform() < REWIRE
        if mixed:
            event = event & _scope(env, cfg, j)
        env.flip = torch.where(event, -env.flip, env.flip)
    else:
        extra = (uniform() < FLIP) & (env.change < 0)
        when = ((START + SPAN * uniform()) * cfg.steps).floor()
        env.change = torch.where(extra, when, env.change)
        env.consequence = torch.where(extra, 0.0, env.consequence)
        if mixed:
            # Original events keep their impulse. The scope applies equally
            # to those events and to the new, impulse-free reversals.
            env.reversal_mask = _scope(env, cfg, j)
    return cfg
