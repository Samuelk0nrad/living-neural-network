"""Spend the existing simulator budget on fewer prefixes and more alternatives per prefix."""

import hashlib

import numpy as np

from .. import latency_training
from ..attention import scale_data, streams
from ..data import LENGTH, SHAPES
from ..rank_training import STRIDE
from ..worlds import FAMILIES, Batch

FORKS = LENGTH // STRIDE
WIDTH = 21
METHODS = ("zero", "pairs", "soft", "regret", "effects")
TEMPERATURE = 0.03
BLOCKS = 8
PAIR_BATCH = 130
MENU_BATCH = 12
BRANCHES = 2 * PAIR_BATCH + WIDTH * MENU_BATCH
COMMANDS = LENGTH + 3 * 3 + (3 * (WIDTH - 1) * 2) // 8
ALLOCATIONS = {"standard": (WIDTH, 3), "seven": (7, 10), "expanded": (WIDTH, 10)}


def positions(seed, layout, n, *, expanded=False):
    """0 skips a fork, 1 records a pair, 2 records that pair and a full menu.

    Every trajectory has three pairs. Expanded coverage gives every visit
    a menu and every fourth visit a second one (code 3). The eight times
    receive identical counts within each family and delay.
    """
    delays = latency_training.delays(seed, layout, n, "ends")
    rng = np.random.default_rng([seed, 8101, layout])
    chosen = np.zeros((n, FORKS), dtype=np.int8)
    for family in np.split(np.arange(n), len(FAMILIES)):
        for delay in (0, 2):
            rows = family[delays[family] == delay]
            if len(rows) % (8 * FORKS):
                raise ValueError("Use complete blocks of 64 lives per family and delay")
            groups = rng.permutation(rows).reshape(FORKS, -1)
            times = np.arange(FORKS)
            # In each column rotate the eight fork times by two distinct offsets.
            # The unshifted time is available for the extra menu.
            chosen[groups, times[:, None]] = 1
            for col, ids in enumerate(groups.T):
                second, third = rng.choice(np.arange(1, FORKS), size=2, replace=False)
                chosen[ids, (times + second) % FORKS] = 3 if expanded and col % 4 == 0 else 1
                chosen[ids, (times + third) % FORKS] = 1
            count = groups.shape[1] if expanded else 3 * groups.shape[1] // 8
            chosen[groups[:, :count], times[:, None]] = 2
    return chosen


def proposals(seed, layout, n, *, stream=8102):
    """Draw the odd-decision live distribution independently of the trajectory and goal."""
    motors = SHAPES[layout][1]
    rng = np.random.default_rng([seed, stream, layout])
    vectors = rng.uniform(-1, 1, (n, WIDTH // 2, motors))
    vectors *= np.abs(vectors).max(axis=-1, keepdims=True)
    return np.concatenate((np.zeros((n, 1, motors)), vectors, -vectors), axis=1)


def _paths(seed, layout, chosen, menu):
    """Collect both future readings for each labeled action without modifying the live path."""
    n, slots, width, motors = menu.shape
    delays = latency_training.delays(seed, layout, n, "ends")
    sensors = SHAPES[layout][0]
    end = 1 + LENGTH + FORKS * 4
    raw = np.zeros((n, end + slots * 2 * (width - 1), sensors))
    outcomes = raw[:, end:].reshape(n, slots, width - 1, 2, sensors)
    actions = np.empty((n, LENGTH, motors))
    for slot, ids in enumerate(np.split(np.arange(n), len(FAMILIES))):
        rng = np.random.default_rng([seed, 30, layout, slot])
        body = Batch(
            rng, len(ids), family=FAMILIES[slot], sensors=sensors, motors=motors, ticks=4, delay_ticks=delays[ids]
        )
        commands = rng.uniform(-1, 1, (LENGTH, len(ids), motors))
        actions[ids] = commands.swapaxes(0, 1)
        raw[ids, 0] = body.observation
        for t, action in enumerate(commands):
            fork = (t + 1) % STRIDE == 0
            if fork:
                f = t // STRIDE
                j = 1 + LENGTH + 4 * f
                rows = np.flatnonzero(chosen[ids, f])
                extra = np.flatnonzero(chosen[ids, f] >= 2)
                slot_index = chosen[ids[extra], f] - 2
                # Reuse the zero endpoints for both the pair and the menu.
                commands_at_fork = menu[ids[extra], slot_index, 1:].reshape(-1, motors)
                requests = np.concatenate((np.zeros((len(rows), motors)), commands_at_fork))
                branch = body.fork(np.concatenate((rows, np.repeat(extra, width - 1))))
                for step in (0, 1):
                    branch.step(requests)
                    raw[ids[rows], j + 2 + step] = branch.observation[: len(rows)]
                    outcomes[ids[extra], slot_index, :, step] = branch.observation[len(rows) :].reshape(
                        len(extra), width - 1, sensors
                    )
            body.step(action)
            raw[ids, t + 1] = body.observation
            if fork:
                # The first endpoint of the held command is the factual observation.
                held = body.fork(rows)
                held.step(action[rows])
                raw[ids[rows], j] = body.observation[rows]
                raw[ids[rows], j + 1] = held.observation
    return raw, actions


def block(seed, layout, n=scale_data.EPISODES, *, allocation="standard"):
    """Both groups use the same eight-step prefixes and delta/reward target format."""
    width, count = ALLOCATIONS[allocation]
    expanded = count == 10
    chosen = positions(seed, layout, n, expanded=expanded)
    menu = proposals(seed, layout, n)[:, None]
    if expanded:
        menu = np.concatenate((menu, proposals(seed, layout, n, stream=8104)[:, None]), axis=1)
    if width != WIDTH:
        # Retain exactly the first three directions and their three opposites.
        directions = np.arange(1, width // 2 + 1)
        menu = menu[:, :, np.r_[0, directions, directions + WIDTH // 2]]
    raw, actions = _paths(seed, layout, chosen, menu)
    readings, rewards = streams.label(seed, raw, actions, independent=False)
    sensors = readings.shape[-1]
    end = 1 + LENGTH + FORKS * 4
    rows = np.flatnonzero(chosen)
    paired = streams.pack(
        (
            readings[:, : LENGTH + 1],
            actions,
            readings[:, LENGTH + 1 : end].reshape(n, FORKS, 4, sensors),
            rewards[:, : end - 1],
        ),
        8,
        rows=rows,
    )
    selected = np.flatnonzero(chosen.ravel()[rows] >= 2)
    ids = rows[selected] // FORKS
    slots = chosen.ravel()[rows[selected]] - 2
    histories = paired[0][selected]
    current = histories[:, -1, actions.shape[-1] : actions.shape[-1] + sensors]
    future = readings[:, end:].reshape(n, menu.shape[1], width - 1, 2, sensors)[ids, slots]
    target = np.empty((len(ids), width, 2, sensors + 1))
    target[:, 0] = paired[2][selected, 1]
    target[:, 1:, 0, :-1] = future[:, :, 0] - current[:, None]
    target[:, 1:, 1, :-1] = future[:, :, 1] - future[:, :, 0]
    target[:, 1:, :, -1] = rewards[:, end - 1 :].reshape(n, menu.shape[1], width - 1, 2)[ids, slots]
    return *paired, histories, menu[ids, slots], target


def dataset(init, layout, *, allocation="standard"):
    parts = [block(scale_data.block_seed(init, b), layout, allocation=allocation) for b in range(BLOCKS)]
    return tuple(np.concatenate(arrays) for arrays in zip(*parts, strict=True))


def prepare(init, *, allocation="standard"):
    """Generate each set once, then identify the inputs before casting to GPU precision."""
    groups = [dataset(init, layout, allocation=allocation) for layout in range(len(SHAPES))]
    digest = hashlib.sha256()
    for group in groups:
        for array in group:
            digest.update(np.ascontiguousarray(array))
    return groups, digest.hexdigest()


def _draws(init, layout, stream, total, batch, steps):
    """Draw consecutive shuffled passes, using every example once before repeating it."""
    rng = np.random.default_rng([init, 8103, layout, stream])
    size = batch * steps
    order = np.concatenate([rng.permutation(total) for _ in range((size + total - 1) // total)])
    return order[:size].reshape(steps, batch)


def schedule(init, *, allocation="standard"):
    """Match the original layout sequence, drawing paired and menu rows independently."""
    order = [layout for layout, _ in scale_data.schedule(init, BLOCKS, 8, 256)]
    pairs = np.empty((len(order), PAIR_BATCH), dtype=np.int64)
    width, count = ALLOCATIONS[allocation]
    batch = MENU_BATCH * WIDTH // width
    menus = np.empty((len(order), batch), dtype=np.int64)
    visits = BLOCKS * scale_data.EPISODES
    for layout in range(len(SHAPES)):
        rows = np.flatnonzero(np.asarray(order) == layout)
        pairs[rows] = _draws(init, layout, 0, visits * 3, PAIR_BATCH, len(rows))
        menus[rows] = _draws(init, layout, 1, visits * count // 8, batch, len(rows))
    return order, pairs, menus
