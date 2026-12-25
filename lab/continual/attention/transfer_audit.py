"""Probe the same real command choices on the seven development bodies, with offline readout swaps."""

from copy import deepcopy

import numpy as np

from .. import command_interval, goals, proposal_sampling, screen, timing_check
from ..context import ContextAgent
from ..core import advance
from . import command_audit as audit
from .reached import DRIVERS, TAIL

CHECKS = (9, 32, 128, 223)
PRIMARY = (32, 128)
STEPS = 250
TICKS = 4
PROXIES = 4
SHARED = (
    "motion_null_mse",
    "reward_null_mse",
    "random_regret",
    "zero_regret",
    "proxy_random",
    "flat",
    "recent_failure",
    "branch_failure",
    "eligible",
)
METRICS = (
    "motion_mse",
    "reward_mse",
    "rank",
    "menu_regret",
    "cross",
    "endpoint",
    "endpoint_rank",
    "proxy",
    "first",
    "held",
    "replan2",
    "replan10",
    "failure10",
    "eligible_regret",
)


def proxy_targets(name, seed, sensors):
    """Four fixed goals on arbitrary visible wire pairs. Never passed to a controller."""
    rng = np.random.default_rng([seed, 7065, screen.BODIES.index(name)])
    wires = np.stack([rng.choice(sensors, 2, replace=False) for _ in range(PROXIES)])
    return wires, rng.uniform(-0.55, 0.55, (PROXIES, 2))


def proxy_values(readings, targets):
    wires, goal = targets
    return goals._score(readings[..., wires], goal).mean(axis=1)


def _restore(net, seen, actions):
    """Reconstruct only the observer's real history up to the query, with its normal padding."""
    observer = ContextAgent(net, "frozen", 0)
    observer.connect(seen.shape[1], actions.shape[1])
    start = max(0, len(actions) - max(net.history, net.reward_window))
    for j in range(start, len(actions)):
        observer.observe(actions[j], seen[j + 1] - seen[j], before=seen[j])
    return observer


def forecast(observer, before, menu, *, adjustment=None):
    """Return both forecast endpoints and the unchanged adjustment fitted before branching."""
    model = observer.model
    valid = observer.memory[-model.history :, -1]
    if adjustment is None:
        adjustment = model.adjust(observer.memory[-model.reward_window :], observer.past)
    first = model.dynamics.predict(observer.past, menu, valid=valid)
    second = model.dynamics.predict(advance(observer.past, menu, first), menu, valid=np.append(valid[1:], 1.0))
    origin = before[:-1] + first
    return np.stack((origin, origin + second), axis=1), adjustment


def score(net, adjustment, readings):
    return np.column_stack([net.score(readings[:, t], adjustment) for t in (0, 1)])


def branches(body, menu):
    """Apply both 80 ms commands on intact copies, retaining delayed requests and hidden random streams."""
    x = np.empty((len(menu), 2, len(body.observation)))
    r = np.empty((len(menu), 2))
    failures = np.empty(len(menu), dtype=int)
    for j, action in enumerate(menu):
        trial = deepcopy(body)
        for t in (0, 1):
            r[j, t] = trial.step(action, ticks=TICKS)
            x[j, t] = trial.observation
        failures[j] = trial.crashes - body.crashes
    return x, r, failures


def continuation(body, original, before, chosen, menus):
    """Release a single initial command to a common controller, using each branch's actual feedback."""
    trial, agent = deepcopy(body), deepcopy(original)
    rewards = np.empty(TAIL)
    for t in range(TAIL):
        action = chosen if t == 0 else agent.choose(before, menus[t], horizon=2)
        rewards[t] = trial.step(action, ticks=TICKS)
        after = np.append(trial.observation, rewards[t])
        agent.observe(action, after - before, before=before)
        before = after
    return rewards, trial.crashes - body.crashes


def probe(models, owner, body, seen, actions, menus, targets, recent_failure, actual_command):
    """Make all live predictions before obtaining any future measurement."""
    before, menu = seen[-1], menus[0]
    forecasts = {}
    for name in DRIVERS:
        predicted, adjustment = forecast(_restore(models[name], seen, actions), before, menu)
        values = score(models[name], adjustment, predicted)
        forecasts[name] = predicted, adjustment, values, int(values.mean(1).argmax())
    driver = forecasts[owner][-1]
    if not np.array_equal(menu[driver], actual_command):
        raise ValueError("Restored forecast and actual command disagree")

    measured, rewards, failures = branches(body, menu)
    native = rewards.mean(1)
    regret = native.max() - native
    flat = np.ptp(native) == 0
    eligible = not (flat or recent_failure or failures.any())
    proxy = proxy_values(measured, targets)
    proxy_regret = proxy.max(0) - proxy
    original = _restore(models["original"], seen, actions)
    tails = {}
    rows = []
    for i, name in enumerate(DRIVERS):
        predicted, adjustment, values, chosen = forecasts[name]
        if chosen not in tails:
            tails[chosen] = continuation(body, original, before, menu[chosen], menus)
        tail, failures10 = tails[chosen]
        if tail[0] != rewards[chosen, 0]:
            raise ValueError("First branch outcome changed during replanning")
        # A cross score uses this observer's movement and its partner's readout.
        partner = DRIVERS[i ^ 1]
        cross = score(models[partner], forecasts[partner][1], predicted)
        endpoint = score(models[name], adjustment, measured)
        true_delta = measured - before[:-1]
        metrics = audit.metrics(predicted - before[:-1], values, true_delta, rewards)
        direct = audit.metrics(true_delta, endpoint, true_delta, rewards)
        proxy_choice = proxy_values(predicted, targets).argmax(0)
        metrics.update(
            cross=regret[cross.mean(1).argmax()],
            endpoint=direct["menu_regret"],
            endpoint_rank=direct["rank"],
            proxy=proxy_regret[proxy_choice, np.arange(PROXIES)].mean(),
            first=tail[0],
            held=native[chosen],
            replan2=tail[:2].mean(),
            replan10=tail.mean(),
            failure10=float(failures10 > 0),
            eligible_regret=regret[chosen] if eligible else 0.0,
        )
        rows.append([metrics[k] for k in METRICS])
    metrics.update(
        proxy_random=proxy_regret.mean(),
        flat=float(flat),
        recent_failure=float(recent_failure),
        branch_failure=float(failures.any()),
        eligible=float(eligible),
    )
    return [metrics[k] for k in SHARED], rows, measured[driver, 0], rewards[driver, 0]


def visit(models, owner, name, seed, delay, *, inspect=probe, checks=CHECKS, factory=screen.body):
    """Run the unchanged driver for 20 s, recording only offline comparisons at the declared forks."""
    if delay not in audit.DELAYS:
        raise ValueError("Unexpected motor timing")
    body = factory(name, seed)
    if delay:
        body = timing_check.Delay(body)
    agent = ContextAgent(models[owner], "frozen", seed)
    seen = np.empty((STEPS + 1, len(body.observation) + 1))
    seen[0] = np.append(body.observation, 0.0)
    actions = np.empty((STEPS, body.motors))
    crashes = np.zeros(STEPS + 1, dtype=int)
    agent.connect(seen.shape[1], body.motors)
    targets = proxy_targets(name, seed, seen.shape[1] - 1) if name in screen.BODIES else None
    menus = [
        proposal_sampling.transform(m, "radius-square")
        for m in command_interval.proposals(seed, body.motors, TICKS, "budget")
    ]
    cells = []
    for t, menu in enumerate(menus):
        actions[t] = agent.choose(seen[t], menu, horizon=2)
        if t in checks:
            shared, observed, x, r = inspect(
                models,
                owner,
                body,
                seen[: t + 1],
                actions[:t],
                menus[t : t + TAIL],
                targets,
                crashes[t] > crashes[max(0, t - 32)],
                actions[t],
            )
            cells.append([shared, observed])
        reward = body.step(actions[t], ticks=TICKS)
        seen[t + 1] = np.append(body.observation, reward)
        if t in checks and (r != reward or not np.array_equal(x, seen[t + 1, :-1])):
            raise ValueError("The audit altered an actual outcome")
        agent.observe(actions[t], seen[t + 1] - seen[t], before=seen[t])
        crashes[t + 1] = body.crashes
    rewards = seen[1:, -1]
    ticks = np.repeat(rewards, TICKS)
    stats = {
        "body": name,
        "seed": seed,
        "mean": float(rewards.mean()),
        "early": float(ticks[: command_interval.DURATION // 4].mean()),
        "late": float(ticks[command_interval.DURATION // 2 :].mean()),
        "crashes": int(crashes[-1]),
        "decisions": len(menus),
        "proposals": sum(map(len, menus)),
    }
    return stats, [float(rewards[:128].mean()), int(crashes[128])], cells
