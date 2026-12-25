"""Private, re-closed interventions on a single issued command. Evaluation only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .. import motion_check
from . import archive, cohort, confidence, exercises, policy, streaming
from .compute import move
from .config import BETWEEN, EFFECTS, FULL_RATE, INTERVENTIONS
from .rhythm import Rhythm

MODELS = ("w3072", "bm3072", "bn3072", "bo3072", "bp3072", "bu3072", "bv3072", "bw3072")
STARTS = tuple(range(322000, 322016))
TIMES = (40, 80, 120, 160)
ACTIONS = confidence.ALTERNATIVES + 1
SENSOR_FIELDS = ("error", "stationary", "estimated", "unchanged", "actual")


def follow(
    worlds, driver, delay, pending, command, *, withhold_feedback=False, substitute=None, capture=None, events=4
):
    """Replace only the first command, while matching the real motor queue and noise."""
    worlds, driver = deepcopy((worlds, driver))
    first = driver.agent.issue(command)
    rewards = []
    feedback = None
    if events < 2 or events % 2:
        raise ValueError("A continuation must cover whole pairs of commands")
    for cycle in range(events // 2):
        if feedback is not None:
            first = driver.start(
                np.stack([w.observation for w in worlds]), feedback, requests=np.ones(len(worlds), bool)
            )
        early = move(worlds, pending if delay else first, 2)
        observation = np.stack([w.observation for w in worlds])
        seen = early
        if cycle == 0:
            if capture is not None:
                capture.append(observation.copy())
            if withhold_feedback:
                # Withhold the first feedback in all three test arms. The
                # next real reading will refer to this substituted packet.
                seen = driver.agent.r.copy()
            if substitute is not None:
                observation = substitute
        second = driver.middle(observation, seen)
        late = move(worlds, first if delay else second, 2)
        _, feedback = driver.complete(late)
        pending = second
        rewards.extend((early, late))
    return np.stack(rewards, 1)


def audit(net, body, seeds, delay, *, length=250, checks=confidence.CHECKS, readers=(), sensor_test=False, events=4):
    if (
        delay not in archive.DELAYS
        or not checks
        or tuple(sorted(set(checks))) != tuple(checks)
        or events < 2
        or events % 2
        or (sensor_test and events != 4)
        or checks[-1] + events // 2 > length
        or checks[0] < 0
    ):
        raise ValueError("Check horizons, delay and end of visit")
    worlds = [motion_check.body(body, s) for s in seeds]
    driver = Rhythm(net, len(worlds[0].observation), worlds[0].motors, seeds)
    peers = [Rhythm(other, len(worlds[0].observation), worlds[0].motors, seeds) for other in readers]
    common, sensitivity, common_sensor = [], [], []
    rng = [np.random.default_rng([s, 120433]) for s in seeds]
    pending = np.zeros_like(driver.agent.u)
    feedback = np.zeros(len(seeds))
    trace, beliefs, queries, branches = [], [], [], []
    for t in range(length):
        x = np.stack([w.observation for w in worlds])
        first = driver.start(x, feedback, requests=np.ones(len(seeds), bool))
        for peer in peers:
            peer.start(x, feedback, requests=np.ones(len(seeds), bool))
            peer.agent.issue(first)
        if t in checks:
            # Commit every prediction from the unmodified acting history first.
            a = driver.agent
            others = np.stack(
                [g.uniform(-1.0, 1.0, (ACTIONS - 1, w.motors)) for g, w in zip(rng, worlds, strict=True)], 1
            )
            commands = np.concatenate((first[None], others.astype(np.float32)))
            forecasts = [a.forecast(u) for u in commands]
            beliefs.append(np.stack((driver.win, driver.predicted - a.r, a.r, forecasts[0][2]), -1))
            queries.append(np.stack([value - a.r for _, value, _ in forecasts], 1))
            if peers:
                # All models assess the exact same candidate actions on
                # the same W history. W alone controls the continuations.
                all_queries = [[p.agent.forecast(u) for u in commands] for p in peers]
                common.append(np.stack([np.stack([f[1] - a.r for f in queries], 1) for queries in all_queries]))
            branches.append(np.stack([follow(worlds, driver, delay, pending, u, events=events) for u in commands], 1))
            if sensor_test:
                old = a.x.copy()
                guess = old + forecasts[0][0]
                actual = []

                def intervention(value, queued=pending, command=first, measurements=actual):
                    return follow(
                        worlds,
                        driver,
                        delay,
                        queued,
                        command,
                        substitute=value,
                        withhold_feedback=True,
                        capture=measurements if value is None else None,
                    )

                tests = [intervention(value) for value in (guess, old, None)]
                # The first command is identical. With motor lag even the
                # next reward is fixed before a different action takes effect.
                same = 1 + int(delay > 0)
                if any(not np.array_equal(v[:, :same], branches[-1][:, 0, :same]) for v in tests):
                    raise ValueError("The substituted packet changed an earlier physical outcome")
                sensitivity.append(
                    np.column_stack(
                        (abs(guess - actual[0]).mean(-1), abs(old - actual[0]).mean(-1), *(v.mean(1) for v in tests))
                    )
                )
                if peers:
                    estimates = [old + v[0][0] for v in all_queries]
                    common_sensor.append(
                        np.stack(
                            [np.stack((abs(g - actual[0]).mean(-1), intervention(g).mean(1)), -1) for g in estimates]
                        )
                    )
        early = move(worlds, pending if delay else first, 2)
        observation = np.stack([w.observation for w in worlds])
        second = driver.middle(observation, early)
        for peer in peers:
            peer.middle(observation, early)
            peer.agent.issue(second)
        late = move(worlds, first if delay else second, 2)
        _, feedback = driver.complete(late)
        for peer in peers:
            peer.complete(late)
        pending = second
        trace.extend((early, late))
    rewards = np.stack(trace, 1)
    interventions = np.stack(branches, 1)
    actual = np.stack([rewards[:, 2 * i : 2 * i + events] for i in checks], 1)
    if not np.array_equal(interventions[:, :, 0], actual):
        raise ValueError("The controller did not reproduce its own future")
    values = (
        rewards.mean(1),
        np.array([w.crashes for w in worlds]),
        np.stack(beliefs, 1),
        np.stack(queries, 1),
        interventions,
    )
    if sensor_test:
        values = (*values, np.stack(sensitivity, 1))
    if peers:
        values = (*values, np.stack(common, 2))
        if sensor_test:
            values = (*values, np.stack(common_sensor, 2))
    return values


@dataclass(frozen=True)
class Survey:
    """A fixed actor first, followed by readers whose own visits are measured as well."""

    names: tuple
    paths: tuple
    seeds: tuple
    clocks: tuple

    def metadata(self):
        clocks = tuple(policy.load(path)[1]["recipe"]["clock"] for path in self.paths)
        if (
            len(self.paths) != len(self.names)
            or not self.names
            or len(set(self.names)) != len(self.names)
            or not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or clocks != self.clocks
        ):
            raise ValueError("Wrong action probes, feedback references or horizons")
        return {
            "models": self.names,
            "sources": [archive.digest(p) for p in self.paths],
            "bodies": streaming.MAIN,
            "delays": archive.DELAYS,
            "seeds": self.seeds,
            "checks": confidence.CHECKS,
            "clocks": clocks,
            "fields": ("win", "point", "previous", "absolute_error"),
            "sensor_fields": SENSOR_FIELDS,
            "common_sensor_fields": ("error", "estimated"),
        }

    def readers(self):
        return {name: policy.load(path)[0] for name, path in zip(self.names, self.paths, strict=True)}


def schedule(clock, seed=1200, stream=1720):
    """Matched 160 and 40 ms training schedules. Shared by the derivative and interaction tests."""
    if clock not in FULL_RATE:
        raise ValueError("Expected a matched full-rate training objective")
    return replace(
        cohort.recipe("stream", seed),
        clock=clock,
        stream=stream,
        lr=0.0004,
        batch=48,
        layouts="4x2,2x2,5x1,6x3,8x2,4x2,3x3,2x2",
        availability=1.0,
        cost=0.0,
        auxiliary=0.0 if BETWEEN.get(clock, clock) == "motor_only" else 0.065,
    )


def pilots(root, names=MODELS, starts=STARTS, clocks=("online", *EFFECTS)):
    parent = archive.digest(exercises.checkpoint(names[0], root))
    for k, clock in zip(names, clocks, strict=True):
        net, info = exercises.model(k, root)
        if clock in FULL_RATE and (
            info["recipe"] != asdict(schedule(clock))
            or info["step"] != 3072
            or net.count != 101640
            or info.get("source") != {"sha256": parent, "step": 3072, "seed": 1200}
        ):
            raise ValueError("Action pilot has a different schedule or predecessor")
    return Survey(names, tuple(exercises.checkpoint(k, root) for k in names), starts, clocks)


def validate(data, survey):
    expected = survey.metadata()
    lead = (len(survey.names), len(streaming.MAIN), len(archive.DELAYS), len(survey.seeds))
    query = lead + (len(confidence.CHECKS),)
    shapes = {
        "control": lead,
        "failures": lead,
        "belief": (*query, 4),
        "forecast": (*query, ACTIONS),
        "common": (*query, ACTIONS),
        "trace": (*query, ACTIONS, 4),
        "sensor": (*query, len(SENSOR_FIELDS)),
        "common_sensor": (*query, 2),
    }
    if (
        set(data) != set(expected) | set(shapes)
        or any(not np.array_equal(data[k], v) for k, v in expected.items())
        or any(data[k].shape != shape or not np.isfinite(data[k]).all() for k, shape in shapes.items())
        or (data["failures"] < 0).any()
        or (data["failures"] % 1).any()
        or np.max(abs(data["control"])) > 1.00001
        or np.max(abs(data["trace"])) > 1.00001
        or ((data["belief"][..., 0] < 0) | (data["belief"][..., 0] > 1)).any()
        or (data["belief"][..., 3] < 0).any()
        or (data["sensor"][..., :2] < 0).any()
        or np.max(abs(data["sensor"][..., 2:])) > 1.00001
        or not np.array_equal(data["forecast"][0], data["common"][0])
        or not np.array_equal(data["sensor"][0][..., [0, 2]], data["common_sensor"][0])
        or (data["common_sensor"][..., 0] < 0).any()
        or np.max(abs(data["common_sensor"][..., 1])) > 1.00001
        or not np.all(data["trace"][:, :, 1, ..., 0] == data["trace"][:, :, 1, ..., :1, 0])
    ):
        raise ValueError("Check the effects, beliefs and unavailable delayed consequences")


def measure(job):
    index, survey, body, delay = job
    net = policy.load(survey.paths[index])[0]
    readers = tuple(survey.readers().values()) if index == 0 else ()
    return audit(net, body, survey.seeds, delay, readers=readers, sensor_test=True)


def collect(survey, jobs):
    data = survey.metadata()
    tasks = list(product(range(len(survey.names)), [survey], streaming.MAIN, archive.DELAYS))
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(measure, tasks))
    arrays = map(np.stack, zip(*(r[:6] for r in rows), strict=True))
    for k, a in zip(("control", "failures", "belief", "forecast", "trace", "sensor"), arrays, strict=True):
        data[k] = a.reshape(len(survey.names), len(streaming.MAIN), 2, *a.shape[1:])
    common = np.stack([r[6] for r in rows if len(r) > 6], axis=1)
    data["common"] = common.reshape(data["forecast"].shape)
    data["common_sensor"] = np.stack([r[7] for r in rows if len(r) > 7], axis=1).reshape(
        *data["forecast"].shape[:-1], 2
    )
    validate(data, survey)
    return data


def choice(forecast, score):
    """Offline only. What would following the highest forecast cost on this one question?

    The first action is the direct motor output. Draw uniformly among
    predicted ties so a completely flat reader has no ordering advantage.
    No estimated or actual winner ever enters a later real decision.
    """
    a, b = np.asarray(forecast, float), np.asarray(score, float)
    if a.shape != b.shape or not a.size or a.shape[-1] < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Compare finite forecasts and consequences for the same commands")
    top = a == a.max(-1, keepdims=True)
    mass = top / top.sum(-1, keepdims=True)
    sent = b[..., 0]
    best = b.max(-1)
    chosen = (mass * b).sum(-1)
    # Separate finding a worthwhile challenger from knowing whether to
    # replace the issued command. Preserve uniform tie-breaking at each step.
    challengers = a[..., 1:] == a[..., 1:].max(-1, keepdims=True)
    relative = b - sent[..., None]
    improvements = np.maximum(0, relative)
    available = (improvements[..., 1:] * challengers).sum(-1) / challengers.sum(-1)
    accepted = (mass * improvements).sum(-1)
    cost = (mass * np.maximum(0, -relative)).sum(-1)
    return {
        "sent": float(sent.mean()),
        "gain": float((chosen - sent).mean()),
        "possible": float((best - sent).mean()),
        "missed": float((best - chosen).mean()),
        "over_uniform": float((chosen - b.mean(-1)).mean()),
        "predicted_gain": float((a.max(-1) - a[..., 0]).mean()),
        "kept": float(mass[..., 0].mean()),
        "wins": float((mass * (b > sent[..., None])).sum(-1).mean()),
        "losses": float((mass * (b < sent[..., None])).sum(-1).mean()),
        "accepted": float(accepted.mean()),
        "harm": float(cost.mean()),
        "overlooked": float((best - sent - available).mean()),
        "declined": float((available - accepted).mean()),
        "challengers": against_sent(a, b),
    }


def against_sent(forecast, score):
    """Only compare each alternative to the command the network actually sent.

    Zero gaps have zero weight. A forecast tie gets half credit. The
    always-keep baseline describes this exact set of comparisons, so it
    changes with the actor. No offline choices enter a live trajectory.
    """
    gap = score[..., 1:] - score[..., :1]
    predicted = 0.5 + 0.5 * np.sign(forecast[..., 1:] - forecast[..., :1])
    upside, downside = np.maximum(gap, 0), np.maximum(-gap, 0)
    up, down = upside.sum(), downside.sum()
    recognized = (upside * predicted).sum()
    avoided = (downside * (1 - predicted)).sum()
    return {
        "weighted": float((recognized + avoided) / (up + down)) if up + down else None,
        "keep": float(down / (up + down)) if up + down else None,
        "upside": float(recognized / up) if up else None,
        "downside": float(avoided / down) if down else None,
        "single_gain": float((gap * predicted).mean()),
        "single_possible": float(upside.mean()),
    }


def metrics(belief, forecast, score):
    """Report each leg on a common horizon. Axes are body, start, time, action."""
    if score.shape != forecast.shape or score.shape[:-1] != belief.shape[:-1] or score.ndim != 4 or score.shape[1] < 2:
        raise ValueError("Compare aligned questions from at least two starts")
    p = belief[..., 0]
    own = score[..., :1] - score[..., 1:]
    y = 0.5 + 0.5 * np.sign(own)
    freq = y.mean(-1)
    rates = freq.mean(-1)
    baseline = (rates.sum(1, keepdims=True) - rates) / (rates.shape[1] - 1)

    def demean(a):
        return a - a.mean(1, keepdims=True)

    def order(a, b):
        i, j = np.triu_indices(a.shape[-1], 1)
        gap = a[..., i] - a[..., j]
        sign = np.sign(gap)
        predicted = np.sign(b[..., i] - b[..., j])
        unequal = sign != 0
        correct = (0.5 + 0.5 * sign * predicted)[unequal]
        return {
            "count": int(unequal.sum()),
            "pairs": int(unequal.size),
            "small": int((unequal & (abs(gap) < 1.0e-5)).sum()),
            "weighted": float(np.average(correct, weights=abs(gap[unequal]))) if correct.size else None,
            "accuracy": float(correct.mean()) if correct.size else None,
        }

    effect = own.mean(-1)
    estimate = forecast[..., 0] - forecast[..., 1:].mean(-1)
    return {
        "p": float(p.mean()),
        "win": float(freq.mean()),
        "ties": float((own == 0).mean()),
        "brier": float(np.square(p[..., None] - y).mean()),
        "body_brier": float(np.square(baseline[..., None, None] - y).mean()),
        "shuffle": float(2 * (demean(p) * demean(freq)).mean()),
        "effect": float(effect.mean()),
        "estimate": float(estimate.mean()),
        "mae": float(abs(effect - estimate).mean()),
        "without": float(abs(effect).mean()),
        "ordering": order(score, forecast),
        "alternatives": order(score[..., 1:], forecast[..., 1:]),
        "choice": choice(forecast, score),
    }


def summarize(data, survey):
    validate(data, survey)
    result = {}
    for i, (name, clock) in enumerate(zip(survey.names, data["clocks"], strict=True)):
        control = data["control"][i]
        horizon, centered = INTERVENTIONS.get(clock, (1, False))
        tests = {}
        for d, lag in enumerate(archive.DELAYS):
            belief = data["belief"][i, :, d]
            tests[str(lag)] = {}
            for duration in TIMES:
                n = duration // 40
                score = data["trace"][i, :, d, ..., :n].mean(-1)
                row = metrics(belief, data["forecast"][i, :, d], score)
                matched = metrics(
                    data["belief"][0, :, d], data["common"][i, :, d], data["trace"][0, :, d, ..., :n].mean(-1)
                )
                row["common"] = {k: matched[k] for k in ("ordering", "alternatives", "mae", "without", "choice")}
                # Compare the direct and queried return estimates only to
                # their own training reference. Differences cancel that reference.
                # The final three draws are independent reference actions,
                # exactly as in the training target for a centered forecast.
                baseline = score[..., -3:].mean(-1) if centered else belief[..., 2]
                truth = score[..., 0] - baseline
                row["direct_mae"] = float(abs(belief[..., 1] - truth).mean())
                row["queried_mae"] = float(abs(data["forecast"][i, :, d, ..., 0] - truth).mean())
                row["predicted_mae"] = float(belief[..., 3].mean())
                tests[str(lag)][str(n * 40)] = row
        failures = data["failures"][i].sum(2)
        result[name] = {
            "control": float(control.mean()),
            "timings": control.mean((0, 2)).tolist(),
            "bodies": dict(zip(streaming.MAIN, control.mean((1, 2)).tolist(), strict=True)),
            "failures": dict(zip(streaming.MAIN, failures.tolist(), strict=True)),
            "horizon": horizon * 40,
            "centered": centered,
            "sensor": [
                dict(zip(SENSOR_FIELDS, entry.tolist(), strict=True)) for entry in data["sensor"][i].mean((0, 2, 3))
            ],
            "common_sensor": [
                dict(zip(("error", "estimated"), entry.tolist(), strict=True))
                for entry in data["common_sensor"][i].mean((0, 2, 3))
            ],
            "tests": tests,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    archive.output(a.out, **collect(pilots(a.root), a.jobs))
