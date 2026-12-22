"""Autonomous cable visits after a shared prefix, with matched changes to report quality."""

import argparse
import json
from copy import copy
from itertools import product

import numpy as np

from ..adaptation import results
from . import archive, generate, reliability, scenes, scoring, spec

STREAM = 10073
BOOTSTRAP = 10074
STEPS = 64
EARLY = 8
LATE = 16
FITS = reliability.FITS
LAYOUTS = reliability.LAYOUTS
SAMPLES = reliability.SAMPLES
CHANNELS = reliability.CHANNELS
SHADOWS = ("rank", "noisy")
CASES = (*reliability.CASES, *(f"{name}-shadow" for name in SHADOWS))
TESTS = (
    ("rank", "menu"),
    ("noisy", "noisy-menu"),
    ("noisy", "rank"),
    ("rank", "rank-shadow"),
    ("noisy", "noisy-shadow"),
)
FILE = archive.DATA / "recovery.npz"
PAGE = spec.FOLDER / "recovery.md"
MARKER = "## Results of independent driving"


def schedule(init, layout, count=SAMPLES):
    """Draw all interventions and candidate commands before observing any action."""
    world, rng = reliability.paths(init, layout, count, stream=STREAM)
    n = len(world.goal)
    steps = max(reliability.EVENTS) + STEPS
    menus = []
    replace = np.empty((steps, n), dtype=bool)
    values = np.empty((steps, n))
    for t in range(steps):
        menus.append(scenes.proposals(rng, 2 * n, world.body.motors, t)[::2])
        replace[t] = rng.random(n) < 0.5
        values[t] = rng.uniform(-1, 1, n)
    state = {
        f"{name}/{k}": a
        for name, obj in (("cable", world.body), ("world", world))
        for k, a in vars(obj).items()
        if isinstance(a, np.ndarray)
    }
    digest = generate.digest(
        {**state, **{str(i): m for i, m in enumerate(menus)}, "replace": replace, "values": values}
    )
    return world, menus, replace, values, digest


def reports(true, replace, values):
    """Return each actor's own feedback and the counterfactual report on its exact state."""
    if true.shape != (len(replace), 4) or values.shape != replace.shape or replace.dtype.kind != "b":
        raise ValueError("Invalid reporting channels")
    unreliable = np.where(replace[:, None], values[:, None], true)
    clean = np.arange(4) % 2 == 0
    return np.where(clean, true, unreliable), np.where(clean, unreliable, true)


def _same_forecast(x, y, device):
    # Tiny CPU batches can put one copy in a vectorized reduction and another
    # in the remainder. Only computed forecasts may differ by roundoff.
    return np.array_equal(x, y) or (device == "cpu" and np.allclose(x, y, atol=1e-12, rtol=0))


def prefix(net, world, menus, replace, values, device):
    """Advance one physical path, tracking one observer per pre-switch channel."""
    from .batched import BatchAgent

    n = len(world.goal)
    rows = np.arange(n)
    duplicate = np.repeat(rows, 2)
    agent = BatchAgent(net, world.body.observation[duplicate], world.body.motors, device)
    track = np.empty((len(menus), n))
    for t, options in enumerate(menus):
        m = agent.forecast(options[duplicate])
        if not _same_forecast(m[::2, :, :3], m[1::2, :, :3], device):
            raise ValueError("Pre-switch feedback changed the Prior menu")
        selected = scoring.choose(m[::2], scoring.endpoints(m[::2])[0])
        x, report, truth = world.step(options[rows, selected])
        if not np.array_equal(report, truth):
            raise ValueError("Unexpected simulator report corruption")
        track[t] = truth
        unreliable = np.where(replace[t], values[t], truth)
        agent.observe(selected[duplicate], x[duplicate], np.column_stack((truth, unreliable)).ravel())
    if not np.all(world.event == world.time):
        raise ValueError("The controller did not take over at the designated command")
    return agent, track


def fork_observer(agent, rows):
    """Duplicate every mutable part of the controller state between decisions."""
    import torch

    child = copy(agent)
    source = torch.as_tensor(rows, device=agent.device, dtype=torch.long)
    child.rows = torch.arange(len(rows), device=agent.device)
    child.history = agent.history[rows]
    for name in ("now", "past", "memory"):
        setattr(child, name, getattr(agent, name).index_select(0, source))
    # These are pending predictions, already consumed by the last observation.
    for name in ("actions", "first", "menu", "fit"):
        delattr(child, name)
    return child


def _mates(mask, *arrays, device=None):
    """Compare clean and unreliable continuations of the same initial channel."""
    for x in arrays:
        if not _same_forecast(x[::2][mask], x[1::2][mask], device):
            raise ValueError("A channel pair diverged before its first different report")


def _fork_check(source, child, paths):
    for k in ("_x", "_v", "_drive", "_pending", "_observation"):
        a = getattr(source.body, k)
        if not np.array_equal(getattr(child.body, k), a.take(paths, axis=1 if k in ("_x", "_v") else 0)):
            raise ValueError("An actor received a different physical prefix")


def drive(world, observers, menus, replace, values, rule, *, shadow):
    """One intervention per actor. The shadow sees the actor's real motion throughout."""
    n = len(world.goal)
    rows = np.arange(n * len(CHANNELS))
    paths = rows // 4
    # Each path has four actors and two initial observers, clean then unreliable.
    # Adjacent actors therefore branch from exactly the same pre-switch belief.
    body = world.fork(paths)
    _fork_check(world, body, paths)
    copies = 2 if shadow else 1
    seen = np.repeat(rows, copies)
    agent = fork_observer(observers, seen // 2)
    actions = np.empty((STEPS, n, 4), dtype=np.uint8)
    rewards = np.empty((STEPS, n, 4))
    reports_seen = np.empty_like(rewards)
    changed = np.zeros(len(rows), dtype=np.uint8)
    equal = np.ones(2 * n, dtype=bool)
    identical_shadow = np.ones(len(rows), dtype=bool)
    for t in range(STEPS):
        options = menus[t][paths]
        all_menus = agent.forecast(options[seen])
        menu = all_menus[::copies]
        history = agent.history[copies - 1 :: copies]
        if shadow:
            if not _same_forecast(menu[:, :, :3], all_menus[1::2, :, :3], agent.device):
                raise ValueError("A shadow changed motion or the Prior")
            actor_past = agent.history[::2][identical_shadow]
            shadow_past = history[identical_shadow]
            if not np.array_equal(actor_past[..., :2], shadow_past[..., :2]) or not _same_forecast(
                actor_past, shadow_past, agent.device
            ):
                raise ValueError("A shadow observed different evidence before corruption")
        scores = rule.scores(history, menu)
        if scores.shape != menu.shape[:2] or not np.isfinite(scores).all():
            raise ValueError("Invalid forecast")
        selected = scoring.choose(menu, scores)
        if shadow:
            changed += selected != rule.index(agent.history[::2], menu)
        if equal.any():
            _mates(equal, history[..., :2], selected)
            _mates(equal, history[..., 2:], menu, scores, device=agent.device)
        actions[t] = selected.reshape(n, 4)
        x, report, true = body.step(options[rows, selected])
        if not np.array_equal(report, true):
            raise ValueError("Unexpected simulator report corruption")
        if equal.any():
            _mates(equal, x, true)
        if rule.case == "prior" and (
            np.any(actions[t] != actions[t, :, :1]) or np.any(true.reshape(n, 4) != true.reshape(n, 4)[:, :1])
        ):
            raise ValueError("Prior used the reward channel")
        rewards[t] = true.reshape(n, 4)
        own, other = reports(rewards[t], replace[t], values[t])
        reports_seen[t] = own
        equal &= own.ravel()[::2] == own.ravel()[1::2]
        delivered = own.ravel()
        if shadow:
            identical_shadow &= own.ravel() == other.ravel()
            delivered = np.stack((own, other), axis=-1).ravel()
        agent.observe(selected[seen], x[seen], delivered)
    return actions, rewards, reports_seen, changed.reshape(n, 4)


def _first(mask):
    """First differing decision, or the end of the visit if they never differed."""
    return np.where(mask.any(0), mask.argmax(0), len(mask)).astype(np.uint8)


def collect(net, rules, init, layout, device, count=SAMPLES):
    """Retain per-path measurements and an audit digest of complete trajectories."""
    import torch

    world, menus, replace, values, digest = schedule(init, layout, count)
    n = len(world.goal)
    shape = STEPS, n, 4, len(CASES)
    action = np.empty(shape, dtype=np.uint8)
    reward = np.empty(shape)
    seen = np.empty(shape)
    changed = np.empty((n, 4, len(SHADOWS)), dtype=np.uint8)
    before = np.empty(n)
    exposure = np.empty(n, dtype=np.uint8)
    prefix_hash = {}
    with torch.inference_mode():
        for event in reliability.EVENTS:
            selected = np.flatnonzero(world.event == event)
            path = world.fork(selected)
            queue = [a[selected] for a in menus[: event + STEPS]]
            coin = replace[:, selected]
            draw = values[:, selected]
            agent, track = prefix(net, path, queue[:event], coin, draw, device)
            before[selected] = track[-EARLY:].mean(0)
            prefix_hash[f"rewards-{event}"] = track
            prefix_hash[f"histories-{event}"] = agent.history.copy()
            post = slice(event, event + STEPS)
            exposure[selected] = np.minimum(STEPS, _first(coin[post]) + 1)
            for j, case in enumerate(CASES):
                name = case.removesuffix("-shadow")
                shadow = case != name
                a, y, feedback, changes = drive(
                    path, agent, queue[post], coin[post], draw[post], rules[name], shadow=shadow
                )
                action[..., j][:, selected] = a
                reward[..., j][:, selected] = y
                seen[..., j][:, selected] = feedback
                if shadow:
                    changed[selected, :, SHADOWS.index(name)] = changes
                    blind = np.arange(STEPS)[:, None] < exposure[selected]
                    source = CASES.index(name)
                    if not np.array_equal(a[blind], action[..., source][:, selected][blind]) or not np.array_equal(
                        y[blind], reward[..., source][:, selected][blind]
                    ):
                        raise ValueError("The shadow intervention acted before any report could differ")
            if not np.array_equal(agent.history, prefix_hash[f"histories-{event}"]):
                raise ValueError("An actor changed another actor's history")
    if not np.array_equal(seen[:, :, ::2], reward[:, :, ::2]):
        raise ValueError("An accurate channel changed the delivered reward")
    return {
        "score": reward.mean(0),
        "early": reward[:EARLY].mean(0),
        "late": reward[-LATE:].mean(0),
        "unreliable": seen.mean(0)[:, 1::2],
        "prefix": before,
        "action": action[0],
        "exposure": exposure,
        "diverged": _first(action[:, :, ::2] != action[:, :, 1::2]),
        "changed": changed,
        "draws": np.array(digest),
        "trace": np.array(generate.digest({**prefix_hash, "action": action, "true": reward, "reported": seen})),
    }


def sources():
    """Reconstruct frozen controllers solely from published numerical files."""
    data = archive.arrays(reliability.FILE)
    reliability.validate(data)
    bases, post = reliability.source()
    models, fingerprints = {}, []
    for init in FITS:
        weights = {k.split("/")[1]: v for k, v in data.items() if k.startswith(f"{init}/")}
        models[init] = reliability.predictor(init, bases), reliability.rules(init, weights)
        fingerprints.append(
            [bases[init], *(post[init, k]["sha256"] for k in ("rank", "menu", "noisy")), generate.digest(weights)]
        )
    return models, np.asarray(fingerprints)


def protocol():
    return json.dumps(
        {
            "version": 1,
            "fits": FITS,
            "stream": STREAM,
            "bootstrap": BOOTSTRAP,
            "samples": SAMPLES,
            "layouts": scenes.STRESS,
            "delays": reliability.DELAYS,
            "events": reliability.EVENTS,
            "goals": reliability.GOALS,
            "channels": CHANNELS,
            "cases": CASES,
            "tests": TESTS,
            "steps": STEPS,
            "early": EARLY,
            "late": LATE,
        },
        sort_keys=True,
    )


def simulate(device):
    import torch

    torch.set_num_threads(1)
    models, fingerprints = sources()
    runs = []
    for init, layout in product(FITS, LAYOUTS):
        run = collect(*models[init], init, layout, device)
        runs.append(run)
        print(init, layout, str(run["trace"]), flush=True)
    blocks = {}
    for k in runs[0]:
        blocks[k] = np.stack([r[k] for r in runs]).reshape(len(FITS), len(LAYOUTS), *runs[0][k].shape)
    blocks.update(protocol=np.array(protocol()), sources=fingerprints, device=np.array(device))
    return {**blocks, "digest": np.array(generate.digest(blocks))}


def validate_run(run, init, layout, count=SAMPLES):
    """Verify schedule provenance, decision timing and independent channel controls."""
    world, _, replace, values, digest = schedule(init, layout, count)
    if str(run["draws"]) != digest or len(bytes.fromhex(str(run["trace"]))) != 32:
        raise ValueError("Wrong simulated visit")
    n = len(world.goal)
    common = (n, 4, len(CASES))
    paired = (n, 2, len(CASES))
    for key in ("score", "early", "late", "prefix", "unreliable"):
        x = run[key]
        shape = (n,) if key == "prefix" else paired if key == "unreliable" else common
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all() or np.any(np.abs(x) > 1):
            raise ValueError("Invalid measured outcomes")
    for k, shape in (("action", common), ("exposure", (n,)), ("diverged", paired), ("changed", (n, 4, len(SHADOWS)))):
        if run[k].shape != shape or run[k].dtype != np.uint8:
            raise ValueError("Invalid action record")
    after = world.event[:, None] + np.arange(STEPS), np.arange(n)[:, None]
    hit = replace[after]
    exposure = np.minimum(STEPS, _first(hit.T) + 1)
    if not np.array_equal(run["exposure"], exposure) or np.any(run["changed"] > STEPS - exposure[:, None, None]):
        raise ValueError("The record exchange acted before any evidence")
    # Reconstruct the total reward on uncorrupted decisions from the reports.
    # Neither this sum nor the remaining true reward can exceed a unit per step.
    n_hit = hit.sum(1)[:, None, None]
    kept = STEPS * run["unreliable"] - np.where(hit, values[after], 0).sum(1)[:, None, None]
    masked = STEPS * run["score"][:, 1::2] - kept
    middle = STEPS * run["score"] - EARLY * run["early"] - LATE * run["late"]
    for total, width in ((kept, STEPS - n_hit), (masked, n_hit), (middle, STEPS - EARLY - LATE)):
        if np.any(np.abs(total) > width + 1e-10):
            raise ValueError("Incompatible true, windowed or reported rewards")
    actions = run["action"]
    if np.any(actions >= 19 + 2 * (world.event[:, None, None] % 2)) or np.any(actions != actions[:, reliability.PAIR]):
        raise ValueError("Invalid initial command or future reward leak")
    for k in SHADOWS:
        if np.any(actions[..., CASES.index(k)] != actions[..., CASES.index(k + "-shadow")]):
            raise ValueError("The initial shadow choice changed")
    diverged = run["diverged"]
    if np.any(diverged < exposure[:, None, None]) or np.any(diverged > STEPS):
        raise ValueError("Channel paths diverged before evidence")
    prior = CASES.index("prior")
    if np.any(diverged[..., prior] != STEPS):
        raise ValueError("Feedback changed Prior's driving")
    for field in ("action", "score", "early", "late"):
        x = run[field]
        if np.any(x[:, :, prior] != x[:, :1, prior]):
            raise ValueError("Prior used feedback")
        # If both continuations have always taken the same action, their
        # physical outcomes must also agree through that window.
        use = diverged >= (EARLY if field == "early" else STEPS)
        if np.any((x[:, ::2] != x[:, 1::2]) & use):
            raise ValueError("Different payoffs from identical actions")
        for j, k in enumerate(SHADOWS):
            unchanged = run["changed"][..., j] == 0
            if np.any((x[..., CASES.index(k)] != x[..., CASES.index(k + "-shadow")]) & unchanged):
                raise ValueError("A shadow changed the outcome without changing any action")


def validate(data):
    if str(data["protocol"]) != protocol() or str(data["device"]) not in ("cpu", "cuda"):
        raise ValueError("Unexpected recovery protocol")
    digest = generate.digest({k: v for k, v in data.items() if k != "digest"})
    if str(data["digest"]) != digest or not np.array_equal(data["sources"], sources()[1]):
        raise ValueError("Changed recovery measurements or model")
    fields = {k: v for k, v in data.items() if k not in ("protocol", "device", "digest", "sources")}
    if any(v.shape[:2] != (len(FITS), len(LAYOUTS)) for v in fields.values()):
        raise ValueError("Incomplete fits")
    if np.unique(data["trace"]).size != len(FITS) * len(LAYOUTS):
        raise ValueError("Duplicate trajectories")
    for pos, init in enumerate(FITS):
        for layout in LAYOUTS:
            validate_run({k: v[pos, layout] for k, v in fields.items()}, init, layout)


def blocks(data):
    """Keep the fit axis intact while aggregating each prespecified subset."""
    score = data["score"]
    delays, goals, _ = reliability.schedule()
    full = score.mean(axis=(1, 2, 3))
    early, late = (data[key].mean(axis=(1, 2, 3)) for key in ("early", "late"))
    delivered = score.copy()
    delivered[..., 1::2, :] = data["unreliable"]
    return {
        "All": full,
        "First 8": early,
        "Final 16": late,
        "Final minus early": late - early,
        "Reported": delivered.mean(axis=(1, 2, 3)),
        **{key: score[:, :, :, k].mean(axis=(1, 2)) for k, key in enumerate(CHANNELS)},
        **{key: score[:, :, goals == key].mean(axis=(1, 2, 3)) for key in reliability.GOALS},
        **{f"{d} ms": score[:, :, delays == d].mean(axis=(1, 2, 3)) for d in reliability.DELAYS},
        **{f"{s} sensors, {m} motors": score[:, i].mean(axis=(1, 2)) for i, (s, m) in enumerate(scenes.STRESS)},
    }


def interval(difference, draws):
    # The shared helper counts negative differences as wins. Reward is maximized.
    row = results.estimate(-difference, draws)
    return {
        "mean": -row["delta"],
        "low": -row["high"],
        "high": -row["low"],
        "wins": row["lower"],
        "losses": row["higher"],
        "p": row["p"],
    }


def contrasts(scores, draws):
    return {(a, b): interval(scores[:, CASES.index(a)] - scores[:, CASES.index(b)], draws) for a, b in TESTS}


def tests(scores, draws):
    rows = contrasts(scores, draws)
    adjusted = results.holm({k: v["p"] for k, v in rows.items()})
    for k, v in rows.items():
        v["holm"] = adjusted[k]
        v["pass"] = v["wins"] >= 10 and v["low"] > 0 and v["mean"] > 0 and adjusted[k] < 0.05
    return rows


def carryover(data):
    """Compare two initial report qualities with the same post-switch channel."""
    early, late = (data[key].mean(axis=(1, 2)) for key in ("early", "late"))
    pairs = ((2, 0), (1, 3))
    return {
        (CHANNELS[new], CHANNELS[stable]): (
            early[:, new] - early[:, stable],
            late[:, new] - late[:, stable],
        )
        for new, stable in pairs
    }


LABEL = dict(
    zip(CASES, ("Original", "Prior", "Rank", "Menu", "Noisy", "Noisy-menu", "Rank-shadow", "Noisy-shadow"), strict=True)
)
END = "## Interpretation"


def _ci(x):
    return f"{x['mean']:+.5f} [{x['low']:+.5f}, {x['high']:+.5f}]"


def report(data):
    """Deterministic tables regenerated from the compact archive without Torch."""
    from .notes import page, table

    draws = results.resample(FITS, BOOTSTRAP)
    by_fit = blocks(data)
    primary = tests(by_fit["All"], draws)
    paths = data["prefix"].size
    visits = paths * len(CHANNELS)
    baseline = data["prefix"].mean()
    comparisons = [f"{LABEL[a]} − {LABEL[b]}" for a, b in TESTS]
    head = ["Group", *comparisons]
    groups = [k for k in by_fit if k not in ("All", "Reported")]
    means = [k for k in groups if k not in ("First 8", "Final 16", "Final minus early")]
    exposure = data["exposure"]
    altered = data["changed"].sum((0, 1, 2, 3))
    return page(
        MARKER,
        f"Each actor completed {visits:,} visits on {paths:,} distinct starts. "
        f"This is {visits * STEPS:,} autonomous commands per actor and {visits * STEPS * len(CASES):,} across eight actors. "
        f"The last eight shared prefix commands averaged {baseline:.5f} true reward. "
        f"On {int((exposure == 1).sum()):,} starts the first report after takeover was replaced in the unreliable channels. "
        "All starts remain in the analysis. Only the twelve fits are resampled.",
        "### Five tests on true reward",
        "Positive differences favor the first actor. Each interval uses the same paired draws. "
        "Wins count fits with a strictly positive difference. The last column requires all four decision criteria above.",
        table(
            ["Comparison", "Reward difference [95% interval]", "Wins", "Sign p", "Holm p", "Pass"],
            [
                (label, _ci(v), v["wins"], f"{v['p']:.6f}", f"{v['holm']:.6f}", "Yes" if v["pass"] else "No")
                for label, v in zip(comparisons, primary.values(), strict=True)
            ],
        ),
        "### Early and late driving",
        "Each score is a mean per command. The first eight commands cover 0 to 0.64 seconds. "
        "The final sixteen cover 3.84 to 5.12 seconds. Reported includes substitutions in the feedback seen by the actor. "
        "The other columns use the true objective. The shadow rows describe evaluation interventions.",
        table(
            ["Actor", "All 64 [95% interval]", "First 8", "Final 16", "Final minus early [95% interval]", "Reported"],
            [
                (
                    LABEL[k],
                    _ci(interval(by_fit["All"][:, j], draws)),
                    f"{by_fit['First 8'][:, j].mean():.5f}",
                    f"{by_fit['Final 16'][:, j].mean():.5f}",
                    _ci(interval(by_fit["Final minus early"][:, j], draws)),
                    f"{by_fit['Reported'][:, j].mean():.5f}",
                )
                for j, k in enumerate(CASES)
            ],
        ),
        "### Matched channels and autonomous changes",
        f"In every channel pair the initial action matched and no decisions differed before the first differing report. "
        f"Prior kept the same commands and true scores across all four channels. "
        f"On the separately driven shadow trajectories, substituting the observer history changed "
        f"{altered[0] / (visits * STEPS):.2%} of Rank-shadow's and {altered[1] / (visits * STEPS):.2%} of "
        "Noisy-shadow's commands relative to using their own histories at those same states. "
        "This immediate choice check uses the shadow actor's current menu. The five tests use independently driven returns.",
        "Each channel row averages all 4,608 paths, each goal row 6,144 visits, and each delay or layout row 9,216 visits per actor. "
        "These groups overlap. Each entry is mean true reward over all 64 commands.",
        table(["Group", *LABEL.values()], [(k, *(f"{v:.5f}" for v in by_fit[k].mean(0))) for k in means]),
        "### Descriptive paired differences",
        "These intervals are pointwise summaries. They do not confer additional passes. "
        "Final minus early compares the two actors' changes across windows, including the effects of traveling different paths.",
        table(head, [(k, *(_ci(v) for v in contrasts(by_fit[k], draws).values())) for k in groups]),
        "### Do the earlier reports still matter near the end?",
        "This descriptive breakdown was added after the pooled scores were available. Compare each switch with "
        "staying on the same incoming channel. Each paired start shares the physical state at takeover and the "
        "future substitution draws. A negative value means the actor that switched earned less than its counterpart. "
        "The later difference also includes consequences of steering down different paths. "
        "Prior had zero difference in every fit and window. The other five methods are shown with pointwise intervals.",
        table(
            [
                "Switch minus steady",
                "Actor",
                "First 8 [95% interval]",
                "Final 16 [95% interval]",
                "Change [95% interval]",
            ],
            [
                (
                    f"{first} minus {second}",
                    LABEL[case],
                    _ci(interval(early[:, j], draws)),
                    _ci(interval(late[:, j], draws)),
                    _ci(interval(late[:, j] - early[:, j], draws)),
                )
                for (first, second), (early, late) in carryover(data).items()
                for j, case in enumerate(reliability.CASES)
                if case != "prior"
            ],
            left=2,
        ),
        "### Reproduction",
        "Run `python -m lab.continual.trust.recovery --check` from the repository root with NumPy. "
        "The check validates the frozen inputs, schedules, prefix and channel constraints stored in the "
        "[per-path archive](data/recovery.npz), then regenerates the tables. "
        "Run `python -m unittest -v lab.tests.test_trust_recovery` for the [tests](../../lab/tests/test_trust_recovery.py). "
        "To replay all trajectories with the original numerical backend, run "
        "`lab/.cache/r7/env/bin/python -m lab.continual.trust.recovery --compare --device cuda`. "
        "Use `--publish` instead of `--compare` to replace the measurements and tables. "
        "The simulation reloads previously fitted weights, including Noisy-menu from "
        "[the report-quality archive](data/reliability.npz). It performs no training.",
        "The archive includes pathwise full, early and late mean rewards, unreliable-channel report means, "
        "the shared prefix mean, initial actions, first substitution opportunities, first action disagreements "
        "and counts of changes under the shadow intervention. The trace digests cover the shared prefix reward sequence "
        "and final sixteen records, followed by all autonomous commands, true rewards and actor reports. "
        "Checking those complete traces requires simulation. "
        f"The numerical archive digest is `{data['digest']!s}`.",
    )


def note(data):
    previous = PAGE.read_text()
    before = previous.partition(MARKER)[0].rstrip()
    _, marker, after = previous.partition(END)
    suffix = f"\n{marker}{after}" if marker else ""
    return before + "\n\n" + report(data) + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Validate the saved data and reproduce the tables offline")
    mode.add_argument("--compare", action="store_true", help="Re-run all autonomous visits and compare the archive")
    mode.add_argument("--publish", action="store_true", help="Run the study and write its numeric archive and tables")
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    data = simulate(args.device) if args.publish else archive.arrays(FILE)
    validate(data)
    if args.compare and str(simulate(args.device)["digest"]) != str(data["digest"]):
        raise ValueError("Independent drive did not reproduce the archived trajectories")
    text = note(data)
    if args.publish:
        reliability.save(FILE, data)
        PAGE.write_text(text)
    if PAGE.read_text() != text:
        raise ValueError("Stale independent driving tables")
    print("Validated independent driving", str(data["digest"]))


if __name__ == "__main__":
    main()
