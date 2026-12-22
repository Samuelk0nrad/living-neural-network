"""Intervene on the quality of feedback, holding the body, commands and goal fixed."""

import argparse
import json
from itertools import product

import numpy as np

from .. import worlds
from ..adaptation import results
from . import (
    archive,
    fit,
    generate,
    portable,
    relative,
    replication,
    scenes,
    scoring,
    spec,
)

STREAM = 10071
RESAMPLE = 10072
FITS = replication.P.INITS
LAYOUTS = tuple(range(len(scenes.STRESS)))
DELAYS = (20, 60)
GOALS = ("center", "shifted", "reversal")
EVENTS = (24, 25)
REPORTS = (0, 1, 2, 4, 8, 16, 24)
CHANNELS = ("Clean → clean", "Clean → unreliable", "Unreliable → clean", "Unreliable → unreliable")
CASES = ("original", "prior", "rank", "menu", "noisy", "noisy-menu")
PAIR = np.array([1, 0, 3, 2])
SAMPLES = 32
CACHE = spec.CACHE / "reliability"
FILE = archive.DATA / "reliability.npz"
PAGE = spec.FOLDER / "reliability.md"
MARKER = "## Results on the new paths"


def source():
    training = archive.read_json(archive.paths("repeat-")["training"])
    original = {r["init"]: r["sha256"] for r in training["base"]}
    post = {(r["init"], r["case"]): r for r in training["post"]}
    return original, post


def predictor(init, bases):
    model, identity = portable.checkpoint(init, "original")
    if identity != bases[init]:
        raise ValueError("Wrong pretrained predictor")
    return model


def save(path, data):
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **data)
    tmp.replace(path)


def control(init, source_row, weights):
    """Match the data and update schedule to the already frozen Noisy fit."""
    return {
        "init": init,
        "base": source_row["base"],
        "data": source_row["data"],
        "schedule": fit.schedule(init, 65536),
        "updates": 65536 * relative.EPOCHS // relative.BATCH,
        "params": generate.digest(weights),
        "paired": source_row["sha256"],
    }


def train(device, resume):
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    bases, post = source()
    CACHE.mkdir(parents=True, exist_ok=True)
    for init in FITS:
        file = CACHE / f"menu-{init}.npz"
        src = post[init, "noisy"]
        if resume and file.exists():
            read_control(file, src)
            continue
        model = predictor(init, bases)
        (h, m, y), digest = replication.menus(model, init, "noise", device)
        if digest != src["data"] or src["base"] != bases[init] or len(h) != 65536:
            raise ValueError("Different source data for matched training")
        weights = relative.fit("relative-regret", np.zeros_like(h), m, y, seed=init, device=device)
        row = control(init, src, weights)
        save(file, {**weights, "meta": np.array(json.dumps(row))})
        read_control(file, src)
        print(init, row["params"], flush=True)


def read_control(file, src):
    data = archive.arrays(file)
    meta = json.loads(str(data.pop("meta")))
    if meta != control(src["init"], src, data) or any(src[k] != meta[k] for k in ("updates", "schedule")):
        raise ValueError("Different training budget or control")
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Nonfinite parameters")
    return data, meta


def schedule(count=SAMPLES):
    if count <= 0 or count % 2:
        raise ValueError("Both command parities need equal representation")
    d, g, t, _ = zip(*product(DELAYS, GOALS, EVENTS, range(count // 2)), strict=True)
    return np.array(d), np.array(g), np.array(t)


def paths(init, layout, count=SAMPLES, *, stream=STREAM):
    """One cable per physical path. All four observers see the same motion and true target."""
    rng = np.random.default_rng([init, stream, layout])
    delay, goal, event = schedule(count)
    # Choose just one body per pair in the bank. Never use twins as independent draws.
    bank = scenes.Scene(rng, 4096, layout, worlds.HOLDOUT, stress=True)
    chosen = np.empty(len(delay), dtype=int)
    for d in DELAYS:
        source_rows = np.flatnonzero(20 * bank.body._delay[::2, 0] == d) * 2
        chosen[delay == d] = rng.choice(source_rows, size=(delay == d).sum(), replace=False)
    world = bank.fork(chosen)
    world.kind = goal
    world.event = event
    world.goal = rng.uniform(0.22, 0.55, world.goal.shape) * rng.choice([-1, 1], size=world.goal.shape)
    world.goal[goal == "center"] = 0
    if len(set(chosen // 2)) != len(delay) or not np.array_equal(world.body._delay[:, 0] * 20, delay):
        raise ValueError("Repeated path or wrong delay")
    return world, rng


def reports(actual, replacement, before):
    """Adulterate only the report. Channels that share a source must have identical values."""
    clean = np.column_stack((actual, actual, replacement, replacement))
    return np.where(before[:, None], clean, clean[:, [0, 2, 1, 3]])


def collect(model, init, layout, device, count=SAMPLES):
    import torch

    from .batched import BatchAgent

    world, rng = paths(init, layout, count)
    n = len(world.goal)
    channel = len(CHANNELS)
    rows = np.arange(n)
    shape = n, len(REPORTS), channel
    h = np.full((*shape, spec.PAST, len(spec.FIELDS)), np.nan)
    m = np.full((*shape, spec.WIDTH, len(spec.COLUMNS)), np.nan)
    y = np.full((*shape[:-1], spec.WIDTH), np.nan)
    motors = world.body.motors
    duplicates = np.repeat(rows, channel)
    with torch.inference_mode():
        agent = BatchAgent(model, world.body.observation[duplicates], motors, device)
        for t in range(max(EVENTS) + max(REPORTS) + 1):
            options = scenes.proposals(rng, 2 * n, motors, t)[::2]
            menu = agent.forecast(options[duplicates]).reshape(n, channel, spec.WIDTH, -1)
            if np.any(menu[:, :, :, :3] != menu[:, :1, :, :3]):
                raise ValueError("Feedback changed motion or the prior")
            # This driver never uses a reported reward. All observers receive its action.
            command = scoring.choose(menu[:, 0], scoring.endpoints(menu[:, 0])[0])
            age = t - world.event
            query = np.flatnonzero(np.isin(age, REPORTS))
            if len(query):
                j = np.searchsorted(REPORTS, age[query])
                m[query, j] = menu[query]
                h[query, j] = agent.history.reshape(n, channel, spec.PAST, -1)[query]
                payoffs, obs, _, true = generate.branch(world.fork(query), options[query])
                y[query, j] = payoffs
            reading, feedback, actual = world.step(options[rows, command])
            if not np.array_equal(feedback, actual):
                raise ValueError("Unscheduled corruption")
            if len(query):
                issued = (np.arange(len(query)), command[query])
                if not np.array_equal(true[issued], actual[query]) or not np.array_equal(obs[issued], reading[query]):
                    raise ValueError("Simulator fork changed a transition")
            noisy = np.where(rng.random(n) < 0.5, rng.uniform(-1, 1, n), actual)
            reported = reports(actual, noisy, age < 0)
            agent.observe(command[duplicates], reading[duplicates], reported.ravel())
    if not all(np.isfinite(a).all() for a in (m, h, y)):
        raise ValueError("Incomplete intervention")
    for x in (h, m):
        if not np.array_equal(x[:, 0], x[:, 0][:, PAIR]):
            raise ValueError("Observable difference before intervention")
    return {"history": h, "menu": m, "rewards": y}


def rules(init, control_weights):
    return {
        "original": scoring.Rule("original", {}),
        "prior": scoring.Rule("prior", {}),
        **{case: portable.load(init, case)[0].rule for case in ("rank", "menu", "noisy")},
        # Menu invokes the same ranking function on zeros, with the matched Noisy weights.
        "noisy-menu": replication.Rank("menu", control_weights),
    }


def decisions(tape, estimators):
    """The payoff array never enters the scorer."""
    history, menu = tape["history"], tape["menu"]
    shape = history.shape[:3]
    menu = menu.reshape(-1, *menu.shape[-2:])
    selected = np.empty((*shape, len(CASES), 2), dtype=np.uint8)
    for way, h in enumerate((history, history[:, :, PAIR])):
        records = h.reshape(-1, *h.shape[-2:])
        for j, name in enumerate(CASES):
            choice = estimators[name].index(records, menu)
            if np.any((choice < 0) | (choice >= menu[..., 0].sum(1))):
                raise ValueError("Invalid proposed command")
            selected[..., j, way] = choice.reshape(shape)
    return selected


def simulate(device, resume):
    import torch

    torch.set_num_threads(1)
    bases, post = source()
    for init in FITS:
        model = predictor(init, bases)
        control_weights, meta = read_control(CACHE / f"menu-{init}.npz", post[init, "noisy"])
        estimators = rules(init, control_weights)
        for layout in LAYOUTS:
            file = CACHE / f"paths-{init}-{layout}.npz"
            key = generate.digest({k: np.array([v]) for k, v in fingerprints(init, layout, post, meta).items()})
            if resume and file.exists():
                read_paths(file, key)
                continue
            tape = collect(model, init, layout, device)
            data = {
                "index": decisions(tape, estimators),
                "rewards": tape["rewards"],
                "inputs": np.array(generate.digest(tape)),
                "key": np.array(key),
            }
            save(file, {**data, "digest": np.array(generate.digest(data))})
            read_paths(file, key)
            print(init, layout, str(data["inputs"]), flush=True)


def fingerprints(init, layout, post, meta):
    return {
        **meta,
        "layout": layout,
        "stream": STREAM,
        "reports": str(REPORTS),
        **{name: post[init, name]["sha256"] for name in ("rank", "menu", "noisy")},
    }


def read_paths(file, key):
    data = archive.arrays(file)
    h = str(data.pop("digest"))
    if h != generate.digest(data) or str(data["key"]) != key:
        raise ValueError("Mismatched histories or scoring rules")
    return data


def protocol():
    return json.dumps(
        {
            "version": 1,
            "fits": FITS,
            "reports": REPORTS,
            "layouts": scenes.STRESS,
            "delays": DELAYS,
            "goals": GOALS,
            "events": EVENTS,
            "count": SAMPLES,
            "channels": CHANNELS,
            "cases": CASES,
            "stream": STREAM,
            "bootstrap": RESAMPLE,
            "pair": PAIR.tolist(),
        },
        sort_keys=True,
    )


def package():
    _, post = source()
    rows, data = [], {"protocol": np.array(protocol())}
    for init in FITS:
        w, meta = read_control(CACHE / f"menu-{init}.npz", post[init, "noisy"])
        data.update({f"{init}/{k}": v for k, v in w.items()})
        for layout in LAYOUTS:
            f = fingerprints(init, layout, post, meta)
            key = generate.digest({k: np.array([v]) for k, v in f.items()})
            rows.append(read_paths(CACHE / f"paths-{init}-{layout}.npz", key))
    for k in rows[0]:
        data[k] = np.stack([r[k] for r in rows]).reshape(len(FITS), len(LAYOUTS), *rows[0][k].shape)
    return {**data, "digest": np.array(generate.digest(data))}


def validate(data):
    _, post = source()
    if str(data["protocol"]) != protocol() or str(data["digest"]) != generate.digest(
        {k: v for k, v in data.items() if k != "digest"}
    ):
        raise ValueError("Unexpected protocol or archive digest")
    for pos, init in enumerate(FITS):
        w = {k.split("/")[1]: v for k, v in data.items() if k.startswith(f"{init}/")}
        src = post[init, "noisy"]
        meta = control(init, src, w)
        if any(src[k] != meta[k] for k in ("updates", "schedule")) or not all(np.isfinite(v).all() for v in w.values()):
            raise ValueError("Incorrect matched training")
        for layout in LAYOUTS:
            f = fingerprints(init, layout, post, meta)
            if generate.digest({k: np.array([v]) for k, v in f.items()}) != data["key"][pos, layout]:
                raise ValueError("Mismatched control metadata")
    if data["inputs"].shape != (len(FITS), len(LAYOUTS)) or len(np.unique(data["inputs"])) != len(FITS) * len(LAYOUTS):
        raise ValueError("Repeated paths")
    return cost(data["index"], data["rewards"])


def cost(index, rewards):
    """Gather the measured outcome for each selected command. Never count padding as an option."""
    shape = len(FITS), len(LAYOUTS), len(schedule()[0]), len(REPORTS)
    if index.shape != (*shape, len(CHANNELS), len(CASES), 2) or index.dtype.kind not in "iu":
        raise ValueError("Incomplete command archive")
    if rewards.shape != (*shape, spec.WIDTH) or not np.isfinite(rewards).all() or np.any(np.abs(rewards) > 1):
        raise ValueError("Invalid measured outcomes")
    widths = 19 + 2 * ((schedule()[2][:, None] + np.array(REPORTS)) % 2)
    if np.any((index < 0) | (index >= widths[..., None, None, None])):
        raise ValueError("Invalid proposed command")
    valid = np.arange(spec.WIDTH) < widths[..., None]
    if np.any(rewards[:, :, ~valid] != 0):
        raise ValueError("Nonzero padding")
    if np.any(index[:, :, :, 0] != index[:, :, :, 0][:, :, :, PAIR]):
        raise ValueError("Future feedback affected the initial command")
    if np.any(index[..., 1, :] != index[..., :1, 1, :]):
        raise ValueError("Feedback changed the prior's choice")
    controls = [CASES.index(c) for c in ("original", "prior", "menu", "noisy-menu")]
    if np.any(index[..., controls, 0] != index[..., controls, 1]) or np.any(
        index[:, :, :, 0, ..., 0] != index[:, :, :, 0, ..., 1]
    ):
        raise ValueError("History exchange changed a negative control")
    best = np.where(valid, rewards, -np.inf).max(axis=-1)
    actual = np.take_along_axis(rewards[..., None, None, :], index, axis=-1)
    return best[..., None, None, None] - actual


def tests(values):
    totals = values[:, :, :, 1:].mean(axis=(1, 2, 3, 4))
    noisy, menu, rank = (CASES.index(k) for k in ("noisy", "noisy-menu", "rank"))
    draws = results.resample(FITS, RESAMPLE)
    rows = {
        name: results.estimate(totals[:, noisy, 0] - totals[:, case, way], draws)
        for name, case, way in (
            ("Noisy without extra record", menu, 0),
            ("Noisy with exchanged records", noisy, 1),
            ("Rank", rank, 0),
        )
    }
    corrected = results.holm({k: r["p"] for k, r in rows.items()})
    return {
        k: {**r, "holm": corrected[k], "pass": results.reliable(r) and corrected[k] < 0.05} for k, r in rows.items()
    }


def response(index, case):
    """Holding the menu fixed, how often does the scorer follow the correction?"""
    corrected = index[..., CASES.index("original"), 0]
    prior = index[..., CASES.index("prior"), 0]
    choices = index[..., CASES.index(case), :]
    # Each choice is [own, exchanged]. In channels 1 and 3 the clean report is the exchange.
    order = np.arange(len(CHANNELS)) % 2 == 0
    clean = np.where(order, choices[..., 0], choices[..., 1])
    noisy = np.where(order, choices[..., 1], choices[..., 0])
    mask = corrected != prior
    draws = results.resample(FITS, RESAMPLE)
    rows = []
    for selected in (slice(1, None), *range(len(REPORTS))):
        axes = (slice(None), slice(None), slice(None), selected)
        active = mask[axes].reshape(len(FITS), -1)
        counts = active.sum(1)
        if (counts == 0).any():
            raise ValueError("No disagreements for a fit")

        def rate(pick, target, *, axes=axes, active=active, counts=counts):
            return ((pick[axes] == target[axes]).reshape(len(FITS), -1) & active).sum(1) / counts

        x, y = rate(clean, corrected), rate(noisy, corrected)
        rows.append(
            {
                "n": int(counts.sum()),
                "clean": float(x.mean()),
                "noisy": float(y.mean()),
                "change": results.estimate(100 * (y - x), draws),
                "prior": float((rate(noisy, prior) - rate(clean, prior)).mean()),
            }
        )
    return rows


def unmodified(index):
    """Compare actual observations where both channels kept the same two competing winners."""
    observed = index[:, :, :, 1:, :, :, 0]
    clean, noisy = observed[..., ::2, :], observed[..., 1::2, :]
    live, prior = CASES.index("original"), CASES.index("prior")
    if not np.array_equal(clean[..., prior], noisy[..., prior]):
        raise ValueError("The quality of feedback changed the prior")
    mask = (clean[..., live] == noisy[..., live]) & (clean[..., live] != clean[..., prior])
    total = mask.reshape(len(FITS), -1).sum(axis=1)
    if not total.all():
        raise ValueError("No matching disagreements for one fit")

    def rates(channel, case):
        picked = channel[..., live] == channel[..., CASES.index(case)]
        return (picked & mask).reshape(len(FITS), -1).sum(axis=1) / total

    draws = results.resample(FITS, RESAMPLE)
    rows = {}
    for case in ("rank", "menu", "noisy", "noisy-menu"):
        a, b = rates(clean, case), rates(noisy, case)
        rows[case] = (float(a.mean()), float(b.mean()), results.estimate(100 * (b - a), draws))
    return int(mask.sum()), mask.size, rows


def report(data):
    from .notes import bound, d, n, page, table

    values = validate(data)
    outcome = tests(values)
    index = data["index"]
    noise = CASES.index("noisy")
    after = values[:, :, :, 1:]
    total = int(np.prod(values.shape[:3]))
    early = index[:, :, :, 0]
    exchanged = index[:, :, :, 1:, :, noise, 0] != index[:, :, :, 1:, :, noise, 1]
    label = ("Original", "Prior", "Rank", "Menu", "Noisy", "Noisy without extra record")
    by_channel = after.mean(axis=(0, 1, 2, 3))
    by_age = values.mean(axis=(0, 1, 2))
    generic = after.mean(axis=(0, 1, 2, 3, 4))
    comparable, possible, intact = unmodified(index)
    shifts = []
    extra = []
    for method, ref in (("rank", "menu"), ("noisy", "noisy-menu")):
        for age, info in zip(("All after", *REPORTS), response(index, method), strict=True):
            change = info["change"]
            shifts.append(
                (
                    method.title(),
                    age,
                    info["n"],
                    f"{100 * info['clean']:.2f}%",
                    f"{100 * info['noisy']:.2f}%",
                    f"{change['delta']:+.2f}",
                    f"[{change['low']:+.2f}, {change['high']:+.2f}]",
                    f"{100 * info['prior']:+.2f}",
                )
            )
        raw = after.mean(axis=(1, 2, 3, 4))
        i = CASES.index(method)
        for name, idx, way in ((ref, CASES.index(ref), 0), ("own exchange", i, 1)):
            comp = results.estimate(raw[:, i, 0] - raw[:, idx, way], results.resample(FITS, RESAMPLE))
            extra.append((method.title(), name, d(comp["delta"]), bound(comp), comp["lower"]))
    delay, target, _ = schedule()
    lines = []
    for group, mask in [(g, target == g) for g in GOALS] + [(str(ms) + " ms", delay == ms) for ms in DELAYS]:
        subset = after[:, :, mask].mean(axis=(1, 2, 3, 4))
        lines.append(
            (
                group,
                *(n(v) for v in subset[:, :, 0].mean(axis=0)),
                d(np.mean(subset[:, noise, 1] - subset[:, noise, 0])),
            )
        )
    if (early[..., 0] != early[..., 1]).any():
        raise ValueError("Pre-intervention assignment changed the command")
    return page(
        MARKER,
        f"The six policies faced **{total:,} physical paths** and {total * len(REPORTS) * len(CHANNELS):,} observations "
        "per policy, counting repeated views of the same paths. Only the 12 training fits are independent units "
        "for the intervals. Every pre-switch check agreed. Exchanging records changed "
        f"{100 * exchanged.mean():.2f}% of the Noisy choices after the intervention.",
        "Each number below is missed true reward on a 160 ms decision. Smaller is better. "
        "The main difference is Noisy minus the named comparison. Each row needs ten wins, "
        "a favorable paired interval and an adjusted p below 0.05.",
        table(
            ["Comparison", "Difference", "95% interval", "Wins", "Adjusted p", "Pass"],
            [
                (k, d(r["delta"]), bound(r), r["lower"], n(r["holm"]), "Yes" if r["pass"] else "No")
                for k, r in outcome.items()
            ],
        ),
        "### Did the right extra record help?",
        "Benefit is the cost with the records exchanged minus the cost with the correct ones. "
        "Positive means the right record helped. Each row averages the same physical paths. "
        "The two menu-only controls still read the ordinary correction in the forecasts.",
        table(
            ["Method", "All", *CHANNELS, "Exchanged", "Benefit"],
            [
                (
                    name,
                    n(generic[i, 0]),
                    *(n(v) for v in by_channel[:, i, 0]),
                    n(generic[i, 1]),
                    d(generic[i, 1] - generic[i, 0]),
                )
                for i, name in enumerate(label)
            ],
        ),
        "### When did a change in report quality matter?",
        "The zero-report row is the pre-switch control. The four channel columns show cost for Noisy. "
        "The benefit columns compare its own and exchanged records separately by **current** reliability. "
        "An early benefit can reverse later. There is no cue at the switch.",
        table(
            ["Reports", *CHANNELS, "Clean benefit", "Unreliable benefit"],
            [
                (
                    age,
                    *(n(v) for v in row[:, noise, 0]),
                    *(d((row[g::2, noise, 1] - row[g::2, noise, 0]).mean()) for g in range(2)),
                )
                for age, row in zip(REPORTS, by_age, strict=True)
            ],
        ),
        "### Did unreliable reports change which forecast won?",
        "This diagnostic was added after the pooled scores were available. Keep each menu fixed. "
        "Use only menus where Original and Prior chose different commands. Score that menu twice, "
        "once with the records of the observer currently receiving clean reports and once with the records "
        "of its counterpart receiving unreliable reports. Each pair shares all reports before the switch. "
        "Either record can be inconsistent with the menu when exchanged.",
        "Clean and unreliable show how often the scorer chose Original’s command. Change is unreliable minus "
        "clean in percentage points, with a descriptive paired interval. The last column gives the change "
        "in choosing Prior. The remaining choices go to third commands. Menus qualify individually. "
        "We score each qualifying menu with both records, then average the rates over fits.",
        table(
            ["Scorer", "Reports", "Menus", "Clean", "Unreliable", "Change", "95% interval", "Prior change"],
            shifts,
            left=2,
        ),
        "For context, here are the same cost comparisons for the endpoint-trained Rank and Noisy. "
        "These use all post-switch menus, including agreements. The Rank comparisons are exploratory. "
        "The prespecified tests above remain unchanged.",
        table(["Scorer", "Against", "Cost change", "95% interval", "Wins"], extra, left=2),
        "### What happens without exchanging any records?",
        f"On {comparable:,} of {possible:,} post-switch pairs, the corrected forecast selected the same "
        "command in both channels and the initial forecast chose a different one. Within this subset the two "
        "competing commands, movements and true payoffs are identical. We kept both the records and the "
        "forecast scores native to each channel. These percentages show how often the controller picked "
        "the corrected command. Differences use percentage points. The subset is selected by agreement "
        "after the intervention and cannot estimate a population effect. Even the menu-only rules can "
        "respond because the magnitudes of their forecast scores still change.",
        table(
            ["Scorer", "Clean", "Unreliable", "Change", "95% interval", "Fits with a drop"],
            [
                (
                    case,
                    f"{100 * a:.2f}%",
                    f"{100 * b:.2f}%",
                    f"{change['delta']:+.2f}",
                    f"[{change['low']:+.2f}, {change['high']:+.2f}]",
                    change["lower"],
                )
                for case, (a, b, change) in intact.items()
            ],
        ),
        "### Goals and delays",
        "Each row uses all four reporting channels and excludes the initial control. "
        "The last column is the benefit of the correct extra record for Noisy.",
        table(["Group", *label, "Benefit"], lines),
        "### Reproduce",
        "The [archive](data/reliability.npz) contains measured rewards for every command, selected indices "
        "with and without exchange, input digests and all twelve additional sets of weights. The "
        "[offline check](reproduce.md) recalculates the tables from the saved choices. Regenerating the "
        "observations and choices uses the training environment. The sampler follows the initial reward "
        "estimate, which can visit different states from an autonomous controller. The switched histories "
        "can conflict with information already present in the menu. The methods never see the corruption "
        "schedule or the true scores of the commands before acting.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "simulate", "publish", "check", "compare"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.phase == "train":
        train(args.device, args.resume)
    elif args.phase == "simulate":
        simulate(args.device, args.resume)
    else:
        data = package() if args.phase == "publish" else archive.arrays(FILE)
        note = PAGE.read_text().split(MARKER)[0].rstrip() + "\n\n" + report(data)
        if args.phase == "publish":
            save(FILE, data)
            PAGE.write_text(note)
        if PAGE.read_text() != note:
            raise ValueError("Stale intervention report")
        if args.phase == "compare" and str(package()["digest"]) != str(data["digest"]):
            raise ValueError("Independent simulation or fit differed")
        print(args.phase, data["digest"])


if __name__ == "__main__":
    main()
