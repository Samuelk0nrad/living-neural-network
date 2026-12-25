"""Measure search quality separately from scoring quality on frozen generated visits."""

import argparse
from itertools import product

import numpy as np

from .. import worlds
from ..data import SHAPES
from ..trust import generate, integrated, scenes
from . import dataset, refine, spec

STREAM = 11161
PORT_STREAM = 11162
PORTS = (2, 4, 8, 16)
LAYOUTS = (*SHAPES, *((6, m) for m in PORTS))
FITS = (1001, 1002, 1003, 1004)
COUNT = 32
NAMES = ("baseline", *refine.CASES)
RULES = (*NAMES, *("shuffled-" + case for case in refine.CASES))
FILE = spec.DATA / "refine.npz"
PAGE = spec.ROOT / "refine.md"
MARKER = "## Measured results"


class Fan(integrated.Scene):
    """Matched mechanics and sensing with nested, equally spaced motor axes."""

    @staticmethod
    def batch(rng, count, *, motors, **kwargs):
        # Generate every unit of the same sixteen-port body before masking axes.
        return integrated.Scene.batch(rng, count, motors=max(PORTS), **kwargs)

    def __init__(self, rng, family, motors):
        if motors not in PORTS or family not in worlds.FAMILIES:
            raise ValueError("Unexpected motor layout or physics family")
        # Keep the six-sensor observation and goal machinery exactly as in the training generator.
        super().__init__(rng, COUNT, SHAPES.index((6, 2)), family)
        body = self.body
        width = body.motors
        # Signs are independent, so sort the underlying axes modulo a half turn.
        phase = np.arctan2(body._axes[:, 1], body._axes[:, 0]) % np.pi
        first = rng.integers(width, size=(COUNT // 2, 1)).repeat(2, axis=0)
        axis = (first + np.arange(motors) * (width // motors)) % width
        selected = np.take_along_axis(phase.argsort(1), axis, axis=1)
        # Restore the original anonymous wire order. The weak motor is the same physical axis across widths.
        ordered = selected.copy()
        ordered.sort(axis=1)
        self.motor = (ordered == selected[:, :1]).argmax(axis=1)
        body._axes = np.take_along_axis(body._axes, ordered[:, None], axis=2) * np.sqrt(width / motors)
        body._gain = np.take_along_axis(body._gain, ordered, axis=1)
        body.motors = motors


def _candidates(probes, forecasts, scores, noise, permutation):
    """Keep control and each alternative on the same initial probes and noise."""
    base = noise[:, : noise.shape[1] // 2]
    base = base * np.max(abs(base), axis=-1, keepdims=True)
    shuffled = np.take_along_axis(scores, permutation, axis=1)
    groups = [np.concatenate((base, -base), axis=1)]
    for values in (scores, shuffled):
        for case in refine.CASES:
            groups.append(refine.propose(case, probes, forecasts, values, noise))
    return np.concatenate(groups, axis=1)


def _menus(prefix, suffix):
    """One copy of the retained nine and one block of additional commands per rule."""
    n = len(prefix)
    early = np.broadcast_to(prefix[:, None], (n, len(RULES), *prefix.shape[1:]))
    late = suffix.reshape(n, len(RULES), -1, *suffix.shape[2:])
    return np.concatenate((early, late), axis=2)


def _audit(agent, world, rule, menu, private):
    n, k = menu.shape[:2]
    width = k - 9
    m = world.body.motors
    first = [0, 1, 2, 3, 4, *(k // 2 + i for i in range(1, 5))]
    probes = agent.actions[:, first].cpu().numpy()
    old = menu[:, first]
    stage = np.zeros((n, 21, 5))
    stage[:, :9] = old
    scores = rule.scores(agent.history, stage)[:, :9]
    noise = private.uniform(-1, 1, (n // 2, width, m)).repeat(2, axis=0)
    order = private.random((n // 2, 9)).argsort(axis=1).repeat(2, axis=0)
    added = _candidates(probes, old[..., 1:], scores, noise, order)

    # Amortize the offline comparison across methods, preserving each independent ranking context.
    state = (agent.actions, agent.menu, agent.fit, agent.first)
    try:
        extra = agent.forecast(added)[:, : added.shape[1]]
    finally:
        agent.actions, agent.menu, agent.fit, agent.first = state
    all_menus = _menus(old, extra)
    padded = np.zeros((n, len(RULES), 21, 5))
    padded[:, :, :k] = all_menus
    final = rule.scores(agent.history.repeat(len(RULES), axis=0), padded.reshape(-1, 21, 5))
    final = final.reshape(n, len(RULES), 21)[:, :, :k]
    winner = final.argmax(2)
    retained = final[:, :, :9].argmax(2)
    margin = final[:, :, 9:].max(2) - final[:, :, :9].max(2)

    # Measure only after the selections are fixed. No alternative reward changes the visitor.
    all_commands = np.concatenate((probes, added), axis=1)
    copied = world.fork(np.arange(n).repeat(all_commands.shape[1]))
    flat = all_commands.reshape(-1, m)
    y = (copied.step(flat)[2] + copied.step(flat)[2]).reshape(n, -1) / 2
    measured = _menus(y[:, :9], y[:, 9:])
    return {
        "selected": np.take_along_axis(measured, winner[..., None], axis=2)[..., 0],
        "retained": np.take_along_axis(measured, retained[..., None], axis=2)[..., 0],
        "best": measured.max(2),
        "best_probe": y[:, :9].max(1),
        "margin": margin,
        "winner": winner.astype(np.uint8),
        "delay": world.body._delay[:, 0].astype(np.uint8),
        "digest": np.array(generate.digest({"commands": all_commands, "scores": final, "labels": y})),
    }


def _visit(init, layout, slot, device):
    from ..trust.batched import BatchAgent

    stream = STREAM if layout < len(SHAPES) else PORT_STREAM
    rng = np.random.default_rng([stream, init, layout, slot])
    if stream == STREAM:
        world = integrated.Scene(rng, COUNT, layout, worlds.FAMILIES[slot])
    else:
        paired = np.random.default_rng([PORT_STREAM, init, slot])
        world = Fan(paired, worlds.FAMILIES[slot], LAYOUTS[layout][1])
    rank, _ = spec.rank(init)
    agent = BatchAgent(rank.net, world.body.observation, world.body.motors, device)
    rows = np.arange(COUNT)
    results = []
    for t in range(scenes.LENGTH):
        standard = scenes.proposals(rng, COUNT, world.body.motors, t)
        menu = agent.forecast(standard)
        driver = rank.rule.index(agent.history, menu)
        if t in scenes.CUTS:
            private = np.random.default_rng([stream, init, layout, slot, t, 1])
            results.append(_audit(agent, world, rank.rule, menu[:, : standard.shape[1]], private))
        observation, report, _ = world.step(standard[rows, driver])
        agent.observe(driver, observation, report)
    return {key: np.stack([r[key] for r in results]) for key in results[0]}


def collect(device):
    import torch

    dev = dataset.evaluate({c: {} for c in refine.CASES}, init=1000, device=device)
    data = {
        "dev_" + k: np.stack([dev[case][k] for case in NAMES], axis=1)
        for k in ("selected", "best", "gain", "predicted_gain")
    }
    data["weights"] = np.array([spec.rank(i)[1] for i in (1000, *FITS)])
    data["names"] = np.array(RULES)
    rows = []
    with torch.inference_mode():
        for init in FITS:
            for layout, slot in product(range(len(LAYOUTS)), range(len(worlds.FAMILIES))):
                rows.append(_visit(init, layout, slot, device))
            print("Finished independent refinement checks for", init, flush=True)
    for k in rows[0]:
        data[k] = np.stack([r[k] for r in rows]).reshape(
            len(FITS), len(LAYOUTS), len(worlds.FAMILIES), *rows[0][k].shape
        )
    validate(data)
    return data


def validate(data):
    dims = (len(FITS), len(LAYOUTS), len(worlds.FAMILIES), len(scenes.CUTS), COUNT)
    shapes = {k: (*dims, len(RULES)) for k in ("selected", "retained", "best", "margin", "winner")}
    shapes.update(delay=dims, best_probe=dims, digest=dims[:-1], names=(len(RULES),), weights=(len(FITS) + 1,))
    shapes.update({"dev_" + k: (4096, len(NAMES)) for k in ("selected", "best", "gain", "predicted_gain")})
    if shapes.keys() != data.keys() or any(data[k].shape != shape for k, shape in shapes.items()):
        raise ValueError("Invalid refinement archive")
    if tuple(data["names"]) != RULES or list(data["weights"]) != [spec.rank(i)[1] for i in (1000, *FITS)]:
        raise ValueError("Different methods or fitted models")
    if any(not np.isfinite(a).all() for k, a in data.items() if k not in ("names", "digest", "weights")):
        raise ValueError("Non-finite score")
    width = (19 + 2 * (np.array(scenes.CUTS) % 2))[:, None, None]
    chosen = data["winner"]
    if chosen.dtype.kind != "u" or (chosen >= width).any() or np.any((chosen >= 9) != (data["margin"] > 0)):
        raise ValueError("Winner contradicts the supplied ranks")
    if not np.isin(data["delay"], [0, 2]).all() or np.any(np.diff(data["delay"], axis=3)):
        raise ValueError("Motor delays changed across the same physical visit")
    if np.any(np.diff(data["delay"][:, len(SHAPES) :], axis=1)):
        raise ValueError("Mismatched delays on nested motor layouts")
    probe = data["best_probe"][..., None]
    if (data["selected"] > data["best"]).any() or (data["retained"] > probe).any() or (probe > data["best"]).any():
        raise ValueError("Impossible menu maximum")
    if np.any((chosen < 9) & (data["selected"] != data["retained"])):
        raise ValueError("The chosen probe received inconsistent reward")
    anchor = data["dev_selected"] - data["dev_gain"]
    if np.any(data["dev_selected"] > data["dev_best"]) or not np.allclose(anchor, anchor[:, :1], rtol=0, atol=1e-12):
        raise ValueError("Development outcomes do not share an anchor")


def _table(header, rows):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |" for row in (header, ("---", *(["---:"] * (len(header) - 1))), *rows)
    )


def report(data):
    validate(data)
    wider = {k: v[:, len(SHAPES) :] for k, v in data.items() if v.ndim >= 4}
    data = {k: v[:, : len(SHAPES)] if v.ndim >= 4 else v for k, v in data.items()}
    labels = ("Random", "Elite", "Soft", "Bounded", "Slope")
    dev_rows = []
    audit_rows = []
    margin_rows = []
    for i, method in enumerate(labels):
        dev = data["dev_selected"][:, i]
        dev_rows.append(
            (
                method,
                f"{dev.mean():.6f}",
                f"{(dev - data['dev_selected'][:, 0]).mean():+.6f}",
                f"{data['dev_best'][:, i].mean():.6f}",
                f"{data['dev_predicted_gain'][:, i].mean():+.6f}",
                f"{data['dev_gain'][:, i].mean():+.6f}",
            )
        )
        y = data["selected"][..., i]
        best = data["best"][..., i]
        delta = y - data["selected"][..., 0]
        audit_rows.append(
            (
                method,
                f"{y.mean():.6f}",
                f"{delta.mean():+.6f}",
                f"{best.mean():.6f}",
                f"{(best - y).mean():.6f}",
                f"{(y - data['selected'][..., i + 4]).mean():+.6f}" if i else "—",
                int((delta.mean(axis=(1, 2, 3, 4)) > 0).sum()) if i else "—",
            )
        )
        true = y - data["retained"][..., i]
        score = data["margin"][..., i]
        new = score > 0
        margin_rows.append(
            (
                method,
                f"{new.mean():.2%}",
                f"{(true[new] < 0).mean():.2%}",
                f"{score.clip(min=0).mean():+.6f}",
                f"{true.clip(min=0).mean():+.6f}",
                f"{true.clip(max=0).mean():+.6f}",
                f"{true.mean():+.6f}",
            )
        )

    selection = 1 + data["dev_selected"][:, 1:].mean(axis=0).argmax()
    change = data["selected"][..., selection] - data["selected"][..., 0]
    best_change = data["best"][..., selection] - data["best"][..., 0]
    cells = []
    groups = [
        *((f"Fit {init}", np.arange(len(FITS))[:, None, None, None, None] == i) for i, init in enumerate(FITS)),
        *(
            (
                f"{m} motor" if m == 1 else f"{m} motors",
                np.array([s[1] for s in SHAPES])[None, :, None, None, None] == m,
            )
            for m in (1, 2, 3)
        ),
        *((f"{20 * ticks} ms", data["delay"] == ticks) for ticks in (0, 2)),
    ]
    for label, mask in groups:
        take = np.broadcast_to(mask, change.shape)
        cells.append((label, take.sum(), f"{change[take].mean():+.6f}", f"{best_change[take].mean():+.6f}"))
    by_motor = []
    width_effects = []
    for j, m in enumerate(PORTS):
        chosen = wider["selected"][:, j]
        best = wider["best"][:, j]
        by_motor.append(
            (
                m,
                f"{chosen[..., 0].mean():.6f}",
                *(f"{(chosen[..., i] - chosen[..., 0]).mean():+.6f}" for i in range(1, len(labels))),
            )
        )
        delta = chosen[..., selection] - chosen[..., 0]
        positive = wider["margin"][:, j, ..., selection] > 0
        worse = (chosen[..., selection] - wider["retained"][:, j, ..., selection])[positive] < 0
        width_effects.append(
            (
                m,
                f"{(best[..., selection] - best[..., 0]).mean():+.6f}",
                f"{delta.mean():+.6f}",
                f"{(chosen[..., selection] - chosen[..., selection + 4]).mean():+.6f}",
                int((delta.mean(axis=(1, 2, 3)) > 0).sum()),
                f"{positive.mean():.2%}",
                f"{worse.mean():.2%}",
            )
        )
    return "\n\n".join(
        (
            MARKER,
            "### Shared development selection",
            (
                "Rank drove every generated visit. The [common evaluation](../../lab/continual/proposals/dataset.py) "
                "used 4,096 decisions from fit 1000. Each method received the same nine probes. The last two columns "
                "compare its selection with the command preferred among those nine when shown alone. The predicted "
                "difference uses the two scores inside the final menu. The true difference uses private simulator copies. "
                "Both commands are held for two 80 ms intervals. The score scale is uncalibrated."
            ),
            _table(
                ("Search", "Selected reward", "vs Random", "Best offered", "Rank difference", "True difference"),
                dev_rows,
            ),
            (
                f"**Nomination.** {labels[selection]} had the highest measured reward among the four refinements. "
                "Only the pilot determined that choice. Elite and Soft increased the density near promising regions "
                "but reduced the best available reward. Bounded raised it slightly while the selected reward fell slightly."
            ),
            "### Independent check of the search direction",
            (
                "The [audit](../../lab/continual/proposals/refine_audit.py) generated 16,384 additional decisions. Each of four "
                "pilot fits drove 32 visits on each of four layouts and four physics families. We sampled eight times per "
                "visit. For the alternatives we kept the same nine probes and supplied the *same* private second-batch "
                "noise to all methods, including Random. The standard driving action still determined the next state. "
                "The simulator forks were created only after all choices were fixed."
            ),
            _table(
                (
                    "Search",
                    "Selected reward",
                    "vs Random",
                    "Best offered",
                    "Missed",
                    "vs scrambled",
                    "Fits ahead of Random",
                ),
                audit_rows,
            ),
            (
                "Missed is the difference between the best command offered and the one selected. The scrambled comparison "
                "uses the identical search with its input scores randomly reassigned to probes. Final ranking always uses "
                "intact predictions. Slope improved the best offer more than the chosen action, leaving a larger missed "
                "reward than Random. Keeping the association between each probe and its predictions mattered."
            ),
            "### How often did the extra commands actually help?",
            (
                "For this diagnostic, recompute the preferred retained probe *in each final menu*. The extra command "
                "wins only if it outscores every retained probe. The harm rate is conditional on such a win. The last "
                "four columns average over **all** decisions. We assign zero gain and harm when Rank stays with a probe. "
                "A model can show a positive score difference while driving the real outcome down."
            ),
            _table(
                ("Search", "Extra wins", "Of wins, worse", "Rank margin", "True gains", "True losses", "Net"),
                margin_rows,
            ),
            "### Where did the nominated rule help?",
            _table(("Subset", "Decisions", "Selected vs Random", "Best vs Random"), cells),
            (
                "Subsets overlap. The two-motor layout count is doubled because both the two-sensor and six-sensor worlds "
                "have two motors. These are descriptive comparisons on four pilot fits. They cannot establish autonomous "
                "control quality, transfer to larger bodies or the reliability of repeated optimization with the model."
            ),
            "### Exploratory change in motor count",
            (
                "The four additional layouts each have 4,096 decisions and use the same pilot fits. "
                "Random gives the selected true return. The four search columns show the change from Random. "
                "Each width uses different commands so the trajectories can diverge."
            ),
            _table(("Motors", "Random", *labels[1:]), by_motor),
            f"Detailed comparison of {labels[selection]} with Random and its own scrambled-probe version. Wins count fits ahead of Random. The last two columns use the retained probes in the final menu.",
            _table(
                (
                    "Motors",
                    "Best vs Random",
                    "Selected vs Random",
                    "vs scrambled",
                    "Wins",
                    "Extra wins",
                    "Of wins, worse",
                ),
                width_effects,
            ),
        )
    )


def checked(path=FILE):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    validate(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="Run both studies and replace the saved measurements")
    mode.add_argument("--compare", action="store_true", help="Rerun all choices and compare digests with the archive")
    mode.add_argument(
        "--check", action="store_true", help="Verify saved data and reproduce the tables without training"
    )
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.publish:
        data = collect(args.device)
        tmp = FILE.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        if generate.digest(checked(tmp)) != generate.digest(data):
            raise ValueError("Changed measurements while storing the archive")
        tmp.replace(FILE)
    data = checked()
    if args.compare and generate.digest(collect(args.device)) != generate.digest(data):
        raise ValueError("Independent rerun disagrees with the saved refinement study")
    before = PAGE.read_text().split(MARKER)[0]
    text = before.rstrip() + "\n\n" + report(data) + "\n"
    if args.publish:
        PAGE.write_text(text)
    elif text != PAGE.read_text():
        raise ValueError("The refinement results need to be regenerated")
    print("Verified refinement pilot and independent audit", generate.digest(data))


if __name__ == "__main__":
    main()
