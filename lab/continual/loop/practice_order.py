"""Short branches from Lag training to measure the immediate effects of practice order."""

import argparse
import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import archive, cohort, coverage

ROOT = cohort.FOLDER / "practice-order"
FILE = ROOT / "visits.npz"
FITS = coverage.FITS[:4]
STARTS = (0, 8, 16, 24)
ORDERS = ("rig-first", "ordinary-first")
STAGES = (0, 4, 8)
PROBE_STREAM = 1534321
ROWS = 16
RIG = np.arange(16) % 8 < 4


def draws(start, order):
    """Keep the original draw number and layout even when a window moves."""
    if start < 0 or start % 8 or order not in ORDERS:
        raise ValueError("Expected a complete Lag group and a known order")
    slots = tuple(range(start, start + 8))
    return slots if order == ORDERS[0] else slots[4:] + slots[:4]


def rate(cfg, position):
    # This is the original 1,024-step cosine, evaluated at the actual optimizer step.
    return cfg.lr * (0.55 + 0.45 * math.cos(math.pi * (position / cfg.updates)))


def probe_recipe(cfg):
    return replace(cfg, stream=PROBE_STREAM + FITS.index(cfg.seed), batch=ROWS, auxiliary=0.0)


def metadata(*, smoke=False):
    fits = FITS[:1] if smoke else FITS
    starts = STARTS[:1] if smoke else STARTS
    recipes = [coverage.schedule("lag", i) for i in fits]
    for i in fits:
        coverage.model("parent", i)
    return {
        "fits": fits,
        "starts": starts,
        "orders": ORDERS,
        "stages": STAGES,
        "parents": [archive.digest(coverage.path("parent", i)) for i in fits],
        "recipes": [json.dumps(asdict(cfg), sort_keys=True) for cfg in recipes],
        "setting": json.dumps(coverage.setting("lag"), sort_keys=True),
        "threads": 1 if smoke else coverage.THREADS,
        "optimizer": "AdamW, fused=False, clip=0.5",
        "draws": [[draws(start, k) for k in ORDERS] for start in starts],
        "rates": [rate(recipes[0], j) for j in range(starts[-1] + 8)],
        "probe_seeds": [100000 * probe_recipe(cfg).stream + np.arange(len(RIG)) for cfg in recipes],
        "probe_rig": RIG,
        "probe_rows": ROWS,
        "measure": "Mean reward per row over each 64-tick window before fees",
    }


def initialize(cfg):
    import torch

    from .cell import Loop

    net = Loop(cfg.width, attention=bool(cfg.attention), change=cfg.change)
    with np.load(coverage.path("parent", cfg.seed), allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
    return net, torch.optim.AdamW(net.parameters(), lr=cfg.lr, fused=False)


def fingerprint(net, optimizer):
    """Include the moment tensors and update count as well as the actual parameters."""
    h = hashlib.sha256()
    for p in net.parameters():
        state = optimizer.state.get(p, {})
        h.update(p.detach().numpy().tobytes())
        if state:
            for key in ("step", "exp_avg", "exp_avg_sq"):
                h.update(state[key].numpy().tobytes())
    return h.hexdigest()


def windows(net, cfg):
    from .rigs import Windows

    # One instance per layout just as in train.fit. All four rig draws of a
    # life must use the same instance, including when its order is reversed.
    sizes = cfg.batches()
    batches = {
        (s, m, v): Windows(net, replace(cfg, sensors=s, motors=m, variety=v), coverage.setting("lag"))
        for s, m, v in dict.fromkeys(sizes)
    }
    return tuple(batches[shape] for shape in sizes)


def probe(net, cfg):
    """Evaluate the same independent worlds at every checkpoint, under the practice clock."""
    import torch

    from . import online

    scores = []
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        for j, batch in enumerate(windows(net, probe_recipe(cfg))):
            env, entry = batch.draw(j)
            # Ordinary windows start fresh. The rig carries the entire state,
            # including the previous action, until the fourth window ends.
            if env is batch.rig:
                keep = []
                _, _, returns, _ = online.trajectory(
                    net, env, batch.cfg, price=env.price, draws=env.draws, entry=entry, record=keep.append
                )
                batch.entry = keep[0] if j % 4 != 3 else None
            else:
                _, _, returns, _ = online.trajectory(net, env, batch.cfg)
            scores.append(returns[..., 0].mean(0).numpy())
    return np.stack(scores)


def branch(net, optimizer, cfg, start, order):
    """Mutate just this branch. AdamW sees step position, the simulator sees draw ID."""
    import torch

    batches = windows(net, cfg)
    scores, states = [], []
    for position, j in enumerate(draws(start, order), start):
        batches[j % len(batches)](j)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = rate(cfg, position)
        optimizer.step()
        if (position + 1) % 4 == 0:
            scores.append(probe(net, cfg))
            states.append(fingerprint(net, optimizer))
    return scores, states


def run(cfg, starts):
    """Only the normal Lag trajectory supplies subsequent branch points."""
    import torch

    scores, states = [], []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        net, optimizer = initialize(cfg)
        before = probe(net, cfg)
        for step, start in enumerate(starts):
            if start != 8 * step:
                raise ValueError("The normal trajectory must start at zero and continue without gaps")
            # Copy as one object graph so the second AdamW refers to the
            # cloned weights and keeps independent first and second moments.
            other = deepcopy((net, optimizer))
            values, hashes = [], []
            for order, pair in zip(ORDERS, ((net, optimizer), other), strict=True):
                initial = fingerprint(*pair)
                visits, digests = branch(*pair, cfg, start, order)
                values.append([before, *visits])
                hashes.append([initial, *digests])
            scores.append(values)
            states.append(hashes)
            before = values[0][-1]
    return np.asarray(scores), np.asarray(states)


def check(scores, states, *, smoke=False):
    shape = (1, 1) if smoke else (len(FITS), len(STARTS))
    axes = (*shape, len(ORDERS), len(STAGES))
    if (
        scores.shape != (*axes, len(RIG), ROWS)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
        or np.max(np.abs(scores)) > 1
        or states.shape != axes
        or states.dtype.kind != "U"
        or any(not re.fullmatch("[a-f0-9]{64}", s) for s in states.flat)
    ):
        raise ValueError("Invalid practice-order measurements or state digests")
    for data in (scores, states):
        if not np.array_equal(data[:, :, 0, 0], data[:, :, 1, 0]) or not np.array_equal(
            data[:, :-1, 0, 2], data[:, 1:, 0, 0]
        ):
            raise ValueError("Branches differ at entry or the next group did not continue from Lag")


def read(file=FILE, *, smoke=False):
    meta = metadata(smoke=smoke)
    with np.load(file, allow_pickle=False) as z:
        if set(z) != {*meta, "scores", "states"} or any(not np.array_equal(z[k], v) for k, v in meta.items()):
            raise ValueError("Changed practice schedule, initial weights or held-out worlds")
        scores, states = z["scores"], z["states"]
    check(scores, states, smoke=smoke)
    return scores, states


def validate():
    if set(ROOT.rglob("*.npz")) != {FILE}:
        raise ValueError("Unexpected practice-order files")
    read()
    return {str(FILE.relative_to(cohort.FOLDER)): archive.digest(FILE)}


def collect(file=FILE, *, replay=False, smoke=False):
    import torch

    if smoke and file.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Smoke results belong outside the study folder")
    if file.exists() and not replay:
        raise FileExistsError(file)
    expected = read(file, smoke=smoke) if replay else None
    meta = metadata(smoke=smoke)
    torch.set_num_threads(meta["threads"])
    torch.set_flush_denormal(True)
    rows = []
    for i in meta["fits"]:
        rows.append(run(coverage.schedule("lag", i), meta["starts"]))
        print("Finished order branches", i, flush=True)
    scores, states = (np.stack(v) for v in zip(*rows, strict=True))
    check(scores, states, smoke=smoke)
    if replay:
        np.testing.assert_array_equal(scores, expected[0])
        np.testing.assert_array_equal(states, expected[1])
    else:
        archive.output(file, scores=scores, states=states, **meta)
        read(file, smoke=smoke)


def summary(scores=None):
    if scores is None:
        scores, _ = read()
    result = {}
    for name, mask in (("rig", RIG), ("ordinary", ~RIG)):
        # Aggregate across windows and rows before pairing at each branch point.
        values = scores[..., mask, :].mean((-2, -1), dtype=np.float64)
        normal, reverse = values[:, :, 0], values[:, :, 1]
        changes = {
            "rig_first": normal[..., 1] - normal[..., 0],
            "ordinary_first": reverse[..., 1] - reverse[..., 0],
            "ordinary_after_rig": normal[..., 2] - normal[..., 1],
            "rig_after_ordinary": reverse[..., 2] - reverse[..., 1],
            "order": normal[..., 2] - reverse[..., 2],
        }
        result[name] = {
            k: {
                "mean": float(x.mean()),
                "by_fit": x.mean(1).tolist(),
                "up": int((x.mean(1) > 0).sum()),
                "by_start": x.mean(0).tolist(),
                "later_mean": float(x[:, 1:].mean()),
                "later_sd": float(x[:, 1:].std(ddof=1)),
            }
            for k, x in changes.items()
        }
        # A negative average second step could occur on different branch points
        # than the gains. Count losses on the very same worlds and trajectory.
        own = normal if name == "rig" else reverse
        gained = own[..., 1] > own[..., 0]
        result[name]["paired"] = {
            "gained": int(gained.sum()),
            "reduced": int((gained & (own[..., 2] < own[..., 1])).sum()),
            "erased": int((gained & (own[..., 2] <= own[..., 0])).sum()),
        }
    return result


def results(study):
    from .tables import number, table

    effects = {
        "rig_first": "Rig first",
        "ordinary_first": "Ordinary first",
        "ordinary_after_rig": "Ordinary after rig",
        "rig_after_ordinary": "Rig after ordinary",
        "order": "Final, rig first minus ordinary first",
    }
    rig, ordinary = study["rig"], study["ordinary"]

    def effect(row):
        return number(row["mean"], 6), f"{row['up']}/{len(FITS)}"

    return (
        "\n\n".join(
            [
                "# Can four updates undo recent gains on other worlds?",
                "[Physical practice](coverage-design.md) · [Refinements](refinement-design.md)",
                (
                    "We restarted from Long Changing with Lag's fresh optimizer. At steps 0, 8, 16 and 24 we copied both "
                    "the weights and AdamW moments. One branch took four rig updates followed by four ordinary updates. "
                    "The other reversed these groups using the same draws and layouts. The learning rate followed update "
                    "position along the original 1,024-step schedule. Only the rig-first branch continued."
                ),
                (
                    "Each check started with fresh evaluation memory on the same independent generated worlds within a fit. "
                    "Two batches of 16 rigs ran for four consecutive 64-tick windows each. Eight ordinary batches of 16 "
                    "used one window each. We measured mean reward before fees under the training schedule for delivery "
                    "and requests. A different command can change the next state, even with identical random draws."
                ),
                (
                    "The first four rows measure change during the named group. The last compares both endpoints after "
                    "the same eight updates. Each fit averages four related branch points. Positive values in the final "
                    "row favor the original order."
                ),
                table(
                    "Update or contrast|On rigs|Fits up|On ordinary worlds|Fits up",
                    [[label, *effect(rig[k]), *effect(ordinary[k])] for k, label in effects.items()],
                ),
                "## How much happens at the optimizer restart?",
                (
                    "The first fork starts with empty AdamW moments. All three later forks inherit them. "
                    "Each column below averages changes on ordinary worlds across the four parents. "
                    "Later columns summarize all twelve observations from steps 8, 16 and 24. "
                    "The standard deviation measures spread among related updates, not uncertainty in the mean."
                ),
                table(
                    "Update or contrast|Step 0|Step 8|Step 16|Step 24|Later mean|Later SD",
                    [
                        [
                            label,
                            *(
                                number(x, 6)
                                for x in (*ordinary[k]["by_start"], ordinary[k]["later_mean"], ordinary[k]["later_sd"])
                            ),
                        ]
                        for k, label in effects.items()
                    ],
                ),
                (
                    "The split by position was suggested after inspecting the original results. "
                    "Elapsed steps, starting weights and training worlds also differ across columns. "
                    "A direct test must change how training restarts while leaving the examples in the same order."
                ),
                "## Did the same gains survive?",
                (
                    "For each family, look at the branch that practised it first. Count the times its own reward "
                    "improved, then check those same gains after the other family. A loss back to the initial score "
                    "or below counts as fully erased. These 16 branch points share four training histories."
                ),
                table(
                    "Practised first|Initial gains|Then reduced|Of which fully erased",
                    [
                        [label, *(row["paired"][k] for k in ("gained", "reduced", "erased"))]
                        for label, row in (("Rigs", rig), ("Ordinary", ordinary))
                    ],
                ),
                (
                    "We selected the branches with gains after observing their scores. Small upward fluctuations can "
                    "therefore look like forgetting when the next score returns to its usual level. The counts alone "
                    "cannot distinguish interference from regression to the mean."
                ),
                "## Effect of order on each parent",
                table(
                    "Fit|Rigs|Ordinary worlds",
                    [[i, *(number(g["order"]["by_fit"][j], 6) for g in (rig, ordinary))] for j, i in enumerate(FITS)],
                ),
                (
                    "This is a short diagnostic of the training distribution. It includes the effect of optimizer momentum "
                    "and changing learning rates. It cannot establish long-term forgetting or transfer to a new body."
                ),
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--collect", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--file", type=Path, default=FILE)
    parser.add_argument("--smoke", action="store_true", help="Run both orders of one group from fit 1240 on one CPU")
    args = parser.parse_args()
    collect(args.file, replay=args.replay, smoke=args.smoke)


if __name__ == "__main__":
    main()
