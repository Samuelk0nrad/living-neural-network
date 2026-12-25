"""One-step meta-gradients for three existing forecast losses. Only the original recurrent weights act."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import (
    archive,
    assessment,
    cohort,
    consequence,
    effects,
    interference,
    policy,
    post,
    shortlist,
    slopes,
    statistics,
)

ROOT = cohort.FOLDER / "teaching"
ARMS = ("learned", "equal", "motor", "mean", "shuffled")
METHODS = ("parent", *ARMS)
TERMS = ("motion", "gap", "other")
STEPS = 256
BATCH = 24
META_LR = 0.03
CLIP = 0.5
AMPLIFY = 64
COLUMNS = ("reward", "motion", "gap", "total", "motor_norm", "combined_norm")


def recipe(arm, i):
    if i not in cohort.FITS or arm not in ARMS:
        raise ValueError("Unknown training schedule")
    start = 880000 + STEPS * cohort.FITS.index(i)
    clock = "motor_only" if arm == "motor" else "amplify"
    return replace(effects.schedule(clock, i, start), batch=BATCH, updates=STEPS)


def path(arm, i):
    if arm not in METHODS or i not in cohort.FITS:
        raise ValueError("Unregistered training file")
    return post.path("physics", i) if arm == "parent" else ROOT / "models" / f"{arm}-{i}.npz"


def fixed(arm, applied, index, slots):
    """Retrospective controls preserve the first neural update. Tapes never affect deployment."""
    out = np.asarray(applied, dtype=np.float32).copy()
    if arm == "equal":
        out.fill(1)
    elif arm == "motor":
        out.fill(0)
    elif arm == "mean":
        out[1:] = out[1:].mean(0, dtype=np.float64)
    elif arm == "shuffled":
        rng = np.random.default_rng(883100 + index)
        for k in range(1, slots + 1):
            order = np.arange(k, len(out), slots)
            out[order] = out[rng.permutation(order)]
    else:
        raise ValueError("Unregistered control")
    return out


def weighted(vectors, weights, scale):
    """The ordinary amplified gradient corresponds to (1,1,1), even for nonzero gap."""
    _, motor, motion, gap, total, _ = vectors.unbind()
    a, b, c = weights.unbind()
    return motor + scale * (a * motion + b * AMPLIFY * gap + c * (total - motion - gap))


def step(theta, grad, moments, number, rate):
    """Differentiable clipped AdamW update. Only this update receives credit from the next batch."""
    import torch

    if number < 1:
        raise ValueError("Optimizer step starts at one")
    m, v = moments
    norm = torch.linalg.vector_norm(grad)
    g = grad * torch.clamp(CLIP / (norm + 1e-6), max=1)
    m = m.lerp(g, 0.1)
    v = 0.999 * v + 0.001 * g.square()
    # Avoid an undefined 0 times infinity at unused coordinates. A positive
    # epsilon outside sqrt in the forward pass alone does not ensure this.
    positive = v > 0
    root = torch.where(positive, v, torch.ones_like(v)).sqrt()
    denominator = torch.where(positive, root, torch.zeros_like(root)) / math.sqrt(1 - 0.999**number) + 1e-8
    out = theta * (1 - rate * 0.01) - (rate / (1 - 0.9**number)) * m / denominator
    return out, (m.detach(), v.detach()), norm.detach()


def optimize(net, cfg, control=None, *, measure=None):
    """Each batch supplies fresh outer feedback, then does its own ordinary learning."""
    import torch
    from torch.nn.utils import parameters_to_vector, vector_to_parameters

    if (
        cfg.variety != 4
        or cfg.fast != 1
        or cfg.availability != 1
        or cfg.cost
        or cfg.clock not in ("amplify", "motor_only")
    ):
        raise ValueError("The matched gradients require full-rate variety 4")
    layouts = cfg.shapes()
    theta = parameters_to_vector(net.parameters()).detach()
    moments = (torch.zeros_like(theta), torch.zeros_like(theta))
    logits = torch.zeros(3, requires_grad=True)
    optimizer = torch.optim.Adam([logits], lr=META_LR, foreach=False)
    previous = None
    applied, meta, history = [], [], []
    if control is not None and np.shape(control) != (cfg.updates, 3):
        raise ValueError("Missing or incompatible fixed weights")
    for j in range(cfg.updates):
        layout = layouts[j % len(layouts)]
        if measure is None:
            vectors, _, values = interference.gradients(net, cfg, interference.draw(cfg, layout, cfg.stream + j))
        else:
            vectors, _, values = measure(net, cfg, layout, cfg.stream + j)
        if previous is not None:
            # vectors[0] is the raw derivative of minus reward at the NEW
            # parameters. This batch was independent of the last update.
            (direction,) = torch.autograd.grad(previous, logits, grad_outputs=vectors[0])
            if not torch.isfinite(direction).all():
                raise FloatingPointError("Nonfinite derivative through optimizer")
            meta.append(direction.tolist())
            logits.grad = direction
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        weights = 3 * logits.softmax(0) if control is None else torch.as_tensor(control[j])
        g = weighted(vectors, weights, cfg.auxiliary)
        rate = cfg.lr * (0.55 + 0.45 * math.cos(math.pi * j / cfg.updates))
        candidate, moments, norm = step(theta, g, moments, j + 1, rate)
        if not torch.isfinite(candidate).all():
            raise FloatingPointError("Nonfinite neural update")
        previous = candidate if control is None else None
        theta = candidate.detach()
        vector_to_parameters(theta, net.parameters())
        applied.append(weights.detach().tolist())
        history.append([*values.tolist(), float(vectors[1].norm()), float(norm)])
    return {"applied": applied, "derivatives": meta, "history": history}


def source(arm, i):
    return {
        "parent": archive.digest(path("parent", i)),
        "arm": arm,
        "terms": list(TERMS),
        "columns": list(COLUMNS),
        "outer_lr": META_LR,
        "clip": CLIP,
        "gap_factor": AMPLIFY,
        "schedule": archive.digest(path("learned", i)) if arm in ("mean", "shuffled") else None,
    }


def design_control(arm, i, cfg):
    if arm == "learned":
        return None
    data = np.ones((cfg.updates, 3), np.float32)
    if arm in ("mean", "shuffled"):
        data = np.asarray(model("learned", i)[1]["applied"])
    return fixed(arm, data, cohort.FITS.index(i), len(cfg.shapes()))


def model(arm, i):
    if arm == "parent":
        return post.check(path(arm, i), "physics", i), None
    cfg = recipe(arm, i)
    net, info = policy.load(path(arm, i))
    if (
        info["recipe"] != asdict(cfg)
        or info["source"] != source(arm, i)
        or info["step"] != cfg.updates
        or np.shape(info["applied"]) != (cfg.updates, 3)
        or np.shape(info["history"]) != (cfg.updates, len(COLUMNS))
        or np.shape(info["derivatives"]) != ((cfg.updates - 1, 3) if arm == "learned" else (0,))
        or not all(np.isfinite(info[k]).all() for k in ("applied", "derivatives", "history"))
    ):
        raise ValueError("Invalid training checkpoint or parent")
    weights = np.asarray(info["applied"])
    if arm == "learned":
        if np.any(weights < 0) or not np.allclose(weights.sum(1), 3, rtol=0, atol=5e-7) or not np.all(weights[0] == 1):
            raise ValueError("Invalid learned weights")
    else:
        np.testing.assert_array_equal(weights, design_control(arm, i, cfg))
    return net, info


def fit(task):
    """Run on a single CPU thread per process. A replay writes only temporary files."""
    import torch

    arm, i, resume, replay = task
    torch.set_num_threads(1)
    cfg = recipe(arm, i)
    target = path(arm, i)
    model("parent", i)
    if replay or target.exists():
        model(arm, i)
        if not replay:
            if resume:
                return
            raise ValueError(f"Existing checkpoint at {target}")
    net = interference.network(path("parent", i))
    control = design_control(arm, i, cfg)
    info = optimize(net, cfg, control)
    info.update(source=source(arm, i), recipe=asdict(cfg), step=cfg.updates)
    data = {name: p.detach().numpy() for name, p in net.state_dict().items()}
    # A stable metadata serialization and archive order make even a byte
    # comparison possible after repeating the complete optimizer sequence.
    data["meta"] = json.dumps(info, allow_nan=False, sort_keys=True)
    if replay:
        with TemporaryDirectory() as folder:
            repeat = Path(folder) / target.name
            archive.output(repeat, **data)
            if archive.digest(repeat) != archive.digest(target):
                raise ValueError(f"Training replay changed {arm} {i}")
    else:
        archive.output(target, **data)
        model(arm, i)
    print("Retrained" if replay else "Trained", arm, i, flush=True)


def survey(i):
    first = 890000 + cohort.FITS.index(i) * cohort.LIVES
    return effects.Survey(
        METHODS,
        tuple(path(k, i) for k in METHODS),
        tuple(range(first, first + cohort.LIVES)),
        ("online", *(recipe(k, i).clock for k in ARMS)),
    )


def trial(i):
    return ROOT / "trials" / f"comparisons-{i}.npz"


def read(i):
    with np.load(trial(i), allow_pickle=False) as data:
        raw = dict(data)
    slopes.unpack(raw, survey(i))
    return raw


def evaluate(fits, jobs, *, resume, replay):
    for i in fits:
        for arm in METHODS:
            model(arm, i)
        target = trial(i)
        if replay or target.exists():
            previous = read(i)
            if not replay:
                if resume:
                    continue
                raise ValueError("Existing comparison")
        rows = slopes.collect(survey(i), jobs)
        if replay:
            consequence.compare(rows, previous)
        else:
            archive.output(target, **rows)
            read(i)
        print("Replayed" if replay else "Recorded", "teaching", i, flush=True)


def validate():
    inventory = set()
    for i in cohort.FITS:
        for arm in METHODS:
            model(arm, i)
            inventory.add(path(arm, i))
        read(i)
        inventory.add(trial(i))
    if {p for p in inventory if ROOT in p.parents} != set(ROOT.rglob("*.npz")):
        raise ValueError("Check teaching measurements")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def block(i):
    data = read(i)
    closed = slopes.summarize(data, survey(i))
    control = {}
    for arm, q in closed.items():
        control[arm] = {
            "mean": q["control"],
            "transfer": q["transfer"],
            "bodies": {**q["bodies"], **q["extra"]},
            "motion": float(np.mean([m["error"] for m in q["common_sensor"]])),
        }
    schedule = model("learned", i)[1]
    return control, shortlist.block(data), assessment.block(data), schedule


def summarize(blocks):
    if len(blocks) != len(cohort.FITS) or any(set(row[0]) != set(METHODS) for row in blocks):
        raise ValueError("Missing or unpaired teaching results")
    trials, ranks, beliefs, learning = zip(*blocks, strict=True)
    schedule = np.array([row["applied"] for row in learning], float)
    derivative = np.array([row["derivatives"] for row in learning], float)
    if schedule.shape != (len(cohort.FITS), STEPS, 3) or derivative.shape != (len(cohort.FITS), STEPS - 1, 3):
        raise ValueError("Invalid training schedule length")
    by_step = schedule.mean(0)
    by_fit = schedule.mean(1)

    def values(k, field):
        return np.array([trial[k][field] for trial in trials])

    ranking = shortlist.summarize(ranks)
    accuracy = assessment.summarize(beliefs)
    records = {}
    for k in METHODS:
        records[k] = {
            **{f: float(values(k, f).mean()) for f in ("mean", "transfer", "motion")},
            "bodies": consequence.means([trial[k]["bodies"] for trial in trials]),
            "blocks": values(k, "mean").tolist(),
            "choice": {s: consequence.means(ranking[k][s]["lags"]) for s in ("actor", "parent")},
            "belief": consequence.means([v["probability"] for v in accuracy[k]["lags"].values()]),
        }
    tests = {
        k: {f: statistics.effect(values("learned", f), values(k, f)) for f in ("mean", "transfer", "motion")}
        for k in ("equal", "motor", "mean", "shuffled", "parent")
    }
    terms = {
        k: {
            "first": float(by_step[:64, j].mean()),
            "last": float(by_step[-64:, j].mean()),
            "mean": float(by_fit[:, j].mean()),
            "min": float(by_fit[:, j].min()),
            "max": float(by_fit[:, j].max()),
            "mean_abs_derivative": float(abs(derivative[..., j]).mean()),
        }
        for j, k in enumerate(TERMS)
    }
    return {
        "records": records,
        "tests": tests,
        "terms": terms,
        "steps": by_step.tolist(),
        "weights": by_fit.tolist(),
        "shortlist": ranking,
        "assessment": accuracy,
    }


def summary():
    return summarize([block(i) for i in cohort.FITS])


def results(study):
    from .tables import estimate, number, table

    def name(k):
        return k.capitalize()

    records = study["records"]
    parts = [
        "# Can later control teach us which predictions matter?",
        "[Design and limits](teaching-design.md) · [Prediction and action](consequences.md) · [Overview](README.md)",
        "Each of twelve trained parents starts five matched training schedules. Each schedule has 256 updates. Learned adjusts three multipliers using returns on the next batch of generated worlds. The 255 observed effects reach back one optimizer step each. The deployed recurrent model has the same size and inputs in every condition.",
        "## Real control",
        "One action every 40 ms, two motor delays, 96 fresh starts per body and delay. The seven primary bodies and four additional bodies receive separate averages. Motion is the error on the same parent histories. Lower error is better.",
        table(
            "Training|Primary|Additional|Motion error",
            ((name(k), number(r["mean"]), number(r["transfer"]), number(r["motion"], 6)) for k, r in records.items()),
        ),
        "### Learned minus each comparison",
        "Brackets show descriptive 95% paired bootstrap intervals over training runs. Positive counts refer to primary reward only. The original parent gives a reference before any further training.",
        table(
            "Comparison|Primary difference|Positive|Additional difference|Motion error difference",
            (
                (
                    name(k),
                    estimate(q["mean"]),
                    str(q["mean"]["positive"]) + "/12",
                    estimate(q["transfer"]),
                    estimate(q["motion"], 6),
                )
                for k, q in study["tests"].items()
            ),
        ),
        "## How training changed",
        "Every row reports an applied multiplier. Gap already multiplies the explicit gap loss by 64. Other includes the squared level error, which also teaches action differences. The range covers the twelve run means. The last column measures the size of the next batch's gradient with respect to the corresponding logit.",
        table(
            "Prediction|First 64|Last 64|Overall|Smallest run mean|Largest run mean|Mean absolute gradient",
            (
                (
                    name(k),
                    *(number(row[f]) for f in ("first", "last", "mean", "min", "max")),
                    number(row["mean_abs_derivative"], 8),
                )
                for k, row in study["terms"].items()
            ),
        ),
        "## Which actions appear best?",
        "Each probe starts seven actions at the same state and measures four successive rewards. Order weights pairs by the size of their reward difference. Top two restricts that calculation to the best actual pair. Change is the reward difference from following the highest forecast instead of the direct command at that decision. These diagnostic substitutions never choose the live command.",
    ]
    for scope, title in (
        ("parent", "Same histories and continuation under the parent"),
        ("actor", "Each controller on its own visits"),
    ):
        parts.extend(
            [
                "### " + title,
                table(
                    "Training|Order|Top two|Lost before final pair|Lost at final choice|Change|Available",
                    (
                        (
                            name(k),
                            *(
                                number(r["choice"][scope][f], 6)
                                for f in ("all", "top", "shortlist", "final", "gain", "best")
                            ),
                        )
                        for k, r in records.items()
                    ),
                ),
            ]
        )
    parts.extend(
        [
            "## Does the model know when its command will win?",
            "Win compares the direct command with a uniformly sampled alternative at the training horizon. The parent and Motor use the earlier 40 ms question, with Motor receiving no further forecast supervision. The other rows use 160 ms. Brier is squared error on probabilities. Lower is better. The body baseline estimates a constant on other starts. Reassigned minus actual tests whether a prediction contains information specific to that visit.",
            table(
                "Training|Horizon in ms|Predicted|Observed|Brier|Body baseline|Reassigned minus actual",
                (
                    (
                        name(k),
                        study["assessment"][k]["ms"],
                        *(number(r["belief"][f], 6) for f in ("p", "win", "brier", "body_brier", "shuffle")),
                    )
                    for k, r in records.items()
                ),
            ),
            "The training weights are a choice among existing questions. They do not establish that the controller can invent useful questions or decide when it should think longer. Mean and Shuffled reuse the learned schedule retrospectively. See the [complete paired measurements](data/evidence.json) for differences by delay and training run.",
        ]
    )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "retrain", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or len(args.fits) != len(set(args.fits)) or (args.arms and len(args.arms) != len(set(args.arms))):
        parser.error("Use positive process counts and non-repeated training files")
    if args.train or args.retrain:
        with ProcessPoolExecutor(args.jobs) as pool:
            for arm in ARMS:
                if not args.arms or arm in args.arms:
                    list(pool.map(fit, [(arm, i, args.resume, args.retrain) for i in args.fits]))
    else:
        if args.arms:
            parser.error("Evaluate all methods on the same starts")
        evaluate(args.fits, args.jobs, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
