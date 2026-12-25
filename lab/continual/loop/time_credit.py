"""Re-score the same first action at four horizons on new generated practice worlds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import (
    actor_credit,
    archive,
    cohort,
    consequence,
    effects,
    interference,
    policy,
    statistics,
)

ROOT = cohort.FOLDER / "time-credit"
LAYOUTS = actor_credit.LAYOUTS
MOMENTS = (0, 16, 32)
HORIZONS = (4, 8, 16, 32)
N = 7
NEAR = 0.05
MAX_MOTORS = max(m for _, m in LAYOUTS)
CFG = effects.schedule("amplify")
POLICIES = ("sent", "uniform", "challenger", "forecast", *(f"best{h}" for h in HORIZONS))
FIELDS = ("gain", "regret", "upside", "harm", "worse", "best", "near")


def seeds(i):
    start = 946400 + len(LAYOUTS) * cohort.FITS.index(i)
    return tuple(range(start, start + len(LAYOUTS)))


def trial(i):
    if i not in cohort.FITS:
        raise ValueError("Unregistered horizon comparison")
    return ROOT / f"credit-{i}.npz"


def source(i):
    study = consequence.SERIES["first"]
    consequence.model(study, "parent", i)
    consequence.model(study, "amplified", i)
    return study.path("amplified", i)


def _trajectory(net, env, price):
    """Run the entire life without branches or reads from the private forecast."""
    import torch

    world, u = env.start(), env.u
    previous = env.observe(world)
    h = net.start(previous, u)
    last = r = torch.zeros_like(price)
    starts, ends, actions, rewards = [], [], [], []
    for t in range(CFG.steps):
        x = env.observe(world, t)
        noise = env.noise[t - t % 2]
        h, y = net(h, x, x - previous, r, r - last, u, noise, env.since(t), price)
        u = net.motor(y)
        if t in MOMENTS:
            starts.append((t, world, h, x, r, noise))
        world, score = env.step(world, u, t)
        actions.append(u)
        rewards.append(score[:, 0])
        previous, last, r = x, r, env.feedback(score, t + 1)
        if t + 1 - HORIZONS[-1] in MOMENTS:
            ends.append((h, *world))
    return starts, ends, torch.stack(actions, 1), torch.stack(rewards, 1)


def _follow(net, env, start, command, price):
    """Only the first command is intervened on. All later decisions use actual packets."""
    import torch

    t, world, h, previous, last, _ = start
    commands, trace = [], []
    score = None
    for j in range(t, t + HORIZONS[-1]):
        if score is not None:
            x = env.observe(world, j)
            r = env.feedback(score, j)
            h, y = net(h, x, x - previous, r, r - last, command, env.noise[j - j % 2], env.since(j), price)
            command = net.motor(y)
            previous, last = x, r
        world, score = env.step(world, command, j)
        commands.append(command)
        trace.append(score[:, 0])
    return torch.stack(commands, 1), torch.stack(trace, 1), (h, *world)


def experiment(net, mode, env, price):
    """Use one batch shape for all commands so identical continuations can be checked exactly."""
    import torch

    from .effect_learning import forecast

    with torch.no_grad():
        starts, ends, sent, actual = _trajectory(net, env, price)
        # Match the exploratory draw, including unused moments from the short probes.
        draws = 2 * torch.rand(CFG.steps // 8, N - 1, *env.u.shape, dtype=env.u.dtype) - 1
        choices, predictions, outcomes = [], [], []
        for start, end in zip(starts, ends, strict=True):
            t, _, h, x, r, noise = start
            commands = torch.cat((sent[:, t][None], draws[t // 8]))

            def query(command, h=h, x=x, r=r, noise=noise):
                return forecast(net, h, x, r, command, noise, price, mode)

            prediction = torch.vmap(query)(commands)[..., 2].mean((2, 3)).T / 5
            traces = []
            for idx, cmd in enumerate(commands):
                issued, trace, final = _follow(net, env, start, cmd, price)
                if idx == 0:
                    span = slice(t, t + HORIZONS[-1])
                    torch.testing.assert_close(issued, sent[:, span], atol=0, rtol=0)
                    torch.testing.assert_close(trace, actual[:, span], atol=0, rtol=0)
                    torch.testing.assert_close(final, end, atol=0, rtol=0)
                traces.append(trace)
            choices.append(commands.transpose(0, 1))
            predictions.append(prediction)
            outcomes.append(torch.stack(traces, 1))

    def pad(actions):
        return torch.nn.functional.pad(actions, (0, MAX_MOTORS - actions.shape[-1]))

    return {
        "sent": pad(sent).numpy(),
        "actual": actual.numpy(),
        "commands": pad(torch.stack(choices, 1)).numpy(),
        "forecast": torch.stack(predictions, 1).numpy(),
        "trace": torch.stack(outcomes, 1).numpy(),
    }


def measure(job):
    import torch

    path, layout, seed = job
    old = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_default_dtype(torch.float64)
            net = interference.network(path)
            mode = policy.load(path)[0].query
            env, price, _ = interference.draw(CFG, layout, seed)
            return experiment(net, mode, env, price)
        finally:
            torch.set_default_dtype(old)


def identity(i, path):
    return {
        "fit": i,
        "case": "amplified",
        "source": archive.digest(path),
        "layouts": LAYOUTS,
        "seeds": seeds(i),
        "batch": CFG.batch,
        "steps": CFG.steps,
        "variety": CFG.variety,
        "fast": CFG.fast,
        "moments": MOMENTS,
        "horizons": HORIZONS,
        "near_fraction": NEAR,
    }


def check(data, meta):
    batch = (len(LAYOUTS), CFG.batch)
    queries = (*batch, len(MOMENTS), N)
    shapes = {
        "actual": (*batch, CFG.steps),
        "sent": (*batch, CFG.steps, MAX_MOTORS),
        "commands": (*queries, MAX_MOTORS),
        "forecast": queries,
        "trace": (*queries, HORIZONS[-1]),
    }
    if set(data) != set(meta) | set(shapes) or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Changed source, questions or generated worlds")
    for key, shape in shapes.items():
        a = data[key]
        if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f"Invalid {key} measurements")
        if key != "forecast" and np.max(np.abs(a)) > 1:
            raise ValueError(f"Out-of-range {key}")
    for j, (_, motors) in enumerate(LAYOUTS):
        if np.any(data["commands"][j, ..., motors:]) or np.any(data["sent"][j, ..., motors:]):
            raise ValueError("Unexpected motor received a command")
    for j, t in enumerate(MOMENTS):
        if not np.array_equal(data["commands"][:, :, j, 0], data["sent"][:, :, t]) or not np.array_equal(
            data["trace"][:, :, j, 0], data["actual"][:, :, t : t + HORIZONS[-1]]
        ):
            raise ValueError("Issued branch differs from the unbroken trajectory")


def read(i):
    with np.load(trial(i), allow_pickle=False) as entries:
        data = dict(entries)
    check(data, identity(i, source(i)))
    return data


def collect(pool, i, resume, replay):
    path = trial(i)
    if path.exists() or replay:
        recorded = read(i)
        if not replay:
            if resume:
                return
            raise FileExistsError(path)
    checkpoint = source(i)
    meta = identity(i, checkpoint)
    batches = list(
        pool.map(measure, [(checkpoint, layout, seed) for layout, seed in zip(LAYOUTS, seeds(i), strict=True)])
    )
    data = {k: np.asarray(v) for k, v in meta.items()}
    for k in batches[0]:
        data[k] = np.stack([r[k] for r in batches])
    check(data, meta)
    if replay:
        for k, v in data.items():
            np.testing.assert_array_equal(v, recorded[k], err_msg=k)
    else:
        archive.output(path, **data)
        read(i)
    print("Replayed" if replay else "Recorded", "generated horizons", i, flush=True)


def validate():
    paths = {trial(i) for i in cohort.FITS}
    if set(ROOT.rglob("*.npz")) != paths:
        raise ValueError("Unexpected generated horizon inventory")
    for i in cohort.FITS:
        read(i)
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(paths)}


def _best(x):
    winners = x == x.max(-1, keepdims=True)
    return winners / winners.sum(-1, keepdims=True)


def block(forecast, returns):
    """One fit. Candidate zero is the issued action. The last axis of returns is physical time."""
    q, trace = np.asarray(forecast, float), np.asarray(returns, float)
    if not q.size or q.shape[-1:] != (N,) or trace.shape != (*q.shape, HORIZONS[-1]):
        raise ValueError("Expected seven forecasts and 32 events per action")
    if not np.isfinite(q).all() or not np.isfinite(trace).all():
        raise ValueError("Nonfinite action comparisons")
    q, trace = q.reshape(-1, N), trace.reshape(-1, N, HORIZONS[-1])
    truth = {h: trace[..., :h].mean(-1) for h in HORIZONS}
    predicted = q - q[:, :1]
    sent = np.zeros_like(q)
    sent[:, 0] = 1
    weights = {
        "sent": sent,
        "uniform": np.full_like(q, 1 / N),
        "challenger": (1 - sent) / (N - 1),
        "forecast": _best(q),
        **{f"best{h}": _best(r) for h, r in truth.items()},
    }
    horizons, costs = {}, {}
    for h, actual in truth.items():
        gap = actual - actual[:, :1]
        regret = actual.max(-1, keepdims=True) - actual
        near = regret <= NEAR * np.ptp(actual, axis=-1, keepdims=True)
        measures = (gap, regret, gap.clip(min=0), (-gap).clip(min=0), gap < 0, regret == 0, near)
        records = {
            k: {name: float((w * v).sum(1).mean()) for name, v in zip(FIELDS, measures, strict=True)}
            for k, w in weights.items()
        }
        horizons[str(h)] = records
        # A mistake under a short objective can accidentally help a longer one.
        costs[str(h)] = records["best4"]["gain"] - records["forecast"]["gain"]
    gap = truth[4] - truth[4][:, :1]
    gain = float((weights["forecast"] * predicted).sum(1).mean())
    return {
        "questions_per_fit": len(q),
        "horizons": horizons,
        "forecast_cost": costs,
        "forecast": {
            "mae": float(abs(predicted[:, 1:] - gap[:, 1:]).mean()),
            "predicted_gain": gain,
            "optimism": gain - horizons["4"]["forecast"]["gain"],
        },
    }


def summarize(blocks):
    """Keep all questions from a trained network together in each resample."""
    if len(blocks) != len(cohort.FITS) or len({b["questions_per_fit"] for b in blocks}) != 1:
        raise ValueError("Expected twelve equally sized training blocks")

    def stat(values):
        return statistics.effect(list(values), np.zeros(len(blocks)))

    return {
        "questions_per_fit": blocks[0]["questions_per_fit"],
        "horizons": {
            str(h): {
                k: {field: stat(b["horizons"][str(h)][k][field] for b in blocks) for field in FIELDS} for k in POLICIES
            }
            for h in HORIZONS
        },
        "forecast_cost": {str(h): stat(b["forecast_cost"][str(h)] for b in blocks) for h in HORIZONS},
        "forecast": {k: stat(b["forecast"][k] for b in blocks) for k in ("mae", "predicted_gain", "optimism")},
    }


def summary():
    blocks = []
    for i in cohort.FITS:
        row = read(i)
        blocks.append(block(row["forecast"], row["trace"]))
    return summarize(blocks)


def comparison_tables(study):
    """Comparable measurements for generated and transfer worlds."""
    from .tables import estimate, number, table

    scores = study["horizons"]
    labels = {
        "sent": "Issued command",
        "uniform": "Uniform over all seven",
        "challenger": "Uniform over six alternatives",
        "forecast": "Highest forecast",
        **{f"best{h}": f"Best actual {h * 40} ms" for h in HORIZONS},
    }
    short, long = scores["4"], scores["32"]
    forecast = study["forecast"]

    def percent(q):
        return number(100 * q["gain"], 1) + "%"

    parts = [
        "## Does the best short move stay good?",
        (
            f"Each training run supplies {study['questions_per_fit']:,} questions. A row specifies how we picked one "
            "command. Each column scores that same choice over a different amount of time. Values are changes in mean "
            "reward relative to the issued command. The actual winners require outcomes available only to the evaluator. "
            "An exact tie shares weight equally."
        ),
        table(
            "Choice|160 ms|320 ms|640 ms|1,280 ms",
            ((name, *(number(scores[str(h)][k]["gain"]["gain"], 6) for h in HORIZONS)) for k, name in labels.items()),
        ),
        (
            f"The true 160 ms winner gained {estimate(short['best4']['gain'], 6)} over that first interval. "
            f"Scoring the same command over 1,280 ms gave {estimate(long['best4']['gain'], 6)}. "
            f"It beat the issued action on average in {long['best4']['gain']['positive']} of twelve runs at 1,280 ms. "
            "Intervals are descriptive paired 95% resamples of the twelve training runs."
        ),
        "## Which part of the missed opportunity came from the clock?",
        (
            "The horizon cost measures the loss from choosing the true 160 ms winner instead of the true winner for "
            "the scoring interval. The forecast cost measures the further change in lost reward from choosing the "
            "highest forecast. Its sign can be negative when an error helps over a longer interval. The two costs sum "
            "to total missed reward. Each interval is calculated on the paired differences."
        ),
        table(
            "Scoring interval|Horizon cost|Forecast cost|Total missed reward",
            (
                (
                    f"{int(k) * 40:,} ms",
                    estimate(row["best4"]["regret"], 6),
                    estimate(study["forecast_cost"][k], 6),
                    estimate(row["forecast"]["regret"], 6),
                )
                for k, row in scores.items()
            ),
        ),
        (
            f"The forecast predicted a gain of {estimate(forecast['predicted_gain'], 6)} for its favorite. "
            f"The measured 160 ms gain was {estimate(short['forecast']['gain'], 6)}. "
            f"Mean optimism (predicted minus measured) was {estimate(forecast['optimism'], 6)}. "
            f"Across all six alternatives the mean absolute error in their predicted gains was {estimate(forecast['mae'], 6)}."
        ),
        "## How often did the choice matter?",
        (
            "Upside and harm average the positive gains and the magnitudes of losses against the issued action, "
            "each including zeros for all other cases. Their difference gives the net gain. Worse counts strict losses. "
            "Best includes exact ties. Near includes choices within 5% of the actual range of all seven outcomes from "
            "the same state. All choices count as best and near when the outcomes coincide."
        ),
        table(
            "Scored over|Choice|Upside|Harm|Worse|Best|Near",
            (
                (
                    f"{int(k) * 40:,} ms",
                    labels[name],
                    number(q["upside"]["gain"], 6),
                    number(q["harm"]["gain"], 6),
                    *(percent(q[field]) for field in ("worse", "best", "near")),
                )
                for k, row in scores.items()
                for name in ("sent", "forecast", "best4")
                for q in (row[name],)
            ),
        ),
    ]
    return "\n\n".join(parts)


def results(study):
    return (
        "\n\n".join(
            [
                "# How long does a good action stay good?",
                "[Study design](time-credit-design.md) · [Action comparison](consequence-design.md) · [Overview](README.md)",
                (
                    "We changed one command in a copy of a generated practice world. Amplified immediately resumed acting "
                    "on the resulting observations and feedback. We judged every choice four ways, using the same physical "
                    "trajectories. The model was trained to predict effects over 160 ms."
                ),
                comparison_tables(study),
                (
                    "These questions compare seven possible first commands. A better performance by a choice made with "
                    "hindsight cannot show that the controller could have identified it in advance. The experiments leave "
                    "open whether changing the training horizon improves sustained steering or transfers to other bodies."
                ),
            ]
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if a.jobs < 1 or len(a.fits) != len(set(a.fits)) or (a.resume and a.replay):
        parser.error("Use positive process counts, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(a.jobs) as pool:
        for i in a.fits:
            collect(pool, i, a.resume, a.replay)


if __name__ == "__main__":
    main()
