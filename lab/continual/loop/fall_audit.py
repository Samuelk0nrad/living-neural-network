"""Check which effects of a fall reach the physical return derivative."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from . import archive, cohort, coverage, statistics

ROOT = cohort.FOLDER / "fall-audit"
FITS = coverage.FITS
CASES = ("parent", "lag", "focus")
BATCH, STEPS = 40, 64
TINY, PROBE = 1e-6, 0.05
PATHS = ("original", "attached", "tiny+", "tiny-", "plus", "minus", "fixed+", "fixed-")
DOSES = (0.0, 0.0, TINY, -TINY, PROBE, -PROBE, PROBE, -PROBE)


def seeds(i):
    start = 80441000 + 2 * FITS.index(i)
    return start, start + 1


def trial(i, root=None):
    if i not in FITS:
        raise ValueError("Unknown physical derivative fit")
    return (ROOT if root is None else root) / f"{i}.npz"


def identity(i):
    for case in CASES:
        coverage.model(case, i)
    return {
        "fit": i,
        "seeds": seeds(i),
        "cases": CASES,
        "sources": tuple(archive.digest(coverage.path(k, i)) for k in CASES),
        "batch": BATCH,
        "steps": STEPS,
        "command_ms": 40,
        "paths": PATHS,
        "doses": DOSES,
        "motor": np.arange(BATCH) % 2,
        "clock": "motor_only",
        "availability": 1.0,
        "draw_dtype": "float32",
        "physics_dtype": "float64",
    }


def environment(batch, steps, seed):
    """Draw the ordinary Lag rig once. Exogenous inputs stay fixed in every branch."""
    import torch

    from .rigs import Rig

    class Probe(Rig):
        def gate(self, hit, rest):
            # A contact in the first half also sets the second flag. Only the
            # first contact matters. On recovery ticks the gate is irrelevant.
            if self.tape is not None:
                hit = self.tape[len(self.contacts)]
            self.contacts.append(hit & (rest == 0))
            return hit

        def issued(self, u, t):
            if t == 0:
                u = u + self.dose[:, None] * self.axis * (1 - u.abs())
            self.issued_commands.append(u.detach())
            return u

    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The audit draws training worlds at their original float32 precision")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        env = Probe(batch, steps, lag=True)
        env.window()
    for key, value in vars(env).items():
        if torch.is_tensor(value) and value.is_floating_point():
            setattr(env, key, value.double())
    env.axis = torch.zeros_like(env.u)
    env.axis[torch.arange(batch), torch.arange(batch) % 2] = 1
    return env


def _branch(net, env, cfg, dose, *, attached=False, gradient=False, tape=None):
    import torch

    from . import online

    env.dose = torch.full((cfg.batch,), dose, dtype=torch.float64, requires_grad=gradient)
    env.attached, env.tape = attached, tape
    env.contacts, env.issued_commands = [], []
    loss, _, rewards, calls = online.trajectory(net, env, cfg, price=env.price, draws=env.draws)
    if not (calls == 1).all() or abs(float(loss.detach() + rewards.mean())) > 1e-12:
        raise ValueError("Expected unpriced full-rate physical reward")
    # Each row has its own dose. Invert the negative batch mean to get the
    # derivative of one world's mean return, without altering any parameters.
    slope = -torch.autograd.grad(loss * cfg.batch, env.dose)[0] if gradient else None
    return torch.stack(env.issued_commands), rewards, torch.stack(env.contacts), slope


def experiment(net, cfg, seed):
    """Change one issued command and let every subsequent decision respond normally."""
    import torch

    if net.training or any(p.requires_grad or p.dtype != torch.float64 or p.is_cuda for p in net.parameters()):
        raise ValueError("Use a frozen double-precision CPU network")
    cfg = replace(cfg, clock="motor_only", availability=1.0, auxiliary=0.0, bound=0.0, cost=0.0)
    env = environment(cfg.batch, cfg.steps, seed)
    # Full-rate training still consumes unused alternatives. Do not disturb
    # the caller's random stream or change global dtype or thread settings.
    with torch.random.fork_rng(devices=[]):
        baseline = _branch(net, env, cfg, 0.0, gradient=True)
        attached = _branch(net, env, cfg, 0.0, attached=True, gradient=True)
        if not all(torch.equal(a, b) for a, b in zip(baseline[:3], attached[:3], strict=True)):
            raise ValueError("Attaching the fall changed the forward trajectory")
        paths = [baseline, attached]
        for j, dose in enumerate(DOSES[2:], 2):
            paths.append(_branch(net, env, cfg, dose, tape=baseline[2] if j >= 6 else None))
    actions, rewards, contacts = (torch.stack([row[k] for row in paths]) for k in range(3))
    # Store every measurement used in the analysis and bind the full command
    # and reward trajectories to their exact replay without duplicating them.
    traces = torch.cat((actions, rewards), dim=-1).permute(2, 0, 1, 3).contiguous().numpy()
    fingerprints = [[hashlib.sha256(path.tobytes()).hexdigest() for path in row] for row in traces]
    return {
        "lag": env.lag[:, 0].byte().numpy(),
        "rest": env.rest[:, 0].byte().numpy(),
        "commands": actions[:, 0].transpose(0, 1).numpy(),
        "return": rewards.mean(1)[:, :, 0].T.numpy(),
        "contacts": contacts[:, :, :, 0].permute(2, 0, 1).numpy(),
        "gradient": torch.stack((baseline[3], attached[3]), dim=1).numpy(),
        "fingerprints": np.asarray(fingerprints),
    }


def measure(job):
    import torch

    from .interference import network

    case, i, seed = job
    cfg = replace(coverage.schedule("lag", i), batch=BATCH, sensors=8, motors=2, steps=STEPS)
    with torch.random.fork_rng(devices=[]):
        net = network(coverage.path(case, i)).double().eval().requires_grad_(False)
        return experiment(net, cfg, seed)


def check(data, meta):
    n, b, t = len(PATHS), meta["batch"], meta["steps"]
    shape = (len(meta["cases"]), len(meta["seeds"]), b)
    schema = {
        "lag": ((), np.uint8),
        "rest": ((), np.uint8),
        "commands": ((n, 2), np.float64),
        "return": ((n,), np.float64),
        "contacts": ((n, 2 * t), np.bool_),
        "gradient": ((2,), np.float64),
        "fingerprints": ((n,), np.dtype("U64")),
    }
    if set(data) != set(meta) | set(schema) or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in meta.items()
    ):
        raise ValueError("Changed weights or fall audit protocol")
    for k, (axes, dtype) in schema.items():
        v = data[k]
        if v.shape != shape + axes or v.dtype != dtype or (k != "fingerprints" and not np.isfinite(v).all()):
            raise ValueError(f"Bad fall audit {k}")
    lag, rest = data["lag"], data["rest"]
    if (
        (lag > 4).any()
        or (rest < 12).any()
        or (rest > 32).any()
        or (lag != lag[:1]).any()
        or (rest != rest[:1]).any()
        or (np.abs(data["commands"]) > 1).any()
        or (np.abs(data["return"]) > 1).any()
        or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in data["fingerprints"].flat)
    ):
        raise ValueError("Invalid generated world, motor, reward or trajectory hash")
    contacts = data["contacts"]
    first, second = contacts[..., ::2], contacts[..., 1::2]
    if (first & ~second).any():
        raise ValueError("A fall must end its command interval")
    # The next 'rest' commands belong to recovery and cannot trigger a second fall.
    last = np.full(second.shape[:-1], -t - 33)
    for j in range(t):
        hit = second[..., j]
        if (hit & (j - last <= rest[..., None])).any():
            raise ValueError("Fall during forced recovery")
        last[hit] = j
    start = data["commands"][..., :1, :]
    wire = np.eye(2)[meta["motor"]][:, None, :]
    expected = start + np.asarray(DOSES)[:, None] * wire * (1 - abs(start))
    if not np.array_equal(data["commands"], expected):
        raise ValueError("Incorrect opening command perturbation")
    if np.any(contacts[..., [1, 6, 7], :] != contacts[..., :1, :]):
        raise ValueError("The attached or forced contact times changed")
    for k in ("return", "fingerprints"):
        a = data[k]
        if np.any(a[..., 0] != a[..., 1]):
            raise ValueError("Attaching the fall changed behavior")
        for j in (4, 5):
            unchanged = (contacts[..., j, :] == contacts[..., 0, :]).all(-1)
            if np.any(unchanged & (a[..., j] != a[..., j + 2])):
                raise ValueError("An unchanged contact tape gave a different trajectory")


def read(i, root=None):
    with np.load(trial(i, root), allow_pickle=False) as records:
        data = dict(records)
    check(data, identity(i))
    return data


def collect(pool, i, *, resume, replay, root=None):
    dst = trial(i, root)
    if resume and replay:
        raise ValueError("A replay always recomputes all measurements")
    if replay or dst.exists():
        previous = read(i, root)
        if not replay:
            if resume:
                return
            raise FileExistsError(dst)
    meta = identity(i)
    rows = list(pool.map(measure, product(CASES, (i,), meta["seeds"])))
    data = {**meta}
    for k in rows[0]:
        data[k] = np.stack([r[k] for r in rows]).reshape(len(CASES), len(meta["seeds"]), *rows[0][k].shape)
    check(data, meta)
    if replay:
        for k, v in data.items():
            np.testing.assert_array_equal(v, previous[k], err_msg=k)
    else:
        archive.output(dst, **data)
        read(i, root)
    print("Replayed" if replay else "Measured", "fall derivatives", i, flush=True)


def validate():
    files = set()
    for i in FITS:
        read(i)
        files.add(trial(i))
    if files != set(ROOT.rglob("*.npz")):
        raise ValueError("Unexpected fall audit archive")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(files)}


def _compare(slopes, outcome, mask, *, local):
    """Pool counts over the selected examples. A zero direction breaks a choice tie at random."""
    truth = outcome[mask]
    estimates = slopes[mask].T
    result = {"n": len(truth), "ties": int((truth == 0).sum())}
    if not local:
        result["available"] = float(abs(truth).mean() * 0.5) if len(truth) else None
    for k, g in zip(PATHS[:2], estimates, strict=True):
        chosen = np.sign(g) * truth
        row = {"matches": int((chosen > 0).sum()), "flat": int((g == 0).sum())}
        if local:
            row["rmse"] = float(np.sqrt(np.mean((g - truth) ** 2))) if len(g) else None
            row["median_abs"] = float(np.median(abs(g - truth))) if len(g) else None
        else:
            row["gain"] = float(chosen.mean() * 0.5) if len(g) else None
            weight = abs(truth).sum()
            row["weighted"] = float(0.5 + 0.5 * chosen.sum() / weight) if weight else None
        result[k] = row
    return result


def _record(slopes, returns, contacts):
    base = contacts[..., 0, :]
    fell = base.any(-1)
    stable = (contacts[..., 2:4, :] == base[..., None, :]).all((-1, -2))
    changed = (contacts[..., 4:6, :] != base[..., None, :]).any((-1, -2))
    numeric = (returns[..., 2] - returns[..., 3]) / (2 * TINY)
    real = returns[..., 4] - returns[..., 5]
    held = returns[..., 6] - returns[..., 7]
    gains = np.sign(slopes) * real[..., None] * 0.5
    return {
        "excluded": int((~stable).sum()),
        "local": {
            "fall": _compare(slopes, numeric, stable & fell, local=True),
            "clear": _compare(slopes, numeric, stable & ~fell, local=True),
        },
        "finite": {
            "all": _compare(slopes, real, np.ones_like(fell), local=False),
            "same": _compare(slopes, real, ~changed, local=False),
            "changed": _compare(slopes, real, changed, local=False),
            "forced": _compare(slopes, held, changed, local=False),
        },
        "attached_gain": statistics.effect(gains[..., 1], gains[..., 0]),
    }


def summarize(rows):
    if tuple(int(row["fit"]) for row in rows) != FITS:
        raise ValueError("Expected the twelve paired training runs in order")
    slopes, returns, contacts = (np.stack([r[k] for r in rows]) for k in ("gradient", "return", "contacts"))
    records = {k: _record(slopes[:, j], returns[:, j], contacts[:, j]) for j, k in enumerate(CASES)}
    records["pooled"] = _record(slopes, returns, contacts)
    return {
        "fits": len(rows),
        "worlds": int(np.prod(returns.shape[2:-1]) * len(rows)),
        "records": records,
        "seeds": [list(seeds(i)) for i in FITS],
    }


def summary():
    return summarize([read(i) for i in FITS])


def results(study):
    from .tables import estimate, number, table

    rows = study["records"]
    names = {"parent": "Long Changing", "lag": "Lag", "focus": "Focus", "pooled": "All three"}
    combined = rows["pooled"]

    def local(label, row):
        values = [row[k] for k in PATHS[:2]]
        return [
            label,
            row["n"],
            row["ties"],
            *(v["matches"] for v in values),
            *(number(v["rmse"], 8) for v in values),
            *(number(v["median_abs"], 8) for v in values),
        ]

    def large(label, row):
        values = [row[k] for k in PATHS[:2]]
        return [
            label,
            row["n"],
            *(v["matches"] for v in values),
            *(number(v["weighted"], 4) for v in values),
            *(number(v["gain"], 7) for v in values),
            number(row["available"], 7),
        ]

    sections = [
        "# What can the controller learn from a fall?",
        "[Physical practice](coverage-design.md) · [Flight measurements](flight-design.md) · [Reproduction](reproduce.md)",
        f"We froze three controllers from each of {study['fits']} training runs. Within a run all three see the same 80 newly generated rigs. That gives {study['worlds']} worlds. The three observations of each world are paired. The first look at fit 1240 used separate development seeds 80431227 and 80431228. This follow-up uses seeds 80441000–80441023 and includes that fit.",
        "The original derivative stops at contact even though the fallen body remains visible to the network. Attached keeps the derivative through those readings. Physical relaunch still resets the pose and velocity. Neither computation differentiates the discrete choice of whether to crash. The two versions must produce exactly the same commands, rewards and contact times.",
        "Each trial changes the first command on one motor, alternating wires across rows. The dose multiplies one minus the absolute command so both perturbations fit. The controller responds to its own next measurements for the rest of the 64 intervals of 40 ms. We draw the ordinary Lag worlds in single precision, then run in double precision with every reading available. We isolate the derivative of mean physical reward by omitting clipping, auxiliary losses and fees.",
        "## Does the derivative match a small real change?",
        f"The reference is a symmetric difference at ±0.000001 of the available range. We dropped any visit in which either perturbation changed a contact time. The number of exclusions was {combined['excluded']}. A hit means strictly matching positive or negative signs. A zero difference or derivative gives no hit. The error columns give root mean square and median absolute errors.",
        table(
            "Controller and visit|Visits|Zero difference|Original hits|Attached hits|Original RMS|Attached RMS|Original median|Attached median",
            (
                local(names[k] + " · " + title, v["local"][key])
                for k, v in rows.items()
                for key, title in (("fall", "fall"), ("clear", "no fall"))
            ),
        ),
        "## Does the direction choose the better of two larger changes?",
        "We compare ±5% of the available range. Weighted agreement gives each choice the weight of its absolute reward gap. Gain compares the chosen return with the mean of both branches. A zero derivative assigns equal probability. Available gain uses the better actual branch. The last three rows pool the controllers. Fixed times replays each original contact schedule only on visits where at least one branch changed it. That diagnostic can carry the body beyond a physical boundary.",
        table(
            "Controller or subset|Visits|Original hits|Attached hits|Original weighted|Attached weighted|Original gain|Attached gain|Available gain",
            [
                *(large(names[k], v["finite"]["all"]) for k, v in rows.items()),
                *(
                    large(name, combined["finite"][key])
                    for key, name in (
                        ("same", "Unchanged times"),
                        ("changed", "Changed times"),
                        ("forced", "Fixed times"),
                    )
                ),
            ],
        ),
        table(
            "Controller|Attached minus original gain [95% interval]|Improved runs",
            ((names[k], estimate(v["attached_gain"], 7), v["attached_gain"]["positive"]) for k, v in rows.items()),
        ),
        "These descriptive intervals use 20,000 paired resamples of the twelve training runs. The pooled difference averages the three controllers within a run before resampling. An accurate local derivative can still choose a worse action at a larger distance. This audit leaves all weights unchanged. Whether a different derivative teaches better control requires a separate training comparison.",
    ]
    return "\n\n".join(sections) + "\n"


def _worker():
    import torch

    torch.set_num_threads(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or args.replay and args.resume or len(set(args.fits)) != len(args.fits):
        parser.error("Use positive process counts, distinct fits and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs, initializer=_worker) as pool:
        for i in args.fits:
            collect(pool, i, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
