"""Diagnostic only. Erase recurrent state once with reversed or unchanged motor signs."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product

import numpy as np

from .. import motor_switch, practice_check
from . import archive, cohort, coverage, coverage_eval, guards, statistics

ROOT = cohort.FOLDER / "wiring-reset"
FITS = coverage.FITS
CASES = ("parent", "familiar", "continuous", "clear", "lag", "focus", *coverage.LONG)
BODIES = motor_switch.BODIES
WIRING = ("switched", "steady")
RESETS = ("intact", "at_switch", "later")
CUT, LATER, END = 125, 138, 250
RESET_AT = (-1, CUT, LATER)
WINDOWS = ("10-12", "10-20", "14-20")
BOUNDS = ((CUT, 150), (CUT, END), (175, END))
TRACES = ("before_switch", "before_later", "complete", "noise")


def path(case, i):
    if case not in CASES or i not in FITS:
        raise ValueError("Unregistered wiring reset visit")
    return ROOT / f"{case}-{i}.npz"


def metadata(case, i):
    path(case, i)
    return {
        "seed": i,
        "case": case,
        "starts": coverage_eval.starts(i),
        "bodies": BODIES,
        "wiring": WIRING,
        "resets": RESETS,
        "reset_at": RESET_AT,
        "switch_at": CUT,
        "cycle_ms": 80,
        "windows": WINDOWS,
        "bounds": BOUNDS,
        "traces": TRACES,
        "source": archive.digest(coverage.path(case, i)),
        "native": archive.digest(coverage_eval.path(i)),
    }


class _Visit:
    """One uninterrupted instance of guards.visit, including both 40 ms commands per cycle."""

    def __init__(self, net, name, seed):
        self.body = practice_check.body(name, seed)
        self.live = guards.driver("full", net, seed, self.body)
        if not self.live.full or not self.live.online or self.live.paths or self.live.private is not None:
            raise ValueError("Expected the original full-rate guard controller")
        self.feedback = 0.0
        self.scores = []
        self.trace = hashlib.sha256()
        self.noise = hashlib.sha256()
        self.boundaries = []

    def boundary(self):
        """Hash the received history and the state *before* any intervention at this boundary."""
        a = self.live.agent
        digest = self.trace.copy()
        for x in (self.body.observation, self.feedback, self.live.driver.elapsed, a.x, a.r, a.u, a.noise, a.calls, a.h):
            digest.update(np.ascontiguousarray(x))
        return digest.digest()

    def fork(self):
        # Weights are read-only. Simulator, clocks, feedback, RNGs and all stream arrays belong to each branch.
        net = self.live.model
        branch = deepcopy(self, {id(net): net, id(self.trace): self.trace.copy(), id(self.noise): self.noise.copy()})
        a, b = self.live.agent, branch.live.agent
        if (
            branch.boundary() != self.boundaries[-1]
            or np.shares_memory(a.h, b.h)
            or any(
                g.bit_generator.state != h.bit_generator.state
                for g, h in zip(a.rng + a.clock, b.rng + b.clock, strict=True)
            )
        ):
            raise ValueError("Fork changed the physical reading, state or random streams")
        return branch

    def run(self, stop, switched, reset=-1):
        a = self.live.agent
        for t in range(len(self.scores), stop):
            before = np.append(self.body.observation, self.feedback)
            if t == reset:
                # The only experimental change to the controller. Preserve the last issued command,
                # last packet, feedback, time, RNG and physical state including any inertia.
                a.h.fill(0)
            frame, self.feedback = self.live.advance(self.body, before, switched and t >= CUT, None)
            if frame["calls"] != 2:
                raise ValueError("Missed a full-rate packet")
            self.scores.append(frame["reward"])
            self.noise.update(a.noise)
            self.trace.update(before)
            self.trace.update(a.x)
            self.trace.update(a.noise)
            self.trace.update(
                np.asarray(
                    [*frame["firstAction"], frame["firstReward"], *frame["action"], self.feedback, frame["reward"]],
                    dtype=np.float64,
                )
            )
            if t + 1 in (CUT, LATER, END):
                self.boundaries.append(self.boundary())
        return self

    def result(self):
        if len(self.scores) != END or len(self.boundaries) != len(TRACES) - 1:
            raise ValueError("Incomplete wiring visit")
        scores = np.asarray(self.scores)
        values = np.array([scores[lo:hi].mean() for lo, hi in BOUNDS])
        digests = np.stack([np.frombuffer(d, dtype=np.uint8) for d in (*self.boundaries, self.noise.digest())])
        return values, digests


def _check_prefixes(digests):
    """The last four axes are wiring, intervention, trace and SHA-256 bytes."""
    if not np.all(digests[..., 0, :] == digests[..., :1, :1, 0, :]):
        raise ValueError("Wiring visits diverged before the switch")
    if not np.array_equal(digests[..., 0, 1, :], digests[..., 2, 1, :]):
        raise ValueError("Wiring visits diverged before the later reset")
    if not np.all(digests[..., 3, :] == digests[..., :1, :1, 3, :]):
        raise ValueError("Motor noise changed across wiring visits")


def measure(net, name, seed, *, independent=False):
    """Replay from birth on all six paths when independent, checking the shared prefixes used for collection."""
    if name not in BODIES:
        raise ValueError("Unregistered motor switch body")
    initial = None if independent else _Visit(net, name, seed).run(CUT, False)
    rows = []
    for wiring in WIRING:
        switched = wiring == "switched"
        if independent:
            for reset in RESET_AT:
                rows.append(_Visit(net, name, seed).run(END, switched, reset).result())
        else:
            intact = initial.fork().run(LATER, switched)
            later = intact.fork()
            rows.append(intact.run(END, switched).result())
            rows.append(initial.fork().run(END, switched, CUT).result())
            rows.append(later.run(END, switched, LATER).result())
    values, digests = map(np.stack, zip(*rows, strict=True))
    axes = (len(WIRING), len(RESETS))
    digests = digests.reshape(*axes, len(TRACES), 32)
    _check_prefixes(digests)
    return values.reshape(*axes, len(WINDOWS)), digests


def check(case, i, data):
    expected = metadata(case, i)
    if set(data) != {*expected, "values", "digests"} or any(
        np.asarray(data[k]).dtype != np.asarray(v).dtype or not np.array_equal(data[k], v) for k, v in expected.items()
    ):
        raise ValueError("Changed wiring reset sources, timing or axes")
    v, d = data["values"], data["digests"]
    shape = (cohort.LIVES, len(BODIES), len(WIRING), len(RESETS))
    if (
        v.shape != (*shape, len(WINDOWS))
        or v.dtype != np.float64
        or not np.isfinite(v).all()
        or d.shape != (*shape, len(TRACES), 32)
        or d.dtype != np.uint8
        or not d.any(-1).all()
    ):
        raise ValueError("Missing or invalid wiring reset outcomes or trace digests")
    # Recover the unreported 12–14 s mean by subtracting both disjoint ends.
    middle = 5 * v[..., 1] - v[..., 0] - 3 * v[..., 2]
    if (np.abs(v) > 1).any() or (np.abs(middle) > 1 + 1e-12).any():
        raise ValueError("Impossible wiring reset reward")
    _check_prefixes(d)


def read(case, i):
    with np.load(path(case, i), allow_pickle=False) as raw:
        data = dict(raw)
    check(case, i, data)
    return data


def _start(case, i, seed, replay):
    net = coverage.model(case, i)
    rows = [measure(net, name, seed, independent=replay) for name in BODIES]
    return tuple(map(np.stack, zip(*rows, strict=True)))


def collect(pool, cases, fits, *, resume, replay):
    if resume and replay:
        raise ValueError("Replay must recompute every visit")
    work = {}
    for i, case in product(fits, cases):
        dest = path(case, i)
        if dest.exists() and not replay:
            if not resume:
                raise FileExistsError(dest)
            read(case, i)
            continue
        original = read(case, i) if replay else None
        data = metadata(case, i)
        work[case, i] = data, original, [pool.submit(_start, case, i, seed, replay) for seed in data["starts"]]
    for (case, i), (data, original, jobs) in work.items():
        data["values"], data["digests"] = map(np.stack, zip(*(j.result() for j in jobs), strict=True))
        check(case, i, data)
        if replay:
            for key in ("values", "digests"):
                np.testing.assert_array_equal(
                    original[key], data[key], err_msg=f"Different wiring reset replay for {case} {i} {key}"
                )
        else:
            archive.output(path(case, i), **data)
        print("Replayed" if replay else "Measured", "wiring reset", case, i, flush=True)


def validate():
    inventory = {path(case, i) for case, i in product(CASES, FITS)}
    if set(ROOT.rglob("*.npz")) != inventory:
        raise ValueError("Incomplete wiring reset inventory")
    for i in FITS:
        native = coverage_eval.read(i)["switch"]
        for case in CASES:
            coverage.model(case, i)
            values = read(case, i)["values"]
            if case in coverage_eval.PLAN.cases:
                intact = values[..., 0, :2].reshape(cohort.LIVES, len(BODIES), 4)
                if guards.SWITCH != ("early", "late", "steady_early", "steady_late") or not np.array_equal(
                    intact, native[coverage_eval.PLAN.cases.index(case)]
                ):
                    raise ValueError("Intact wiring visit differs from the original guard scores")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def summarize(rows):
    shape = (len(FITS), cohort.LIVES, len(BODIES), len(WIRING), len(RESETS), len(WINDOWS))
    if set(rows) != set(CASES) or any(row.shape != shape or not np.isfinite(row).all() for row in rows.values()):
        raise ValueError("Expected all matched wiring reset visits")

    def effect(a, b):
        result = statistics.effect(a, b)
        del result["p"]
        return result

    records = {}
    for case, v in rows.items():
        records[case] = {}
        for j, name in enumerate(BODIES):
            body = records[case][name] = {}
            for r, reset in enumerate(RESETS):
                body[reset] = {}
                for w, window in enumerate(WINDOWS):
                    x = v[:, :, j, :, r, w]
                    row = {mode: float(x[..., k].mean()) for k, mode in enumerate(WIRING)}
                    row["by_fit"] = {mode: x[..., k].mean(1).tolist() for k, mode in enumerate(WIRING)}
                    if r:
                        intact = v[:, :, j, :, 0, w]
                        change = x - intact
                        for k, mode in enumerate(WIRING):
                            row[mode + "_effect"] = effect(x[..., k], intact[..., k])
                        row["corrected"] = effect(change[..., 0], change[..., 1])
                    body[reset][window] = row
    return {"fits": FITS, "records": records, "windows": WINDOWS, "resets": RESETS}


def summary():
    return summarize({case: np.stack([read(case, i)["values"] for i in FITS]) for case in CASES})


def results(study):
    from .tables import estimate, label, number, table

    labels = {"intact": "Intact", "at_switch": "10.00 s", "later": "11.04 s"}
    n = len(study["fits"])

    def rows(name, window):
        for case, reset in product(CASES, RESETS):
            row = study["records"][case][name][reset][window]
            yield (
                "Long Changing (parent)" if case == "parent" else label(case),
                labels[reset],
                number(row["switched"], 5),
                number(row["steady"], 5),
                *(number(row[k + "_effect"]["gain"], 5) if reset != "intact" else "—" for k in WIRING),
                estimate(row["corrected"], 5) if reset != "intact" else "—",
                f"{row['corrected']['positive']}/{n}" if reset != "intact" else "—",
            )

    parts = [
        "# Does clearing recurrent memory help after a motor reversal?",
        "[Protocol](wiring-reset-design.md) · [Overview](README.md)",
        "The three longer schedules use [GPU training](device-design.md). Interventions within a row always use exactly the same weights.",
        (
            "At 10 seconds the simulator reverses both motor signs or leaves them steady. At 10.00 or 11.04 seconds "
            "we clear the recurrent tensor once. The previous command, sensor readings, raw feedback, clock, noise "
            "and physical body all continue. Intact keeps the entire state. Every run lasts 20 seconds."
        ),
        (
            "Each Δ compares a reset with the intact controller on the same wiring. The corrected effect subtracts "
            "the steady Δ from the switched Δ. A positive value means the reset helps more or hurts less after the "
            "switch. Check the switched Δ to see whether actual reward improved. Clearing the entire tensor cannot "
            "isolate which information it held."
        ),
        (
            f"These exploratory comparisons reuse the original coverage starts. We pair each visit before averaging "
            f"over the eight starts per fit. The 95% intervals resample {n} fits. Positive counts fits with a "
            "corrected effect above zero. The 10–12 second window includes 1.04 seconds before the later reset."
        ),
    ]
    for window in ("10-20", "10-12", "14-20"):
        parts.append("## Reward from " + window.replace("-", " to ") + " seconds")
        for name in BODIES:
            parts.extend(
                (
                    "### " + label(name),
                    table(
                        "Controller|Reset|Switched|Steady|Switched Δ|Steady Δ|Corrected [95% interval]|Positive",
                        rows(name, window),
                    ),
                )
            )
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fits", nargs="+", type=int, choices=FITS, default=FITS)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or any(len(xs) != len(set(xs)) for xs in (args.fits, args.cases)) or (args.resume and args.replay):
        parser.error("Use positive jobs, distinct fits and cases, and --resume only with --evaluate")
    with ProcessPoolExecutor(args.jobs) as pool:
        collect(pool, args.cases, args.fits, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
