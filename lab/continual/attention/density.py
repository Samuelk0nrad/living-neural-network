"""Train the existing reward prior with fixed or learned sensor-count normalization."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from .. import selection
from ..run import run
from . import density_data, motion, scale, trust, volume

OUTPUT = trust.CACHE / "density"
SOURCE = trust.FOLDER / "data/density.json"
POOLS = {"sqrt": 0, "mean": 0, "scalar": 1, "features": 24}
CASES = {
    f"{layout}-{pooling}-{mode}": (layout, pooling, mode)
    for layout, pooling, mode in product(density_data.LAYOUTS, POOLS, scale.MODES)
}
KEYS = tuple(product(CASES, selection.INITS))
PARAMETERS = {k: scale.dimensions("small-" + mode)[2] + POOLS[pool] for k, (_, pool, mode) in CASES.items()}
SCHEDULE = scale.REGIMES["small"][:3]


def settings():
    return {
        **scale.settings(),
        "cases": CASES,
        "rules": ["adaptive"],
        "layouts": density_data.LAYOUTS,
        "pooling": POOLS,
        "schedule": SCHEDULE,
    }


def baseline(case):
    return CASES[case][:2] == ("standard", "sqrt")


class Predictor(scale.Predictor):
    """Only the learned prior changes. Ridge similarities and sensor gains stay the same."""

    def __init__(self, init, case):
        _, self.pooling, mode = CASES[case]
        width, projection, _ = scale.dimensions("small-" + mode)
        super().__init__(init, width, 8, projection, mode)
        count = POOLS[self.pooling]
        self.powers = np.full(max(count, 1), 1.0 if self.pooling == "mean" else 0.5)
        if count:
            self.weights.insert(-7, self.powers)
        if sum(w.size for w in self.weights) != PARAMETERS[case]:
            raise ValueError("Unexpected count of learned parameters")

    def _features(self, x, gain):
        if self.pooling == "sqrt":
            return super()._features(x, gain)
        slope, bias, out, intercept = self.readout
        hidden = np.tanh(x[..., None] * slope + bias)
        scaled = hidden * gain
        pooled = scaled.sum(axis=-2) * np.exp(-np.log(x.shape[-1]) * self.powers)
        return np.tanh(pooled @ out + intercept), hidden, scaled, pooled


def checkpoint(folder, case, init, controls=scale.OUTPUT):
    if baseline(case):
        return motion.checkpoint(controls, "small-" + CASES[case][2], init)
    return motion.checkpoint(folder, case, init)


def load(path, case):
    if baseline(case):
        net = scale.load(path, "small-" + CASES[case][-1], "adaptive")
        net.powers = np.array([0.5])
    else:
        net = scale.load(path, case, "adaptive", factory=Predictor)
    net.powers.setflags(write=False)
    return net


def verify_row(row, init, case, path=None):
    scale.verify_row(row, init, case, path, parameters=PARAMETERS[case])
    _, pool, _ = CASES[case]
    if not isinstance(row.get("powers"), list) or not row["powers"]:
        raise ValueError("Missing or invalid sensor-count powers")
    power = np.array(row["powers"])
    if (
        power.dtype.kind != "f"
        or power.shape != (max(1, POOLS[pool]),)
        or not np.isfinite(power).all()
        or (pool == "sqrt" and power[0] != 0.5)
        or (pool == "mean" and power[0] != 1)
    ):
        raise ValueError("Invalid sensor-count normalization")
    if path is not None and not np.array_equal(load(path, case).powers, power):
        raise ValueError("Wrong saved exponents")


def fit(init, case, folder, data, hashes):
    if baseline(case):
        raise ValueError("Reuse earlier development fits or train independent controls with the scale runner")
    row = scale.fit(init, case, folder, data, hashes, schedule=SCHEDULE, factory=Predictor, pooling=CASES[case][1])
    path = checkpoint(folder, case, init)
    row["powers"] = load(path, case).powers.tolist()
    verify_row(row, init, case, path)
    scale.save_json(path.with_suffix(".json"), row)
    return row


def local(folder, controls, case, init):
    path = checkpoint(folder, case, init, controls)
    raw = json.loads(path.with_suffix(".json").read_text())
    time = json.loads(path.with_suffix(".times.json").read_text())
    key = "small-" + CASES[case][-1] if baseline(case) else case
    if (raw["case"], time["case"], time["init"], time["sha256"]) != (key, key, init, raw["sha256"]):
        raise ValueError("Changed model, seed or timing")
    if baseline(case):
        raw = {**raw, "case": case, "powers": [0.5]}
    verify_row(raw, init, case, path)
    return raw, {**time, "case": case}


def train(folder, controls, resume):
    volume._cuda()
    for init, layout in product(selection.INITS, density_data.LAYOUTS):
        data, hashes = density_data.prepare(init, layout)
        for case, (variant, _, _) in CASES.items():
            if variant != layout:
                continue
            path = checkpoint(folder, case, init, controls)
            if baseline(case) or (resume and path.with_suffix(".json").exists()):
                row, _ = local(folder, controls, case, init)
            else:
                row = fit(init, case, folder, data, hashes)
            if row["data"] != hashes[8]:
                raise ValueError("Different examples in a matched layout")
        del data


def measure(case, init, folder, controls, resume):
    if baseline(case):
        key = "small-" + CASES[case][-1]
        if not checkpoint(folder, case, init, controls).with_suffix(".adaptive.json").exists():
            raise FileNotFoundError("Run the original scaling study first")
        saved = scale.measure(init, key, "adaptive", controls, True)
    else:
        saved = scale.measure(init, case, "adaptive", folder, resume, factory=Predictor, parameters=PARAMETERS[case])
    return {**saved, "case": case}


def verify_files(folder, controls, raw):
    datasets = {}
    for (case, i), record, timing, visits in zip(KEYS, raw["training"], raw["times"], raw["runs"], strict=True):
        if local(folder, controls, case, i) != (record, timing):
            raise ValueError("Unexpected local training records")
        layout, _, mode = CASES[case]
        key = "small-" + mode if baseline(case) else case
        path = checkpoint(folder, case, i, controls)
        if json.loads(path.with_suffix(".adaptive.json").read_text()) != {**visits, "case": key + "/adaptive"}:
            raise ValueError("Changed controller visits")
        if datasets.setdefault((i, layout), record["data"]) != record["data"]:
            raise ValueError("Inconsistent visit set")
    for (i, layout), digest in datasets.items():
        if density_data.prepare(i, layout)[1][8] != digest:
            raise ValueError("Cannot reproduce training examples")


def evaluate(args):
    training, times = zip(*(local(args.folder, args.controls, k, i) for k, i in KEYS), strict=True)
    jobs = [(k, i, args.folder, args.controls, args.resume) for k, i in KEYS]
    run(args, jobs, measure, training=training, times=times, **settings())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUTPUT)
    parser.add_argument("--controls", type=Path, default=scale.OUTPUT)
    parser.add_argument("--output", type=Path, default=trust.CACHE / "density.json")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--train-only", action="store_true")
    phase.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    if args.train_only:
        train(args.folder, args.controls, args.resume)
    else:
        evaluate(args)
