"""Repeat changes to the teaching signal on independently initialized controllers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import product

import numpy as np

from . import (
    archive,
    cohort,
    development,
    domain,
    effects,
    guards,
    joint,
    policy,
    post,
    preference,
    slopes,
    statistics,
    streaming,
    wiring,
)

ROOT = cohort.FOLDER / "consequences"
REPORT = 512
PARTS = ("native", "wiring", "practice", "preference")


@dataclass(frozen=True)
class Series:
    """One registered series. Each fit starts from its own physics-pretrained parent."""

    name: str
    native: int
    practice: int
    stream: int
    methods: dict
    control: tuple
    order: tuple
    corners: bool = False
    updates: int = 3072
    changing: tuple = ()
    short: tuple = ()
    adaptation: tuple = ()

    @property
    def cases(self):
        return ("parent", *self.methods)

    @property
    def trainable(self):
        return tuple(k for k in self.methods if k not in self.short)

    def starts(self, part, i):
        if i not in cohort.FITS:
            raise ValueError("Unregistered training seed")
        offset = {
            "native": self.native,
            "preference": self.native + 5000,
            "own": self.native + 10000,
            "wiring": self.native + 20000,
            "practice": self.practice,
        }[part]
        count = len(domain.LAYOUTS) if part == "practice" else cohort.LIVES
        first = offset + count * cohort.FITS.index(i)
        return tuple(range(first, first + count))

    def schedule(self, case, i):
        if i not in cohort.FITS or case not in self.methods:
            raise ValueError("Unregistered continuation")
        cfg = effects.schedule(self.methods[case], seed=i, stream=self.stream + i)
        # All arms consume the exact same offset and switch draws, even
        # where the additional displacement of the utility is zero.
        variety = (12 if case in self.changing else 10) if self.changing else 4
        return replace(cfg, updates=3072 if case in self.short else self.updates, variety=variety)

    def path(self, case, i):
        if i not in cohort.FITS or case not in self.cases:
            raise ValueError("Unregistered case or training seed")
        if case == "parent":
            return post.path("physics", i)
        if case in self.short:
            return ROOT / "combined" / "models" / f"{case}-{i}.npz"
        return ROOT / self.name / "models" / f"{case}-{i}.npz"

    def trial(self, part, i):
        if part not in PARTS or i not in cohort.FITS:
            raise ValueError("Unknown study or training seed")
        return ROOT / self.name / "trials" / f"{part}-{i}.npz"

    def survey(self, i):
        return effects.Survey(
            self.cases,
            tuple(self.path(k, i) for k in self.cases),
            self.starts("native", i),
            ("online", *self.methods.values()),
        )


FIRST = Series(
    "first",
    500000,
    745200,
    930000,
    methods={
        "practice": "motor_only",
        "early": "outcome",
        "outcome": "later_outcome",
        "effect": "later_effect",
        "sensitive": "sensitive_outcome",
        "both": "sensitive_effect",
        "exchanged": "exchanged_effect",
        "amplified": "amplify",
    },
    control=(
        ("early", "practice"),
        ("effect", "outcome"),
        ("sensitive", "outcome"),
        ("both", "effect"),
        ("both", "exchanged"),
        ("amplified", "effect"),
        ("amplified", "practice"),
    ),
    order=(
        ("outcome", "early"),
        ("effect", "outcome"),
        ("sensitive", "outcome"),
        ("both", "effect"),
        ("both", "exchanged"),
        ("amplified", "effect"),
    ),
)


def extensions(driver, reader):
    """Lock the development nominations before running either independent study."""
    for k in (driver, reader):
        if k not in joint.SCREEN_MODELS or k in ("w3072", "cm3072"):
            raise ValueError("Nominate a screened action-learning recipe")
    selected = joint.SCREEN[driver[:-4]]
    methods = {"practice": "motor_only", "steering": selected, "changes": "motor_only", "together": selected}
    action = (("steering", "practice"), ("together", "changes"), ("changes", "practice"), ("together", "steering"))
    order = (("steering", "practice"), ("together", "changes"), ("together", "steering"))
    adaptive = (("changes", "practice"), ("together", "steering"), ("together", "changes"))
    changing = ("changes", "together")
    if reader != driver:
        methods.update(reader=joint.SCREEN[reader[:-4]], paired=joint.SCREEN[reader[:-4]])
        action += (("reader", "practice"), ("paired", "changes"), ("paired", "together"))
        order += (("reader", "steering"), ("paired", "together"))
        adaptive += (("paired", "reader"), ("paired", "changes"))
        changing += ("paired",)
    combined = Series(
        "combined", 540000, 745400, 940000, methods, action, order, corners=True, changing=changing, adaptation=adaptive
    )
    other = {"changes": "motor_only", "together": selected, "long_changes": "motor_only", "long_together": selected}
    contrasts = (("long_together", "together"), ("long_changes", "changes"), ("long_together", "long_changes"))
    scaled = Series(
        "scaled",
        570000,
        745600,
        940000,
        other,
        contrasts,
        contrasts,
        corners=True,
        updates=12288,
        changing=tuple(other),
        short=("changes", "together"),
        adaptation=contrasts,
    )
    return combined, scaled


# Chosen by joint.nominations on the 32 development starts only. The report
# recomputes both choices from the recorded trials before accepting the files.
SERIES = {s.name: s for s in (FIRST, *extensions("df3072", "cx3072"))}


def model(series, case, i, *, file=None):
    path = file or series.path(case, i)
    if case == "parent":
        return post.check(path, "physics", i)
    cfg = series.schedule(case, i)
    net, info = policy.load(path)
    source = {"sha256": archive.digest(series.path("parent", i)), "seed": i, "step": post.schedule(i).updates}
    points = np.asarray(info["history"])
    if (
        info["recipe"] != asdict(cfg)
        or info["step"] != cfg.updates
        or info.get("source") != source
        or points.shape != (cfg.updates // REPORT, 7)
        or not np.isfinite(points).all()
        or not np.array_equal(points[:, 0], np.arange(REPORT, cfg.updates + 1, REPORT))
        or net.count != 101640
    ):
        raise ValueError("Wrong consequence training history, weights or predecessor")
    return net


def fit(series, case, i, *, resume):
    output = series.path(case, i)
    model(series, "parent", i)
    if case not in series.trainable or resume and output.is_file():
        model(series, case, i)
        return
    folder = cohort.TRAIN / f"consequence-{series.name}-{case}-{i}"
    if not resume and (folder.exists() or output.exists()):
        raise ValueError("Use --resume to validate and reuse this work")
    cfg = series.schedule(case, i)
    src = folder / f"step-{cfg.updates}.npz"
    if not src.is_file():
        import torch

        from . import train

        train.fit(cfg, folder, report=REPORT, initial=series.path("parent", i), resume=resume)
        torch.cuda.empty_cache()
    model(series, case, i, file=src)
    development.copy_once(src, output)
    model(series, case, i)
    print("Verified continuation", series.name, case, i, flush=True)


def goal_metadata(study, starts):
    return {
        "names": np.array(study.names),
        "sources": np.array([archive.digest(p) for p in study.paths]),
        "seeds": np.array(starts),
        "families": np.array(guards.ring.FAMILIES),
        "feedback": np.array(preference.FEEDBACK),
        "windows": np.array(preference.WINDOWS),
    }


def verify_goals(data, study, starts):
    meta = goal_metadata(study, starts)
    if set(data) != {*meta, "values"} or any(not np.array_equal(data[k], v) for k, v in meta.items()):
        raise ValueError("Wrong hidden-goal conditions or checkpoint")
    values = data["values"]
    expected = (len(study.names), len(starts), len(guards.ring.FAMILIES), 2, 3)
    if (
        values.shape != expected
        or not np.isfinite(values).all()
        or (abs(values) > 1.00001).any()
        or not np.array_equal(values[..., 0, 0], values[..., 1, 0])
    ):
        raise ValueError("Invalid reversal test or a change before feedback")


def goal_visit(task):
    path, seed = task
    net = policy.load(path)[0]
    return np.stack([preference.reversed_feedback(net, "full", seed, f) for f in guards.ring.FAMILIES])


def measure_goals(study, starts, jobs):
    meta = goal_metadata(study, starts)
    with ProcessPoolExecutor(jobs) as pool:
        rows = np.stack(list(pool.map(goal_visit, product(study.paths, starts))))
    values = rows.reshape(len(study.names), len(starts), *rows.shape[1:])
    return {**meta, "values": values}


def check(series, i, part, data):
    study = series.survey(i)
    starts = series.starts(part, i)
    if part == "practice":
        domain.validate(data, dict(zip(study.names, study.paths, strict=True)), starts)
    elif part == "preference":
        verify_goals(data, study, starts)
    elif part == "wiring":
        wiring.validate(data, study.readers(), starts)
    elif series.corners:
        joint.unpack(data, study, own=series.starts("own", i))
    else:
        slopes.unpack(data, study)


def read(series, i, part):
    with np.load(series.trial(part, i), allow_pickle=False) as raw:
        data = dict(raw)
    check(series, i, part, data)
    return data


def collect(series, i, part, jobs):
    study = series.survey(i)
    starts = series.starts(part, i)
    if part == "practice":
        return domain.collect(dict(zip(study.names, study.paths, strict=True)), jobs, starts)
    if part == "preference":
        return measure_goals(study, starts, jobs)
    if part == "wiring":
        return wiring.collect(study.readers(), starts, jobs=jobs)
    if series.corners:
        return joint.collect(study, jobs, own=series.starts("own", i))
    return slopes.collect(study, jobs)


def compare(data, recorded):
    if set(data) != set(recorded):
        raise ValueError("Unexpected replayed fields")
    for field, x in data.items():
        y = recorded[field]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("Changed field shape or dtype for " + field)
        if x.dtype.kind == "f":
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-8, equal_nan=False, err_msg=field)
        else:
            np.testing.assert_array_equal(x, y, err_msg=field)


def evaluate(series, fits, parts, jobs, *, resume, replay):
    for i in fits:
        for case in series.cases:
            model(series, case, i)
        for part in parts:
            path = series.trial(part, i)
            if path.exists() and not replay:
                if not resume:
                    raise ValueError("Use --resume to validate the existing measurements")
                read(series, i, part)
                continue
            if replay:
                recorded = read(series, i, part)
            print("Measuring", series.name, i, part, flush=True)
            data = collect(series, i, part, jobs)
            check(series, i, part, data)
            if replay:
                compare(data, recorded)
            else:
                archive.output(path, **data)
                compare(data, read(series, i, part))
            print("Replayed" if replay else "Recorded", series.name, i, part, flush=True)


def validate():
    inventory = set()
    for series in SERIES.values():
        for i in cohort.FITS:
            for case in series.cases:
                model(series, case, i)
                inventory.add(series.path(case, i))
            for part in PARTS:
                read(series, i, part)
                inventory.add(series.trial(part, i))
    if {p for p in inventory if ROOT in p.parents} != set(ROOT.rglob("*.npz")):
        raise ValueError("Check the consequence study inventory")
    return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}


def measures(v, parent, connections, j):
    """Lag-specific metrics. Use one mean per training block for all comparisons."""
    lag = str(archive.DELAYS[j])
    row = v["tests"][lag]["160"]
    observed = connections[lag]["probed"]
    small = v["nudges"][lag]["160"]
    values = {
        "order": row["common"]["ordering"]["weighted"],
        "accuracy": row["common"]["ordering"]["accuracy"],
        "alternatives": row["common"]["alternatives"]["weighted"],
        "own_order": row["ordering"]["weighted"],
        "own_gain": row["choice"]["gain"],
        "possible": row["choice"]["possible"],
        **{k: row["choice"][k] for k in ("accepted", "harm", "overlooked", "declined")},
        **{"challenger_" + k: v for k, v in row["choice"]["challengers"].items()},
        "gain": row["common"]["choice"]["gain"],
        "chance": row["common"]["choice"]["over_uniform"],
        "mae": row["common"]["mae"],
        "zero": row["common"]["without"],
        "estimate": row["p"],
        "actual": row["win"],
        "brier": row["brier"],
        "body": row["body_brier"],
        "sensor": v["common_sensor"][j]["error"],
        "static": parent["sensor"][j]["stationary"],
        "substitution": v["common_sensor"][j]["estimated"] - parent["sensor"][j]["unchanged"],
        "nudge": small["order"]["weighted"],
        "nudge_gain": small["gain_w"],
        "nudge_possible": small["best_w"],
        "memory": observed["closed"]["gain"],
        "memory_coast": observed["coast"]["gain"],
        "wire_order": observed["closed"]["order"]["weighted"],
        "wire_accuracy": observed["closed"]["order"]["accuracy"],
        "motor_alignment": observed["closed"]["alignment"],
        "coast_alignment": observed["coast"]["alignment"],
        "coast_order": observed["coast"]["order"]["weighted"],
        "wire_both": observed["closed"]["both"],
        "memory_initial": connections[lag]["initial"]["closed"]["gain"],
        "memory_zero": connections[lag]["silent"]["closed"]["gain"],
        **{"order_" + ms: m["common"]["ordering"]["weighted"] for ms, m in v["tests"][lag].items()},
    }
    if not j:
        # All choices tie at 40 ms with a 40 ms delay.
        values["wire_first_order"] = observed["first"]["order"]["weighted"]
    if "corner" in v:
        c = v["corner"][lag]["wide"]["160"]
        private = v["own"][lag]["160"]["choice"]
        values.update(
            local_own_gain=private["gain"],
            local_own_possible=private["possible"],
            local_own_upside=private["challengers"]["upside"],
            local_own_downside=private["challengers"]["downside"],
        )
        values.update(
            corner_error=c["mae"],
            corner_zero=c["zero_mae"],
            flips=c["robust_both"],
            own_nudge=v["own"][lag]["160"]["order"]["weighted"],
        )
        if v["masked"]:
            values["masked_error"] = v["masked"][lag]["wide"]["160"]["mae"]
    return values


def block(series, i):
    study = series.survey(i)
    native = read(series, i, "native")
    simulation = (
        joint.summarize(native, study, own=series.starts("own", i))
        if series.corners
        else slopes.summarize(native, study)
    )
    connections = wiring.summary(read(series, i, "wiring"), series.starts("wiring", i))
    recovery = dict(zip(study.names, read(series, i, "preference")["values"].mean((1, 2)), strict=True))
    generated = domain.summary(
        read(series, i, "practice"), dict(zip(study.names, study.paths, strict=True)), series.starts("practice", i)
    )
    records = {}
    for case, v in simulation.items():
        by_lag = [measures(v, simulation["parent"], connections[case], j) for j in range(len(archive.DELAYS))]
        practice = generated[case]["common"]
        real, old = recovery[case]
        records[case] = {
            "mean": v["control"],
            "margins": v["timings"],
            "transfer": v["transfer"],
            "bodies": {**v["bodies"], **v["extra"]},
            "failures": v["failures"],
            "practice": {
                "order": practice["160"]["ordering"]["weighted"],
                "accuracy": practice["160"]["ordering"]["accuracy"],
                "gain": practice["160"]["choice"]["gain"],
                "own_gain": generated[case]["own"]["160"]["choice"]["gain"],
                "reward": generated[case]["own"]["reward"],
                "sensor": practice["sensor"],
            },
            "lags": by_lag,
            "order": float(np.mean([m["order"] for m in by_lag])),
            "memory": float(np.mean([m["memory"] for m in by_lag])),
            "gain": float(np.mean([m["gain"] for m in by_lag])),
            "own_gain": float(np.mean([m["own_gain"] for m in by_lag])),
            "goal": {
                "before": float(real[0]),
                "early": float(real[1]),
                "after": float(real[2]),
                "old": float(old[2]),
                "benefit": float(real[2] - old[2]),
            },
        }
    return records


def means(rows):
    if any(set(z) != set(rows[0]) for z in rows):
        raise ValueError("Metrics must agree across training blocks")

    def average(seq):
        xs = [v for v in seq if v is not None]
        return float(np.mean(xs)) if xs else None

    return {f: average(row[f] for row in rows) for f in rows[0]}


def summarize(series, blocks):
    if len(blocks) != len(cohort.FITS) or any(set(row) != set(series.cases) for row in blocks):
        raise ValueError("Expected complete paired blocks")
    records = {}
    for name in series.cases:
        values = [b[name] for b in blocks]
        failures = np.asarray([[row["failures"][b] for b in streaming.MAIN] for row in values])
        records[name] = {
            **means([{f: r[f] for f in ("mean", "transfer", "order", "memory", "gain", "own_gain")} for r in values]),
            "margins": np.mean([r["margins"] for r in values], axis=0).tolist(),
            "bodies": means([r["bodies"] for r in values]),
            "failures": dict(zip(streaming.MAIN, failures.sum(0).tolist(), strict=True)),
            "practice": means([r["practice"] for r in values]),
            "goal": means([r["goal"] for r in values]),
            "recoveries": [r["goal"]["after"] for r in values],
            "feedback_effect": statistics.effect([r["goal"]["benefit"] for r in values], np.zeros(len(values))),
            "lags": {str(lag): means([r["lags"][j] for r in values]) for j, lag in enumerate(archive.DELAYS)},
            "blocks": [r["mean"] for r in values],
            "orders": [r["order"] for r in values],
            "memory_effect": statistics.effect([r["memory"] for r in values], np.zeros(len(values))),
            "own_gain_effect": statistics.effect([r["own_gain"] for r in values], np.zeros(len(values))),
        }

    def tests(field, pairs):
        return statistics.family(
            {a + "-" + b: statistics.effect(records[a][field], records[b][field]) for a, b in pairs}
        )

    return {
        "fits": list(cohort.FITS),
        "records": records,
        "tests": tests("blocks", series.control),
        "ordering": tests("orders", series.order),
        "recovery": tests("recoveries", series.adaptation),
        "updates": series.updates,
    }


def summary():
    return {k: summarize(s, [block(s, i) for i in cohort.FITS]) for k, s in SERIES.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for k in ("train", "evaluate", "replay"):
        mode.add_argument("--" + k, action="store_true")
    parser.add_argument("--series", choices=SERIES, default="first")
    parser.add_argument("--fits", nargs="+", type=int, choices=cohort.FITS, default=list(cohort.FITS))
    parser.add_argument("--cases", nargs="+", help="Subset of training recipes")
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    series = SERIES[args.series]
    cases = args.cases or list(series.trainable)
    if (
        args.jobs < 1
        or not set(cases).issubset(series.trainable)
        or any(len(group) != len(set(group)) for group in (args.fits, cases, args.parts))
    ):
        parser.error("Provide valid, distinct training arms, starts and measurements")
    if args.train:
        for i, k in product(args.fits, cases):
            fit(series, k, i, resume=args.resume)
    else:
        if args.cases:
            parser.error("Matched visits require all cases together")
        evaluate(series, args.fits, args.parts, args.jobs, resume=args.resume, replay=args.replay)


if __name__ == "__main__":
    main()
