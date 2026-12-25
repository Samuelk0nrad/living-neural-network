"""Train from a shared wide parent and re-use the original controls at new starts."""

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from . import archive, cadence, capacity, cohort, development, policy
from .config import Recipe

ORIGINAL = ("longer", "expanded")


@dataclass
class Study:
    root: Path
    first: int
    parent: str
    train: tuple[str, ...]
    schedule: Callable[[str, int], Recipe]
    record_clipping: bool = False

    @property
    def cases(self):
        return (*ORIGINAL, *self.train)

    def path(self, case, i):
        self.schedule(case, i)
        return capacity.path(case, i, "online") if case in ORIGINAL else self.root / "models" / f"{case}-{i}.npz"

    def trial(self, case, i):
        self.schedule(case, i)
        return self.root / "trials" / f"{case}-{i}.npz"

    def folder(self, case, i):
        return cohort.TRAIN / f"{self.root.name}-{case}-{i}"

    def initial(self, i):
        return capacity.path("expanded", i, self.parent)

    def model(self, case, i, *, file=None):
        cfg = self.schedule(case, i)
        if case in ORIGINAL:
            return capacity.model(case, i, "online", file=file)
        net, info = policy.load(file or self.path(case, i))
        source = {
            "sha256": archive.digest(self.initial(i)),
            "seed": i,
            "step": capacity.step("expanded", i, self.parent),
        }
        history = np.asarray(info["history"])
        if (
            info["recipe"] != asdict(cfg)
            or info["step"] != cfg.updates
            or info.get("source") != source
            or history.shape != (cfg.updates // capacity.REPORT, 9 if self.record_clipping else 7)
            or (self.record_clipping and ((history[:, 7:] < 0).any() or (history[:, 7:] > 1).any()))
            or not np.isfinite(history).all()
            or not np.array_equal(history[:, 0], np.arange(capacity.REPORT, cfg.updates + 1, capacity.REPORT))
        ):
            raise ValueError("Wrong wide parent, learning schedule or update history")
        return net

    def fit(self, case, i, *, resume):
        if case not in self.train:
            raise ValueError("Both original controllers must be reused")
        cfg = self.schedule(case, i)
        capacity.model("expanded", i, self.parent)
        output = self.path(case, i)
        work = self.folder(case, i)
        if not resume and (work.exists() or output.exists()):
            raise FileExistsError("Verify the existing online run before resuming")
        if not output.is_file():
            from . import train

            train.fit(
                cfg,
                work,
                report=capacity.REPORT,
                initial=self.initial(i),
                resume=resume,
                record_clipping=self.record_clipping,
            )
            train.release_graphs()
            last = work / f"step-{cfg.updates}.npz"
            self.model(case, i, file=last)
            development.copy_once(last, output)
        self.model(case, i)
        print("Verified", self.root.name, case, i, flush=True)

    def starts(self, i):
        start = self.first + cohort.LIVES * capacity.FITS.index(i)
        return list(range(start, start + cohort.LIVES))

    def identity(self, case, i):
        return cadence.metadata(case, i, self.starts(i), self.path(case, i))

    def read(self, case, i):
        return cadence.read_trial(self.trial(case, i), self.identity(case, i))

    def validate(self):
        inventory = {self.trial(k, i) for k, i in product(self.cases, capacity.FITS)}
        inventory.update(self.path(k, i) for k, i in product(self.train, capacity.FITS))
        if set(self.root.rglob("*.npz")) != inventory:
            raise ValueError(f"Incomplete or unexpected {self.root.name} archive")
        for k, i in product(self.cases, capacity.FITS):
            self.model(k, i)
            self.read(k, i)
        return {str(p.relative_to(cohort.FOLDER)): archive.digest(p) for p in sorted(inventory)}

    def summary(self, comparisons):
        records = {}
        moved = {}
        for k in self.cases:
            records[k], moved[k] = cadence.describe([self.read(k, i) for i in capacity.FITS])
        return {"records": records, "traded": moved, "tests": comparisons(records)}

    def run(self, description):
        parser = argparse.ArgumentParser(description=description)
        mode = parser.add_mutually_exclusive_group(required=True)
        for k in ("train", "evaluate", "replay"):
            mode.add_argument("--" + k, action="store_true")
        parser.add_argument("--cases", nargs="+", choices=self.cases)
        parser.add_argument("--fits", nargs="+", type=int, choices=capacity.FITS, default=capacity.FITS)
        parser.add_argument("--jobs", type=int, default=4)
        parser.add_argument("--resume", action="store_true")
        parser.add_argument(
            "--packed-projection", action="store_true", help="Check and accelerate wide evaluation schedules"
        )
        args = parser.parse_args()
        if args.train and args.packed_projection:
            parser.error("The frozen CPU projection is for evaluation and replay only")
        cases = args.cases or (self.train if args.train else self.cases)
        if (
            args.jobs < 1
            or args.replay
            and args.resume
            or args.train
            and not set(cases).issubset(self.train)
            or any(len(set(group)) != len(group) for group in (cases, args.fits))
        ):
            parser.error(
                "Use positive jobs, distinct fits and methods and --resume only with training or evaluation. Reuse the two original files."
            )
        if args.train:
            for i, k in product(args.fits, cases):
                self.fit(k, i, resume=args.resume)
        else:
            with ProcessPoolExecutor(args.jobs) as pool:
                for i, k in product(args.fits, cases):
                    cadence.collect(
                        pool,
                        self.model(k, i),
                        self.trial(k, i),
                        self.identity(k, i),
                        resume=args.resume,
                        replay=args.replay,
                        packed=args.packed_projection,
                    )


def details(study, labels):
    from .tables import number, table

    records = study["records"]
    text = []
    for section, metric, cost in (
        ("Seven main bodies", "mean", "calls"),
        ("Four additional bodies", "transfer", "extra_calls"),
    ):
        text.extend(
            [
                "## " + section,
                table(
                    "Training|Requested|Traded|Always|Once|Calls" + ("|Moved" if metric == "mean" else ""),
                    [
                        [
                            label,
                            *(number(records[k][a][metric]) for a in ("requested", "traded", "always", "once")),
                            number(records[k]["requested"][cost], 3),
                            *([f"{study['traded'][k]:.1%}"] if metric == "mean" else []),
                        ]
                        for k, label in labels.items()
                    ],
                ),
            ]
        )
    text.extend(
        [
            (
                "Traded preserves the number of calls per life and instant. Always gets a second packet at every 40 ms midpoint. Once acts every 80 ms. "
                "The calls column shows average updates per 80 ms under Requested. Moved shows the share of all midpoint decisions changed by trading. "
                "The reward columns exclude any price deduction."
            ),
            cadence.time_table(records, labels),
            "## Requested reward by independent fit",
            table(
                "Training|" + "|".join(map(str, capacity.FITS)),
                [[label, *(number(v, 5) for v in records[k]["requested"]["blocks"])] for k, label in labels.items()],
            ),
        ]
    )
    return "\n\n".join(text) + "\n"
