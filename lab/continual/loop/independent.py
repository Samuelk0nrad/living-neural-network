"""Fit distinct controllers side by side while preserving all per-fit training records."""

import gc
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from . import coverage, development, lifetime, train


@dataclass
class Member:
    case: str
    i: int
    folder: Path
    recipe: train.Recipe
    initial: Path
    physical: bool = False
    parent: torch.nn.Module | None = field(default=None, init=False)
    multipliers: tuple | None = field(default=None, init=False)
    net: torch.nn.Module = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    source: dict = field(init=False)
    history: list = field(init=False)
    stats: list = field(default_factory=list, init=False)

    @property
    def limits(self):
        return self.physical and self.i == 1240 and self.case in ("gpu_lag", "extended")

    def options(self):
        if self.physical:
            return {"coverage": coverage.setting(self.case), "record_limits": self.limits}
        return {"lifetime": lifetime.setting(self.case)}

    def start(self, report, *, device="cuda", graph=True):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.net, self.source = train._initialize(self.recipe, self.initial, device)
        if self.physical:
            if self.case not in coverage.GPU:
                raise ValueError("Only the registered GPU continuations may share physical batches")
            spec = coverage.setting(self.case)
            self.source["coverage"] = spec
            self.source["threads"] = torch.get_num_threads()
            if device == "cuda":
                self.source["execution"] = {**coverage.EXECUTION, "graph": graph}
            if spec.get("restart"):
                self.multipliers = coverage.restart_multipliers(self.case, self.recipe.updates)
            if spec.get("preserve"):
                # Capture the original reference before restoring any trained weights.
                from .preserve import freeze

                self.parent = freeze(self.net)
        else:
            self.source["lifetime"] = lifetime.setting(self.case)
        step, self.history, state = train._resume(
            self.folder, self.net, self.recipe, self.source, device, graph, report
        )
        self.stats.clear()
        if self.physical:
            train._check_limits(self.folder, self.history, self.limits, 0.5)
        if (
            step % report
            or any(len(row) != 9 for row in self.history)
            or [row[0] for row in self.history] != list(range(report, step + 1, report))
        ):
            raise ValueError("Missing or incomplete training records")
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.recipe.lr, fused=device == "cuda")
        if state is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        # Both studies seed CPU draws by (stream, update). Neither uses the
        # implicit CUDA generator for sampling or the optimizer.
        return step

    def advance(self, j, values):
        rate = train._rate(self.recipe.lr, j, self.recipe.updates)
        if self.multipliers is not None:
            rate *= self.multipliers[j]
        norm = train._step(self.net, self.optimizer, rate, 0.5)
        self.stats.append(torch.cat((values, norm[None])))

    def checkpoint(self, step, report, *, device="cuda", graph=True):
        if len(self.stats) != report or step != (len(self.history) + 1) * report:
            raise ValueError("Incomplete training interval")
        batch, metrics, scale = train._summarize(self.stats, True, 0.5)
        if not np.all(np.isfinite(metrics)):
            raise FloatingPointError((self.i, step, metrics))
        if self.limits:
            train._record_limits(self.folder, step, batch, scale)
        self.stats.clear()
        self.history.append((step, *metrics))
        file = self.folder / f"step-{step}.npz"
        train.save(file, self.net, self.recipe, step, self.history, self.source, verify_existing=True)
        train._snapshot(self.folder, file, self.optimizer, device, graph, report)


def check_group(members, stop, report):
    if len(members) < 2 or len({m.i for m in members}) != len(members):
        raise ValueError("Need distinct independent fits")
    if len({m.folder.resolve() for m in members}) != len(members) or len({(m.case, m.physical) for m in members}) != 1:
        raise ValueError("Expected distinct directories for one treatment")
    cfg = members[0].recipe
    if (
        cfg.pretrain
        or cfg.reuse
        or cfg.clock != "online"
        or not cfg.stream
        or report < 1
        or (members[0].physical and report % 8)
        or any(m.i != m.recipe.seed for m in members)
        or not 1 <= stop <= cfg.updates
        or stop % report
        or cfg.updates % report
        or len({m.recipe.stream for m in members}) != len(members)
        or any(replace(m.recipe, seed=cfg.seed, stream=cfg.stream) != cfg for m in members)
    ):
        raise ValueError("Mismatched training schedules, streams or training budget")


def train_group(members, make_batch, *, stop, report, device="cuda", graph=True):
    """Catch up any partial checkpoint safely before processing full groups."""
    opts = {"device": device, "graph": graph}

    check_group(members, stop, report)
    start = time.perf_counter()
    steps = [m.start(report, **opts) for m in members]
    done = max(steps)
    if done > stop:
        raise ValueError("A saved fit is beyond the requested budget")
    # Interrupted while writing one checkpoint per member. Preserve the
    # completed files and finish only the lagging steps on the serial path.
    for member, step in zip(members, steps, strict=True):
        if step < done:
            train.fit(
                member.recipe,
                member.folder,
                report=report,
                stop=done,
                resume=True,
                initial=member.initial,
                record_clipping=True,
                **opts,
                **member.options(),
            )
            if device == "cuda":
                release_graphs()
            if member.start(report, **opts) != done:
                raise ValueError("Could not synchronize training progress")
    if done == stop:
        return
    batch = make_batch(members)
    print(
        "Ready",
        members[0].case,
        [m.i for m in members],
        "from",
        done,
        "to",
        stop,
        round(torch.cuda.memory_reserved() / 2**20) if device == "cuda" else 0,
        "MiB",
        flush=True,
    )
    for j in range(done, stop):
        values = batch(j)
        if values.shape != (len(members), 5):
            raise ValueError("Expected a complete row of training statistics per fit")
        for member, row in zip(members, values, strict=True):
            member.advance(j, row)
        if (j + 1) % report == 0:
            for member in members:
                member.checkpoint(j + 1, report, **opts)
            print(
                "drive",
                j + 1,
                members[0].case,
                [round(m.history[-1][1], 6) for m in members],
                round(time.perf_counter() - start, 2),
                "s",
                flush=True,
            )


def release_graphs():
    """The next fit can reuse memory held by a discarded capture or recovery pass."""
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def verify(case, fits, together, *, physical, existing=False):
    """Reproduce serial training, including every layout and one uneven interruption."""
    from tempfile import TemporaryDirectory

    study = coverage if physical else lifetime

    report = study.REPORT if existing else (16 if physical else 2)
    end = report if existing else 2 * report
    with TemporaryDirectory() as d:
        root = Path(d)
        members, expected = [], []
        for i in fits:
            study.model("parent" if physical else "expanded", i)
            cfg = study.schedule(case, i)
            path = coverage.path("parent", i) if physical else lifetime.initial(i)
            member = Member(case, i, root / f"group-{i}", cfg, path, physical)
            members.append(member)
            if existing:
                # Read only the original reference. Never restore its optimizer or
                # write to the real training folders during this verification.
                folder = study.folder(case, i)
                if not (folder / f"step-{end}.npz").is_file():
                    raise FileNotFoundError("Run the single-fit reference first or omit --existing")
            else:
                folder = root / f"reference-{i}"
                train.fit(
                    cfg,
                    folder,
                    report=report,
                    stop=end,
                    initial=path,
                    resume=True,
                    **member.options(),
                    record_clipping=True,
                )
                release_graphs()
            expected.append(folder)
        if not existing:
            # Only the first member made it to the checkpoint. The other
            # members must finish these steps before the group can resume.
            m = members[0]
            train.fit(
                m.recipe,
                m.folder,
                report=report,
                stop=report,
                initial=m.initial,
                resume=True,
                **m.options(),
                record_clipping=True,
            )
            release_graphs()
        together(members, report=report, stop=end)
        for member, ref in zip(members, expected, strict=True):
            for step in range(report, end + 1, report):
                name = f"step-{step}.npz"
                if (ref / name).read_bytes() != (member.folder / name).read_bytes():
                    raise ValueError(f"Grouped run changed {case} {member.i} at {step}")
                if member.limits:
                    name = f"norms-{step}.npy"
                    if (ref / name).read_bytes() != (member.folder / name).read_bytes():
                        raise ValueError(f"Different gradient clipping at {step}")
            if not existing:
                saved = torch.load(ref / "progress.pt", map_location="cpu", weights_only=True)["optimizer"]
                actual = member.optimizer.state_dict()
                if saved["param_groups"] != actual["param_groups"] or saved["state"].keys() != actual["state"].keys():
                    raise ValueError("Changed optimizer group or state inventory")
                for key, slots in saved["state"].items():
                    for name, value in slots.items():
                        if not torch.equal(value, actual["state"][key][name].cpu()):
                            raise ValueError(f"Changed optimizer {key} {name}")
            print("Matched serial", case, member.i, "through step", end, flush=True)


def fit(case, fits, together, *, physical, resume):
    study = coverage if physical else lifetime
    study.setting(case)
    if not fits or len(set(fits)) != len(fits):
        raise ValueError("Expected distinct fits")
    members = []
    for i in fits:
        study.model("parent" if physical else "expanded", i)
        folder, dest = study.folder(case, i), study.path(case, i)
        if not resume and (folder.exists() or dest.exists()):
            raise FileExistsError("Verify the existing training run before resuming")
        if dest.exists():
            study.model(case, i)
            continue
        path = coverage.path("parent", i) if physical else lifetime.initial(i)
        members.append(Member(case, i, folder, study.schedule(case, i), path, physical))
    if len(members) == 1:
        study.fit(case, members[0].i, resume=True)
    elif members:
        together(members, stop=members[0].recipe.updates, report=study.REPORT)
        for m in members:
            file = m.folder / f"step-{m.recipe.updates}.npz"
            study.model(case, m.i, file=file)
            development.copy_once(file, study.path(case, m.i))
    for i in fits:
        study.model(case, i)
        print("Verified", study.ROOT.name, case, i, flush=True)
