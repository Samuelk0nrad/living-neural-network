"""Run independent copies of one lifetime treatment together on one training GPU.

The regular single-fit runner remains the reference. Each copy owns its weights,
optimizer, clipping statistics, training tapes and portable checkpoints.
"""

import argparse
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from . import development, lifetime, train


@dataclass
class Member:
    case: str
    i: int
    folder: Path
    recipe: train.Recipe
    initial: Path
    net: torch.nn.Module = field(init=False)
    optimizer: torch.optim.Optimizer = field(init=False)
    source: dict = field(init=False)
    history: list = field(init=False)
    stats: list = field(default_factory=list, init=False)

    def start(self, report, *, device="cuda", graph=True):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.net, self.source = train._initialize(self.recipe, self.initial, device)
        self.source["lifetime"] = lifetime.setting(self.case)
        step, self.history, state = train._resume(
            self.folder, self.net, self.recipe, self.source, device, graph, report
        )
        self.stats.clear()
        if (
            step % report
            or any(len(row) != 9 for row in self.history)
            or [row[0] for row in self.history] != list(range(report, step + 1, report))
        ):
            raise ValueError("Missing or incomplete lifetime records")
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.recipe.lr, fused=device == "cuda")
        if state is not None:
            self.optimizer.load_state_dict(state["optimizer"])
        # Each CPU draw is individually seeded by (stream, update) inside a
        # forked generator. Neither the capture order nor the group uses an
        # implicit CUDA generator to sample the ongoing lives.
        return step

    def advance(self, j, values):
        rate = train._rate(self.recipe.lr, j, self.recipe.updates)
        norm = train._step(self.net, self.optimizer, rate, 0.5)
        self.stats.append(torch.cat((values, norm[None])))

    def checkpoint(self, step, report, *, device="cuda", graph=True):
        if len(self.stats) != report or step != (len(self.history) + 1) * report:
            raise ValueError("Incomplete lifetime interval")
        _, metrics, _ = train._summarize(self.stats, True, 0.5)
        if not np.all(np.isfinite(metrics)):
            raise FloatingPointError((self.i, step, metrics))
        self.stats.clear()
        self.history.append((step, *metrics))
        file = self.folder / f"step-{step}.npz"
        train.save(file, self.net, self.recipe, step, self.history, self.source, verify_existing=True)
        train._snapshot(self.folder, file, self.optimizer, device, graph, report)


def check_group(members, stop, report):
    if len(members) < 2 or len({m.i for m in members}) != len(members):
        raise ValueError("Need distinct independent fits")
    if len({m.folder.resolve() for m in members}) != len(members) or len({m.case for m in members}) != 1:
        raise ValueError("Expected distinct directories for one treatment")
    cfg = members[0].recipe
    if (
        cfg.pretrain
        or cfg.reuse
        or cfg.clock != "online"
        or not cfg.stream
        or report < 1
        or not 1 <= stop <= cfg.updates
        or stop % report
        or cfg.updates % report
        or len({m.recipe.stream for m in members}) != len(members)
        or any(replace(m.recipe, seed=cfg.seed, stream=cfg.stream) != cfg for m in members)
    ):
        raise ValueError("Mismatched lifetime schedules, streams or training budget")


def together(members, *, stop=lifetime.UPDATES, report=lifetime.REPORT):
    from .lifetime_group import GroupBatch

    check_group(members, stop, report)
    start = time.perf_counter()
    steps = [m.start(report) for m in members]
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
                lifetime=lifetime.setting(member.case),
            )
            if member.start(report) != done:
                raise ValueError("Could not synchronize lifetime progress")
    if done == stop:
        return
    sizes = members[0].recipe.batches()
    models = [m.net for m in members]
    # One layout is executed at a time, and all persistent buffers (including
    # gradient storage) live outside the shared temporary workspace.
    pool = torch.cuda.graph_pool_handle()
    stream = torch.cuda.Stream()
    batches = {}
    for layout in dict.fromkeys(sizes):
        s, a, variety = layout
        jobs = [(replace(m.recipe, sensors=s, motors=a, variety=variety), m.case) for m in members]
        batches[layout] = GroupBatch(models, jobs, pool=pool, stream=stream)
    print(
        "Ready",
        members[0].case,
        [m.i for m in members],
        "from",
        done,
        "to",
        stop,
        round(torch.cuda.memory_reserved() / 2**20),
        "MiB",
        flush=True,
    )
    for j in range(done, stop):
        values = batches[sizes[j % len(sizes)]](j)
        for member, row in zip(members, values, strict=True):
            member.advance(j, row)
        if (j + 1) % report == 0:
            for member in members:
                member.checkpoint(j + 1, report)
            print(
                "drive",
                j + 1,
                members[0].case,
                [round(m.history[-1][1], 6) for m in members],
                round(time.perf_counter() - start, 2),
                "s",
                flush=True,
            )


def fit(case, fits, *, resume):
    lifetime.setting(case)
    if not fits or len(set(fits)) != len(fits):
        raise ValueError("Expected unique lifetime fits")
    members = []
    for i in fits:
        lifetime.model("expanded", i)
        folder, dest = lifetime.folder(case, i), lifetime.path(case, i)
        if not resume and (folder.exists() or dest.exists()):
            raise FileExistsError("Verify the existing lifetime run before resuming")
        if dest.exists():
            lifetime.model(case, i)
            continue
        members.append(Member(case, i, folder, lifetime.schedule(case, i), lifetime.initial(i)))
    if len(members) == 1:
        lifetime.fit(case, members[0].i, resume=True)
    elif members:
        together(members)
        torch.cuda.empty_cache()
        for m in members:
            file = m.folder / f"step-{m.recipe.updates}.npz"
            lifetime.model(case, m.i, file=file)
            development.copy_once(file, lifetime.path(case, m.i))
    for i in fits:
        lifetime.model(case, i)
        print("Verified lifetime", case, i, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", required=True, choices=lifetime.ALL_TRAIN)
    parser.add_argument("--fits", nargs="+", type=int, required=True, choices=lifetime.FITS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("A treatment was repeated")
    torch.set_num_threads(1)
    for case in args.cases:
        fit(case, args.fits, resume=args.resume)


if __name__ == "__main__":
    main()
