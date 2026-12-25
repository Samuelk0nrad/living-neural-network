"""Paired physical tests of small and large action changes and unassisted control."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from . import archive, direction, effects, policy, streaming
from .config import EFFECTS, GUIDANCE

MODELS = (*effects.MODELS, "bx3072", "by3072", "bz3072", "ca3072", "cb3072")
TRANSFER = tuple(b for b in archive.BODIES if b not in streaming.MAIN)


def pilots(root):
    return effects.pilots(root, MODELS, direction.STARTS, ("online", *EFFECTS, *GUIDANCE))


def _transfer(task):
    path, body, seeds, delay = task
    values, calls = streaming.rollout(policy.load(path)[0], body, seeds, delay, schedule=np.full((250, len(seeds)), 2))
    if not (calls == 2).all():
        raise ValueError("Each method must receive every measurement")
    return values[:, :4]


def collect(study, jobs):
    # The two instruments share no state. Assert the real visits and
    # every common prediction about the unchanged command agree.
    large = effects.collect(study, jobs)
    local = direction.collect(study.readers(), jobs, actor=study.names[0], starts=study.seeds)
    tasks = product(study.paths, TRANSFER, [study.seeds], archive.DELAYS)
    with ProcessPoolExecutor(jobs) as pool:
        extra = np.stack(list(pool.map(_transfer, tasks)))
    row = {
        **large,
        **{"small_" + k: v for k, v in local.items()},
        "transfer_bodies": TRANSFER,
        "transfer": extra.reshape(len(study.names), len(TRANSFER), 2, len(study.seeds), 4),
    }
    data = {k: np.asarray(v) for k, v in row.items()}
    unpack(data, study)
    return data


def unpack(data, study):
    large = {k: v for k, v in data.items() if not k.startswith("small_") and k not in ("transfer", "transfer_bodies")}
    local = {k[6:]: v for k, v in data.items() if k.startswith("small_")}
    effects.validate(large, study)
    direction.validate(local, study.names, actor=study.names[0], starts=study.seeds)
    extra = data["transfer"]
    if (
        not np.array_equal(data["transfer_bodies"], TRANSFER)
        or extra.shape != (len(study.names), len(TRANSFER), 2, len(study.seeds), 4)
        or not np.isfinite(extra).all()
        or (abs(extra[..., :3]) > 1.00001).any()
        or (extra[..., 3] < 0).any()
        or (extra[..., 3] % 1).any()
    ):
        raise ValueError("Check supplementary control measurements")
    if (
        not np.array_equal(local["trace"][..., 0, :], large["trace"][0, ..., 0, :])
        or not np.array_equal(local["forecast"][..., 0], large["common"][..., 0])
        or not np.allclose(local["actual"].mean(-1), large["control"][0], atol=1.0e-12, rtol=0.0)
    ):
        raise ValueError("Fixed history disagrees between small and large interventions")
    return large, local, extra


def summarize(data, study):
    large, local, extra = unpack(data, study)
    result = effects.summarize(large, study)
    shift = direction.summary(local, starts=study.seeds)
    for i, key in enumerate(study.names):
        result[key].update(
            transfer=float(extra[i, ..., 0].mean()),
            extra=dict(zip(TRANSFER, extra[i, ..., 0].mean((1, 2)).tolist(), strict=True)),
            nudges=shift[key],
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    archive.output(a.out, **collect(pilots(a.root), a.jobs))
