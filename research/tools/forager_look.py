"""What a brain does in the foraging pen: how far it travels, how long it presses against a wall, what it eats.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/forager_look.py forager 4 steady "senses:inner='steady'"
    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/tools/forager_look.py rule_swap 4 steady

Runs each named brain through the bench's life `forager` or `rule_swap` (seeds 0 to 2),
beside the three reference policies `expert`, `random` and `still`, and prints for
every five minutes, as means over the seeds:

    food, poison   bites per minute
    path           metres travelled per minute (full speed ahead is 30)
    wall           share of the time spent pressing against a wall
    in sight       share of the time with food somewhere in the eye
    near           share of the time with food in the eye closer than 0.3
                   (three quarters of a second away at full speed)

The valence of this body is silent except for a fifth of a second after a bite and
while it presses against a wall, so the bench's score says only whether a brain
eats. These numbers say what it does instead.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lab.brains import load
from lab.life import live
from lab.suite import LIVES
from lab.worlds import DT

REFERENCES = ("expert", "random", "still")
SEEDS = (0, 1, 2)
WINDOW = 5  # minutes
SIGHT = 0.9  # as in lab/worlds/forager.py


def one(job):
    life_name, spec, seed = job
    life = LIVES[life_name]
    ticks = sum(round(p.minutes * 60 / DT) for p in life.phases)
    log = {key: np.zeros(ticks, np.float32) for key in ("food", "poison", "path", "wall", "sight", "near")}
    last = {}

    def watch(tick, world, senses, actions, valence):
        if "pos" in last:
            log["path"][tick] = np.linalg.norm(world.pos - last["pos"])
            log["food"][tick] = world.eaten["food"] - last["food"]
            log["poison"][tick] = world.eaten["poison"] - last["poison"]
        last.update(pos=world.pos.copy(), food=world.eaten["food"], poison=world.eaten["poison"])
        log["wall"][tick] = world.bumped
        eye = np.asarray(senses["eye"]).reshape(-1, 3)
        brightest = eye[:, 0 if world.green_is_food else 1].max()
        log["sight"][tick] = brightest > 0
        log["near"][tick] = brightest > 1 - 0.3 / SIGHT

    if spec in REFERENCES:
        record = live(life, seed, policy=spec, watch=watch)
    else:
        record = live(life, seed, brain=load(spec)(seed), watch=watch)
    assert not record.error, record.error
    per_window = round(WINDOW * 60 / DT)
    rows = []
    for start in range(0, ticks, per_window):
        part = {key: values[start : start + per_window] for key, values in log.items()}
        rows.append(
            [
                part["food"].sum() / WINDOW,
                part["poison"].sum() / WINDOW,
                part["path"].sum() / WINDOW,
                part["wall"].mean(),
                part["sight"].mean(),
                part["near"].mean(),
            ]
        )
    return spec, seed, np.array(rows)


if __name__ == "__main__":
    life_name, jobs, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    work = [(life_name, spec, seed) for spec in (*REFERENCES, *specs) for seed in SEEDS]
    tables = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for spec, seed, rows in pool.map(one, work, chunksize=1):
            tables.setdefault(spec, []).append(rows)
    print(f"{life_name}, seeds {list(SEEDS)}, means over the seeds; per seed in brackets: food bites per minute")
    for spec, per_seed in tables.items():
        mean = np.mean(per_seed, axis=0)
        print(f"\n{spec}")
        print("  minutes   food  poison   path   wall  in sight   near")
        for index, row in enumerate(mean):
            seeds = "  ".join(f"{rows[index][0]:5.1f}" for rows in per_seed)
            print(
                f"  {index * WINDOW:2d} to {(index + 1) * WINDOW:2d} {row[0]:6.1f} {row[1]:7.1f} {row[2]:6.1f} "
                f"{row[3]:6.0%} {row[4]:9.0%} {row[5]:6.0%}   ({seeds})",
                flush=True,
            )
