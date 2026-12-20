"""Four predeclared transfer checks. No rover sample participates in training."""

from copy import deepcopy
from itertools import product

from . import branches, joint, memory_probe, mixed_horizon
from .core import Agent
from .generalize import Baseline
from .lifetime import ROUTE, STEPS, lifetime
from .recurrent import RecurrentAgent
from .rover import Rover
from .run import arguments, run
from .value import ValueAgent
from .wire_memory import WireAgent

INITS = range(170, 176)
LIVES = 8
PROGRAMS = ("memory", "joint", "horizon", "data")
CONTROLS = ("neutral", "random")


def instances(seed):
    """Preserve each rover, including its queue and motion, between visits."""
    return [Rover(seed + i * 100_000, delayed=i == 1) for i in range(3)]


def returning(agent, seed, *, learned_goal=False, control=None, steps=STEPS):
    return lifetime(
        agent, seed, instances(seed), grid=not learned_goal, reward=learned_goal, baseline=control, steps=steps
    )


def starting(agent, seed, delayed, *, control=None, steps=STEPS):
    (visit,) = lifetime(agent, seed, [Rover(seed, delayed)], route=(0,), baseline=control, steps=steps)
    return {**visit, "seed": seed, "delayed": delayed}


def memory_cases(init, *, episodes=4096, epochs=6):
    for case in ("ordinary", "single"):
        model = memory_probe.fit_condition(init, case, episodes=episodes, epochs=epochs)
        yield case, RecurrentAgent, model, epochs * (episodes // 32)


def joint_cases(init, *, episodes=joint.EPISODES, epochs=joint.PASSES):
    for learned in (False, True):
        model, steps = joint.fit(init, learned, True, episodes=episodes, epochs=epochs)
        yield ("learned" if learned else "fixed"), (WireAgent if learned else ValueAgent), model, steps


def measure_returns(init, program, models, seeds, *, steps=STEPS):
    learned_goal = program == "joint"
    cases = {}
    for case, factory, model, updates in models:
        for method in ("slow", "frozen"):
            trials = []
            for seed in seeds:
                agent = factory(deepcopy(model), method, seed)
                visits = returning(agent, seed, learned_goal=learned_goal, steps=steps)
                trials.append({"seed": seed, "visits": visits})
            cases[case + "_" + method] = {
                "parameters": sum(w.size for w in model.weights),
                "updates": updates,
                "trials": trials,
            }
    for control in CONTROLS:
        cases[control] = {
            "trials": [
                {
                    "seed": seed,
                    "visits": returning(Baseline(), seed, learned_goal=learned_goal, control=control, steps=steps),
                }
                for seed in seeds
            ]
        }
    return {"init": init, "program": program, "cases": cases}


def measure_starts(init, program, models, seeds, *, teacher_updates=0, steps=STEPS):
    cases = {}
    for name, (model, updates) in models.items():
        trials = [
            starting(Agent(model, "frozen", seed), seed, delayed, steps=steps)
            for seed, delayed in product(seeds, (False, True))
        ]
        cases[name] = {
            "parameters": sum(w.size for w in model.weights),
            "updates": updates,
            "teacher_updates": teacher_updates if name.startswith("learned_") else 0,
            "trials": trials,
        }
    for control in CONTROLS:
        cases[control] = {
            "trials": [
                starting(Baseline(), seed, delayed, control=control, steps=steps)
                for seed, delayed in product(seeds, (False, True))
            ]
        }
    return {"init": init, "program": program, "cases": cases}


def measure(init, program):
    first = 24000 + (init - INITS.start) * LIVES
    seeds = range(first, first + LIVES)
    if program in ("memory", "joint"):
        cases = memory_cases if program == "memory" else joint_cases
        return measure_returns(init, program, cases(init), seeds)
    if program == "horizon":
        return measure_starts(init, program, mixed_horizon.fit(init), seeds)
    if program == "data":
        _, cost, students = branches.fit_students(init)
        return measure_starts(init, program, students, seeds, teacher_updates=cost)
    raise ValueError(f"Unknown transfer test: {program}")


if __name__ == "__main__":
    args = arguments(__doc__).parse_args()
    run(
        args,
        [(i, p) for p in PROGRAMS for i in INITS],
        measure,
        programs=PROGRAMS,
        route=ROUTE,
        steps=STEPS,
        delayed_index=1,
        lives=LIVES,
    )
