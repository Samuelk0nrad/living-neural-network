"""Prespecified paired comparisons for the four training queues.

All budgets are upper bounds. The scorer sees only final frozen student weights,
ordinary anonymous sensors and motors, and open development starts.
"""

from copy import deepcopy

TEMPLATES = {
    "slim": ("cold", 12, 4),
    "full": ("cold", 38, 4),
    "clutter": ("cold_clutter", 38, 4),
    "plane": ("flight", 8, 2),
    "arm": ("arm", 9, 3),
    "longarm": ("arm", 11, 5),
    "base": ("base", 6, 2),
    "hidden": ("hidden", 6, 2),
    "mechanism": ("mechanism", 8, 3),
}
PARENT = {
    "air": "flight-budget/models/long_run-{}.npz",
    "large": "capacity/models/expanded-{}-online.npz",
    "small": "capacity/models/longer-{}-online.npz",
    "prior": "capacity/models/longer-{}-physics.npz",
    "joint": "demonstration/models/long_{}.npz",
}
MOTION = {"twin": 0.5, "effect": 1.0, "relative": 1.0, "feedback": 0.0}
DEFAULT = [
    {"name": "plain"},
    {"name": "label", "teacher": 1},
    {"name": "fade", "teacher": 1, "fade_teacher": 0.65},
    {"name": "rattle", "teacher": 0.5, "fade_teacher": 0.8, "jitter": 0.24},
]
NOISE = [
    {"name": "plain"},
    {"name": "label", "teacher": 1},
    {"name": "jitter", "jitter": 0.24},
    {"name": "both", "teacher": 1, "jitter": 0.24},
]
REHEARSE = [
    {"name": "label", "teacher": 1},
    {"name": "weak", "teacher": 1, "refresh": 0.01, **MOTION},
    {"name": "strong", "teacher": 1, "refresh": 0.10, **MOTION},
    {"name": "wrong", "teacher": 1, "refresh": 0.10, "exchange": True, **MOTION},
]
PRETRAIN = [
    {"name": "skip", "teacher": 1, "scale": 0},
    {"name": "predict", "teacher": 1, "twin": 0.5, "feedback": 0},
    {"name": "motion", "teacher": 1, **MOTION},
    {"name": "wrong", "teacher": 1, "exchange": True, **MOTION},
]
STRENGTH = [
    {"name": "plain"},
    {"name": "mild", "teacher": 0.25},
    {"name": "label", "teacher": 1},
    {"name": "strong", "teacher": 4},
]


def shape(k):
    family, sensors, motors = TEMPLATES[k]
    return {"family": family, "sensors": sensors, "motors": motors}


def layout(names, windows, coached):
    return {
        "shapes": [shape(k) for k in names.split()],
        "windows": list(map(int, windows)),
        "coached": [c == "1" for c in coached],
    }


def recipes():
    single = layout("slim", "1", "1")
    flight = layout("slim", "4", "1")
    twin = layout("slim full", "44", "11")
    alone = layout("slim full", "11", "11")
    broad = layout("slim plane arm base base", "44211", "10000")
    hard = layout("slim full plane arm base base", "444211", "110000")
    more = layout("slim full plane arm longarm base hidden mechanism base", "444221111", "110000000")
    clutter = layout("slim clutter plane arm longarm base hidden mechanism base", "444221111", "110000000")
    aim = {
        "width": 128,
        "batch": 16,
        "steps": 64,
        "goals": 3072,
        "pre": 0,
        "goal_rate": 0.00035,
        "ramp": 64,
        "factored": True,
        "teacher_horizon": 16,
        "teacher_stride": 4,
        "lessons": DEFAULT,
    }
    quick = {"steps": 48, "teacher_stride": 2, "teacher_horizon": 8}
    # Each entry specifies one physically matched panel of four optimizations.
    # A family changes the distribution of experience. It does not enter the policy.
    return {
        "launch": ("air", aim | flight | quick),
        "pair": ("air", aim | twin | quick),
        "brief": ("air", aim | single | quick),
        "paired": ("air", aim | alone | quick),
        "many": ("air", aim | broad | quick),
        "twice": ("air", aim | twin | quick | {"goals": 6144}),
        "deep": ("air", aim | hard | quick | {"goals": 6144}),
        "twin": ("air", aim | twin),
        "hard": ("air", aim | hard),
        "flight": ("air", aim | flight),
        "broad": ("air", aim | broad),
        "alone": ("air", aim | single),
        "fresh": ("air", aim | alone),
        "response": ("air", aim | hard | {"lessons": REHEARSE}),
        "fast": ("air", aim | hard | quick),
        "precision": ("air", aim | twin | {"lessons": NOISE}),
        "contrast": ("air", aim | alone | {"batch": 8, "lessons": STRENGTH}),
        "memory": ("air", aim | hard | {"goal_rate": 0.0002, "goals": 6144, "lessons": NOISE}),
        "joint": ("joint", aim | hard | {"goal_rate": 0.0002, "goals": 6144, "lessons": NOISE}),
        "prior": ("air", aim | hard | {"pre": 1024, "pre_rate": 0.00012, "lessons": PRETRAIN}),
        "extra": ("air", aim | hard | {"pre": 2048, "pre_rate": 0.00012, "lessons": PRETRAIN}),
        "multi": ("air", aim | more | {"goals": 5120, "lessons": NOISE}),
        "horizon": ("air", aim | more | {"goals": 5120, "lessons": REHEARSE, "held_ticks": [1, 4]}),
        "noisy": ("air", aim | clutter | {"goals": 5120, "lessons": NOISE}),
        "scale": ("air", aim | hard | {"batch": 32, "lessons": NOISE}),
        "steps": ("air", aim | hard | {"goals": 6144, "lessons": NOISE}),
        "volume": ("air", aim | hard | {"batch": 16, "lessons": NOISE}),
        "smaller": ("small", aim | hard | {"goals": 4096, "lessons": NOISE}),
        "larger": ("large", aim | hard | {"goals": 4096, "lessons": NOISE, "width": 256}),
        "physics": ("prior", aim | hard | {"goals": 4096, "lessons": NOISE}),
        "search": ("air", aim | twin | {"teacher_iterations": 2}),
        "balance": ("air", aim | twin | {"goals": 6144, "lessons": NOISE}),
        "full": ("air", aim | layout("full", "4", "1") | {"lessons": NOISE}),
        "slim": ("air", aim | flight | {"lessons": NOISE}),
        "delayed": ("air", aim | twin | {"steps": 48, "teacher_horizon": 8, "teacher_stride": 2, "lessons": NOISE}),
        "long": ("air", aim | hard | {"goals": 8192, "batch": 32, "lessons": NOISE}),
        "durable": ("air", aim | more | {"goals": 10240, "batch": 32, "lessons": NOISE}),
        "all": ("air", aim | hard | {"goals": 4096, "teacher_stride": 16, "coached": [True] * 6, "lessons": NOISE}),
    }


def assignments():
    """Order the queues identically. Early comparisons finish before optional replications."""
    settings = recipes()
    core = ["launch", "pair", "fast", "contrast", "brief", "paired", "many", "twin", "hard"]
    mechanism = ["response", "prior", "extra", "flight", "broad", "volume", "scale", "steps"]
    depth = ["twice", "deep", "memory", "joint", "smaller", "larger", "physics", "precision", "delayed"]
    reserved = [
        "alone",
        "fresh",
        "horizon",
        "multi",
        "noisy",
        "search",
        "balance",
        "full",
        "slim",
        "long",
        "durable",
        "all",
    ]
    if sorted([*core, *mechanism, *depth, *reserved]) != sorted(settings):
        raise ValueError("A training recipe is missing or repeated")
    phases = [
        (core, 0),
        (mechanism[:3], 0),
        (core[:3], 4),
        (depth[:4], 0),
        (mechanism[3:], 0),
        (core[3:], 4),
        (mechanism[:3], 4),
        (depth[4:], 0),
        (reserved[:5], 0),
        (mechanism[3:], 4),
        (reserved[5:], 0),
        (["twice", "deep", "memory", "precision", "delayed"], 4),
    ]
    for slot in range(4):
        for names, extra in phases:
            for name in names:
                fit = 1241 + slot + extra
                parent, study = settings[name]
                # Four independent joint parents are available, numbered 1240 through 1243.
                pfit = fit - 1 if parent == "joint" else fit
                key = f"{name}-{fit}"
                study = deepcopy(study)
                study["seed"] = 5_810_000 + 1_000 * (fit - 1241)
                yield slot, key, PARENT[parent].format(pfit), study
