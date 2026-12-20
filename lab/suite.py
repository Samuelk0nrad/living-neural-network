"""The standard lives every brain goes through, and how they are scored.

Every score is a performance between 0 and 1: 0 is what you get by doing nothing or
by flailing randomly (whichever is better), 1 is a hand-written expert controller
that sees the true state of the world.
"""

from __future__ import annotations

import numpy as np

from .life import Life, Phase, Record
from .worlds import DT

SOLO = ("tracker", "cartpole", "drone", "forager", "arm")
SENSES = ("see", "hear")  # the tracker steered by a raw picture or by raw sound
FLIGHT = ("pilot", "course")  # the raw quadcopter in an empty room and among obstacles
# Bodies as a real machine has them: noisy and late senses, sluggish motors (lab/worlds/rough.py).
# Open to builders, part of `--lives all`, and reported as the score `rough`, which is not yet
# part of `overall` (the brains measured before 19 December noon were not built with them).
ROUGH = ("rough_drone", "rough_arm", "rough_cartpole", "rough_pilot")
# The tracker steered by a real colour picture: a camera above a patterned floor with several
# things on it (lab/worlds/scene.py). Open to builders. Not part of `--lives all`, because the
# picture has 49,152 numbers per tick and a brain without a front end for pictures cannot hold
# them; run them with `--lives camera`. Reported as the score `camera`, outside `overall`.
CAMERA = ("look", "look_twin")
# Exam lives: bodies that brain builders must not run, read or tune on. Only the project
# lead runs them (`--lives exam`), to see how a brain copes with bodies nobody prepared
# it for. They are not part of `--lives all` and not part of the overall score.
EXAM = ("exam_boat", "exam_beam", "exam_shower", "exam_rough")

EARNED = 0.2  # "kept" only counts for something that was learned to at least this level
# Lives that ask what is left on a return. Their reference runs keep a mean for every second,
# so that a few seconds of a life can be measured against the expert in the same seconds.
MEMORY = ("motor_flip", "two_bodies")
SONAR_ONLY = 0.55  # what a hand-written controller reaches with the sonar alone (measured)

LIVES = {
    life.name: life
    for life in [
        # One body for a whole life: can the brain learn it, and how fast?
        *(Life(world, (Phase(world, 20),)) for world in SOLO),
        # The same tracker, steered by a picture or by sound instead of the camera.
        Life("see", (Phase("tracker", 20, {"camera": False, "retina": True}),)),
        Life("hear", (Phase("tracker", 20, {"camera": False, "ears": True}),)),
        # A quadcopter with four raw rotors and no stabilisation: first an empty room, then obstacles.
        Life("pilot", (Phase("quad", 20, {"course": "open"}),)),
        Life("course", (Phase("quad", 20, {"course": "mixed"}),)),
        # Something changes and the brain has to adapt.
        Life("motor_flip", (Phase("tracker", 25, events=((10, "flip:thrust"), (20, "flip:thrust"))),)),
        Life("arm_flip", (Phase("arm", 20, events=((10, "flip:muscles"),)),)),
        Life("rule_swap", (Phase("forager", 40, events=((20, "swap_rule"),)),)),
        # Devices are plugged in or fail mid-life.
        Life("plug_sensor", (Phase("tracker", 20, {"camera": False, "sonar": True}, ((10, "plug:camera"),)),)),
        Life("lose_sensor", (Phase("tracker", 20, {"sonar": True}, ((10, "fail:camera"),)),)),
        Life("plug_motor", (Phase("tracker", 20, {"y_motor": False}, ((10, "plug:y_motor"),)),)),
        Life("junk", (Phase("tracker", 20, {"junk": True}),)),
        # Two bodies in one life: does it still know the first when it comes back?
        Life(
            "two_bodies",
            (
                Phase("tracker", 10, body="a"),
                Phase("arm", 10, body="b"),
                Phase("tracker", 5, body="a"),
                Phase("arm", 5, body="b"),
            ),
        ),
        # The target disappears for a second at a time: only a brain with inner state keeps tracking.
        Life("blink", (Phase("tracker", 20, {"blink": True}),)),
        # Noisy senses that arrive two ticks late, and motors that need a tenth of a second.
        *(Life(f"rough_{body}", (Phase("rough", 20, {"body": body}),)) for body in ("drone", "arm", "cartpole")),
        # The raw quadcopter with a little noise, one tick late, and never put back twice the same way.
        Life(
            "rough_pilot",
            (Phase("rough", 20, {"body": "quad", "course": "open", "noise": 0.01, "delay": 1, "lag": 0.0, "toss": 1.0}),),
        ),
        # A real colour picture instead of the exact camera; in the second life one other thing
        # has the target's shape and colours and differs only by its pattern.
        Life("look", (Phase("scene", 20),)),
        Life("look_twin", (Phase("scene", 20, {"twin": True}),)),
        # The exam (see EXAM above).
        Life("exam_boat", (Phase("boat", 20),)),
        Life("exam_beam", (Phase("beam", 20),)),
        Life("exam_shower", (Phase("shower", 20),)),
        Life("exam_rough", (Phase("tracker", 20, {"rough": True}),)),
    ]
}

PROPERTIES = ("competence", "speed", "adaptation", "plug", "memory", "state", "senses", "flight")
# Partial runs are useful to a builder, but they must not compete with complete scores.
REQUIRED = {
    "competence": SOLO,
    "speed": SOLO,
    "adaptation": ("motor_flip", "arm_flip", "rule_swap"),
    "plug": ("plug_sensor", "plug_motor", "lose_sensor", "junk", "tracker"),
    "memory": MEMORY,
    "state": ("blink",),
    "senses": SENSES,
    "flight": FLIGHT,
    "rough": ROUGH,
    "camera": CAMERA,
    "exam": EXAM,
}
REQUIRED["overall"] = tuple(dict.fromkeys(life for key in PROPERTIES for life in REQUIRED[key]))
BIN = round(10 / DT)  # learning curves are stored in 10-second bins


def partial_scores(lives, scores) -> dict[str, list[str]]:
    """For each incomplete score, list the lives still needed to compare it."""
    missing = {key: [life for life in REQUIRED[key] if life not in lives] for key in scores if key in REQUIRED}
    return {key: absent for key, absent in missing.items() if absent}


def segment_means(record: Record, seconds=False) -> list[dict]:
    """Mean valence per segment, overall and for tagged ticks only; with `seconds` also second by second."""
    means = []
    step = round(1 / DT)
    for s in record.segments:
        valence, tags = record.valence[s.start : s.stop], record.tags[s.start : s.stop]
        tagged = float(valence[tags == 1].mean()) if np.any(tags == 1) else None
        means.append({"all": float(valence.mean()), "tagged": tagged})
        if seconds:
            means[-1]["seconds"] = [float(valence[i : i + step].mean()) for i in range(0, len(valence), step)]
    return means


class Performance:
    """Turns the raw valence of one life (several seeds) into scores between 0 and 1."""

    def __init__(self, records: list[Record], references: list[dict]):
        self.records = records
        self.references = references
        self.segments = records[0].segments
        self.floor, self.ceiling = {}, {}
        for key in ("all", "tagged"):
            for i in range(len(self.segments)):
                mean = {}
                for policy in ("expert", "random", "still"):
                    values = [ref[policy][i][key] for ref in references if ref[policy][i][key] is not None]
                    mean[policy] = np.mean(values) if values else np.nan
                self.floor[key, i] = max(mean["random"], mean["still"])
                self.ceiling[key, i] = mean["expert"]

    def __call__(self, segment: int, first: float | None = None, last: float | None = None, tagged=False) -> float | None:
        """Performance in a segment, or in its first / last minutes; mean over seeds."""
        values = self.per_seed(segment, first, last, tagged)
        return float(np.mean(values)) if values else None

    def per_seed(self, segment, first=None, last=None, tagged=False) -> list[float]:
        s = self.segments[segment]
        start, stop = s.start, s.stop
        if first is not None:
            stop = min(stop, start + round(first * 60 / DT))
        if last is not None:
            start = max(start, stop - round(last * 60 / DT))
        key = "tagged" if tagged else "all"
        floor, ceiling = self.floor[key, segment], self.ceiling[key, segment]
        values = []
        for record in self.records:
            valence = record.valence[start:stop]
            if tagged:
                valence = valence[record.tags[start:stop] == 1]
                if not len(valence):
                    continue  # a shortened blink run may finish before the first blackout
            if ceiling == floor:
                raise ValueError(f"No gap between reference policies in segment {segment}. Increase --scale.")
            values.append((float(valence.mean()) - floor) / (ceiling - floor))
        return values

    def stretch(self, segment: int, start: int, stop: int, from_end=False) -> float:
        """Performance between two whole seconds of a segment (or counted back from its end); mean over seeds.

        Measured against the reference runs in the same seconds, not against their mean over
        the segment: in a short stretch the task itself can be easier or harder than usual
        (a target that has just jumped), and that must not count for or against the brain.
        Needs reference runs that keep every second (the lives in MEMORY).
        """
        s = self.segments[segment]
        ticks = s.stop - s.start
        step = round(1 / DT)
        length = (ticks + step - 1) // step
        if not length:
            raise ValueError("A memory segment must contain at least one tick. Increase --scale.")
        if from_end:
            start, stop = length - stop, length - start
        start = min(max(start, 0), length - 1)  # a shortened life (`--scale`) can be shorter than the stretch
        stop = min(max(stop, start + 1), length)
        # A scaled life may end partway through its last second. Count the same
        # ticks in both the references and the brain, without touching the next body.
        weights = None
        if stop == length and ticks % step:
            weights = [step] * (stop - start - 1) + [ticks % step]
        mean = {}
        for policy in ("expert", "random", "still"):
            mean[policy] = np.mean([
                np.average(ref[policy][segment]["seconds"][start:stop], weights=weights) for ref in self.references
            ])
        floor, ceiling = max(mean["random"], mean["still"]), mean["expert"]
        if ceiling == floor:
            raise ValueError("No reference gap in a memory window. Increase --scale.")
        lo, hi = s.start + start * step, min(s.stop, s.start + stop * step)
        value = np.mean([record.valence[lo:hi].mean() for record in self.records])
        return float((value - floor) / (ceiling - floor))

    def curve(self) -> list[float]:
        """Performance in 10-second bins over the whole life, mean over seeds."""
        out = []
        for i, s in enumerate(self.segments):
            floor, ceiling = self.floor["all", i], self.ceiling["all", i]
            for start in range(s.start, s.stop, BIN):
                stop = min(start + BIN, s.stop)
                mean = np.mean([r.valence[start:stop].mean() for r in self.records])
                out.append(round(float((mean - floor) / (ceiling - floor)), 4))
        return out

    def prediction_skill(self) -> float | None:
        """1 = perfect prediction of the next senses, 0 = no better than 'nothing changes'."""
        mine = sum(s.prediction_error for r in self.records for s in r.segments)
        naive = sum(s.persistence_error for r in self.records for s in r.segments)
        return None if naive == 0 else 1 - mine / naive


def clip(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def memory(p: Performance, first: int, again: int, before: int) -> tuple[float, float]:
    """What is left when the brain returns to something it knew: (kept, held).

    kept: is it at once as good as when it left? The first 5 seconds after the return,
    between the first 5 seconds of the first meeting (what a newcomer does: 0) and the last
    minute before leaving (1). A window of seconds, because a brain that relearns within
    half a minute has not remembered.
    held: does it stay that good? Seconds 5 to 30 after the return against the last minute
    before leaving. A brain can come back knowing a body and damage what it knows.
    `first`, `again` and `before` are the segments of the first meeting, of the return and
    of the time before leaving. Both numbers are 0 if it never learned the thing.
    """
    trained = p.stretch(before, 0, 60, from_end=True)
    if trained <= EARNED:
        return 0.0, 0.0
    new, back, then = p.stretch(first, 0, 5), p.stretch(again, 0, 5), p.stretch(again, 5, 30)
    # A brain that is good within its first 5 seconds with something new has nothing to remember.
    kept = clip((back - new) / (trained - new)) if trained - new > 0.15 else clip(back / trained)
    return kept, clip(then / trained)


def measure(name: str, p: Performance) -> dict[str, float | None]:
    """The numbers one life contributes."""
    if name in SOLO or name in SENSES or name in FLIGHT or name in ROUGH or name in CAMERA or name in EXAM:
        return {"learn": p(0), "final": p(0, last=5)}
    if name == "motor_flip":  # reversed at minute 10, back to normal at minute 20
        kept, held = memory(p, first=1, again=2, before=0)
        out = {"before": p(0, last=1), "after": p(1), "after_final": p(1, last=3), "back": p(2, first=0.5)}
        return {**out, "kept": kept, "held": held}
    if name in ("arm_flip", "rule_swap"):
        return {"before": p(0, last=3), "after": p(1), "after_final": p(1, last=3)}
    if name == "junk":
        return {"final": p(0, last=5)}
    if name == "plug_sensor":
        before, after = p(0, last=3), p(1, last=5)
        base = max(before, 0.0)
        gain = clip((after - base) / (1 - base)) if base < 0.95 else 1.0
        return {"before": before, "after": after, "gain": gain}
    if name == "lose_sensor":
        return {"before": p(0, last=3), "after": p(1, last=5)}
    if name == "plug_motor":
        return {"before": p(0, last=3), "after": p(1), "after_final": p(1, last=5)}
    if name == "two_bodies":
        out = {}
        for body, (first, again) in {"a": (0, 2), "b": (1, 3)}.items():
            out[f"{body}_trained"] = p(first, last=1)
            out[f"{body}_back"] = p(again, first=0.5)
            out[f"{body}_kept"], out[f"{body}_held"] = memory(p, first=first, again=again, before=first)
        return out
    if name == "blink":
        return {"visible": p(0, last=10), "hidden": p(0, last=10, tagged=True)}
    raise KeyError(name)


def properties(lives: dict[str, dict[str, float]]) -> dict[str, float]:
    """One score between 0 and 1 per property we want from a living brain, and their mean.

    An individual property on a subset of its lives is a provisional score.
    `overall` requires all the standard lives. A result with rough lives also gets `rough`, one with camera lives
    `camera` and one with exam lives `exam`; all three are kept out of `overall`. A new
    property needs a name in PROPERTIES and a line in `scores` below.
    """

    def mean(values):
        values = [clip(v) for v in values if v is not None]
        return float(np.mean(values)) if values else None

    def get(life, key):
        return lives[life][key] if life in lives else None

    def known(life, prefix):
        """Knew it at once on the return and still knew it half a minute later."""
        if life not in lives or f"{prefix}held" not in lives[life]:
            return None  # missing, or measured with the old 30-second windows
        return lives[life][f"{prefix}kept"] * lives[life][f"{prefix}held"]

    clean = get("tracker", "final")
    ignores_junk = None
    if "junk" in lives and clean is not None:
        ignores_junk = clip(lives["junk"]["final"] / clean) if clean > 0.2 else 0.0

    # Measured against a fixed yardstick, not against another life's numbers.
    kept_sensor = None
    if "lose_sensor" in lives:
        kept_sensor = clip(lives["lose_sensor"]["after"] / SONAR_ONLY)

    scores = {
        "competence": mean(get(w, "final") for w in SOLO),
        "speed": mean(get(w, "learn") for w in SOLO),
        "adaptation": mean(get(life, "after") for life in ("motor_flip", "arm_flip", "rule_swap")),
        "plug": mean([get("plug_sensor", "gain"), get("plug_motor", "after_final"), kept_sensor, ignores_junk]),
        "memory": mean([known("two_bodies", "a_"), known("two_bodies", "b_"), known("motor_flip", "")]),
        "state": mean([get("blink", "hidden")]),
        "senses": mean(get(life, "final") for life in SENSES),
        "flight": mean(get(life, "final") for life in FLIGHT),
    }
    scores = {k: v for k, v in scores.items() if v is not None}
    complete_memory = all(known(life, prefix) is not None for life, prefix in (
        ("two_bodies", "a_"), ("two_bodies", "b_"), ("motor_flip", ""),
    ))
    if complete_memory and set(PROPERTIES) <= scores.keys() and set(REQUIRED["overall"]) <= lives.keys():
        scores["overall"] = float(np.mean([scores[key] for key in PROPERTIES]))
    rough = mean(get(life, "final") for life in ROUGH)
    if rough is not None:
        scores["rough"] = rough
    camera = mean(get(life, "final") for life in CAMERA)
    if camera is not None:
        scores["camera"] = camera
    exam = mean(get(life, "final") for life in EXAM)
    if exam is not None:
        scores["exam"] = exam
    return scores
