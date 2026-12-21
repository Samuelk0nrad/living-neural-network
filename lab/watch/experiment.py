"""Private, demand-driven runs of the round-five checkpoints for the 3D viewer.

A decision is the unit of transport. It includes the five physical poses recorded
while that command was held. View state and the comparison never enter the agent.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from ..continual import demo
from ..continual.context import ContextAgent
from ..continual.gated import RecurrentAgent
from ..continual.lifetime import EARLY, ROUTE, STEPS, schedule
from ..continual.mixed import ROUTES
from ..continual.polar import PolarArm
from ..continual.rover import Rover
from ..continual.value import ValueAgent
from ..continual.wire_memory import WireAgent
from ..continual.wired import Wired
from ..transfer import TICKS
from ..transfer.heldout import SCENARIOS, Trial
from ..worlds.base import DT


@dataclass(frozen=True)
class Checkpoint:
    label: str
    file: str
    kind: str
    description: str

    def load(self, method, seed):
        net = demo.load(
            demo.FOLDER / self.file,
            recurrent=self.kind == "offset",
            wire=self.kind == "wire",
            centered=self.kind == "centered",
        )
        learner = {"offset": RecurrentAgent, "wire": WireAgent, "centered": ContextAgent, "fixed": ValueAgent}
        return learner[self.kind](net, method, seed)


# Paths are a closed list. Clients select an identifier, never a file.
MODELS = {
    "centered": Checkpoint(
        "Centered motion",
        "centered-motion-200.npz",
        "centered",
        "Learns how much each sensor matters. Fits the current goal from the last eight outcomes.",
    ),
    "mixed": Checkpoint(
        "Mixed horizon GRU",
        "wire-mixed-230.npz",
        "wire",
        "Carries memory for each wire. Trained on one-step and four-step predictions.",
    ),
    "wire": Checkpoint(
        "Wire GRU", "wire-gru-70.npz", "wire", "Carries a learned state for each wire across changes of body."
    ),
    "motion": Checkpoint(
        "Motion history", "motion-0.npz", "fixed", "Uses the last eight transitions to predict motion and reward."
    ),
    "learned": Checkpoint(
        "Rover study · GRU",
        "wire-switch-170.npz",
        "wire",
        "The recurrent model tested on an unfamiliar rover. No rovers appeared in pretraining.",
    ),
    "fixed": Checkpoint(
        "Rover study · history",
        "fixed-switch-170.npz",
        "fixed",
        "The paired eight-step model from the same rover experiment.",
    ),
    "ranking": Checkpoint(
        "Command ranking study",
        "centered-motion-310.npz",
        "centered",
        "Centered motion from the first training run in the study of alternative commands.",
    ),
    "switched": Checkpoint(
        "Motor switch training",
        "motor-switch-300.npz",
        "centered",
        "Half the training episodes included a hidden change of motor signs.",
    ),
    "steady": Checkpoint(
        "Steady motor training",
        "centered-motion-300.npz",
        "centered",
        "The same starting weights and physics as motor switch training, with constant wiring.",
    ),
    "path": Checkpoint(
        "Two-step training",
        "center-path-320.npz",
        "centered",
        "Predicts the second training outcome from its own forecast of the first.",
    ),
    "teacher": Checkpoint(
        "One-step training",
        "center-teacher-320.npz",
        "centered",
        "The same initial weights and pairs as two-step training, with measured history before each step.",
    ),
    "switch": Checkpoint(
        "Goal offset GRU",
        "switch-gru-0.npz",
        "offset",
        "Receives just two goal offsets. A supplied rule selects the smallest predicted distance.",
    ),
}
WORLDS = {
    "arm": "Reaching arm",
    "polar": "Telescoping arm",
    "tracker": "Moving target",
    "rover": "Rover",
    "delayed_rover": "Rover · 100 ms delay",
    "quad": "Quadcopter",
    "raw_drone": "Planar drone",
    "cartpole": "Cart and pole",
    "delayed_arm": "Arm · 100 ms delay",
}
TOURS = {
    "lab": ("Lab circuit", ROUTES["lab"]),
    "rovers": ("Rover circuit", ("rover", "delayed_rover", "rover")),
    "offsets": ("Goal offset circuit", SCENARIOS),
}
CONTROLS = {"neutral": "Zero commands", "random": "Random commands", "frozen": "Same model · frozen"}


def bodies(model):
    if model == "switch":
        return (*SCENARIOS, "offsets")
    return (*[key for key in WORLDS if key != "delayed_arm"], "lab", "rovers")


def references(model, learn):
    controls = ["neutral", "random"]
    if learn:
        controls.append("frozen")
    if model != "switch":
        controls.extend(key for key in MODELS if key not in (model, "switch"))
    return controls


def menu():
    available = {k: m for k, m in MODELS.items() if (demo.FOLDER / m.file).is_file()}

    def options(model, learn):
        return [key for key in references(model, learn) if key in CONTROLS or key in available]

    return {
        "type": "hello",
        "ticks": TICKS,
        "tickMs": round(1000 * DT),
        "steps": STEPS,
        "models": {
            k: {
                "label": m.label,
                "file": m.file,
                "info": m.description,
                "bodies": bodies(k),
                "kind": m.kind,
                "frozen": options(k, False),
                "slow": options(k, True),
            }
            for k, m in available.items()
        },
        "worlds": {**WORLDS, **{k: title for k, (title, _) in TOURS.items()}},
        "controls": CONTROLS,
        "tours": {key: [names[i] for i in ROUTE] for key, (_, names) in TOURS.items()},
    }


def make_body(name, seed, offset):
    if offset:
        return Trial(name, seed)
    if name == "polar":
        return PolarArm(seed)
    if name in ("rover", "delayed_rover"):
        return Rover(seed, delayed=name == "delayed_rover")
    return Wired(name, seed)


def pose(body, *, scene=False):
    """Call the world's side-effect-free view only. Never sample the sensors again."""
    if isinstance(body, (Rover, PolarArm)):
        return body.view()
    view = body._world.view()
    if "rot" in view:
        # Keep the room in the initial message. Skip the dense lidar visualization.
        fields = ["pos", "rot", "target", "down", "thrust", "reached"]
        if scene:
            fields.extend(("arm", "radius", "room", "boxes", "cylinders"))
        return {key: view[key] for key in fields}
    return view


class Pilot:
    """One private model and all of its paused bodies. Only measured outcomes update it."""

    def __init__(self, names, model, method, seed, offset):
        self.model = model
        self.agent = MODELS[model].load(method, seed) if model in MODELS else None
        self.offset = offset
        self.bodies = [make_body(name, seed + 100_000 * i, offset) for i, name in enumerate(names)]
        self.last = [0.0] * len(names)
        self.parameters = sum(w.size for w in self.agent.model.weights) if self.agent else 0
        self.total_crashes = 0

    def reading(self):
        values = self.body.observation
        return values if self.offset else np.append(values, self.last[self.index])

    def enter(self, index):
        self.index, self.body = index, self.bodies[index]
        self.motors = getattr(self.body, "motors", 2)
        self.sensors = len(self.body.observation)
        self.scores = []
        self.initial_crashes = self.body.crashes
        if self.agent is not None:
            self.agent.connect(len(self.reading()), self.motors)

    def plan(self, before, draw):
        explore, command, choices = draw
        if self.agent is None:
            return (np.zeros_like(command) if self.model == "neutral" else command), {}
        if self.offset:
            chosen = None
            if not explore:
                command = self.agent.choose(before, choices, horizon=2)
                chosen = int(np.flatnonzero(np.all(choices == command, axis=1))[0])
            return command, {
                "explore": bool(explore),
                "chosen": chosen,
                "readings": before.tolist(),
                "count": 0 if explore else len(choices),
            }

        # The same two-step decision as ValueAgent.choose and demo.trace. During
        # exploration score only the command already drawn, without replacing it.
        options = command[None] if explore else choices
        forecasts = self.agent.forecasts(before, options, horizon=2)
        rank = forecasts.sum(axis=1)
        chosen = int(rank.argmax())
        trace = {
            "explore": bool(explore),
            "readings": before[:-1].tolist(),
            "prediction": float(forecasts[chosen, 0]),
            "count": 0 if explore else len(choices),
            "chosen": None if explore else chosen,
            "scores": [] if explore else rank.tolist(),
        }
        if isinstance(self.agent, ContextAgent):
            gain = self.agent.model.adjust(self.agent.memory, self.agent.past)[-1]
            trace["gains"] = gain[:, 0].tolist()
        return options[chosen].copy(), trace

    def advance(self, draw, reversed_motors):
        before = self.reading()
        command, details = self.plan(before, draw)
        poses = []
        crashes = self.body.crashes
        reward = self.body.step(-command if reversed_motors else command, on_tick=lambda: poses.append(pose(self.body)))
        self.last[self.index] = reward
        self.scores.append(reward)
        self.total_crashes += self.body.crashes - crashes
        if self.agent is not None:
            change = self.reading() - before
            if self.offset:
                self.agent.observe(command, change)
            else:
                self.agent.observe(command, change, before=before)
        return {
            **details,
            "action": command.tolist(),
            "reward": float(reward),
            "mean": float(np.mean(self.scores)),
            "early": float(np.mean(self.scores[:EARLY])),
            "crashes": self.body.crashes - self.initial_crashes,
            "totalCrashes": self.total_crashes,
            "poses": poses,
        }


class Experiment:
    """One socket owns this state. A single body continues across 20-second windows.

    Circuits follow the original six visits and stop. Each returning body keeps
    its physical state and previous reward. The learner survives every visit.
    """

    def __init__(self, *, model="centered", body="arm", seed=27100, method="frozen", reference="neutral"):
        if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
            raise ValueError("Choose a whole seed from 0 to 2147483647.")
        if not isinstance(model, str) or model not in MODELS or body not in bodies(model):
            raise ValueError("Choose a supported checkpoint and body.")
        if method not in ("frozen", "slow") or reference not in references(model, method == "slow"):
            raise ValueError("Choose a supported update rule and comparison.")
        self.model, self.method, self.body, self.seed = model, method, body, seed
        self.names = TOURS[body][1] if body in TOURS else (body,)
        self.offset = model == "switch"
        self.primary = Pilot(self.names, model, method, seed, self.offset)
        control = model if reference == "frozen" else reference
        self.reference = Pilot(self.names, control, "frozen" if reference == "frozen" else method, seed, self.offset)
        self.number = 0
        self.finished = False
        self.reversed = self.altered = False
        self.enter(0)

    def enter(self, visit):
        self.visit = visit
        self.index = ROUTE[visit] if self.body in TOURS else 0
        for pilot in self.primary, self.reference:
            pilot.enter(self.index)
        self.draws = schedule(self.seed, visit, self.primary.motors, STEPS, grid=self.offset)
        # A single physical snapshot per round suffices for the optional audit.
        # Reconstruct a prefix from issued commands. Never rerun or clone training.
        self.origin = deepcopy(self.primary.body)
        self.commands = []

    def start(self):
        return {
            "type": "ready",
            "name": self.names[self.index],
            "index": self.index,
            "visit": self.visit,
            "scene": pose(self.primary.body, scene=True),
            "other": pose(self.reference.body),
            "parameters": self.primary.parameters,
            "sensors": self.primary.sensors,
            "motors": self.primary.motors,
        }

    def step(self, reverse=False):
        if self.finished:
            raise ValueError("This circuit has finished. Restart to run it again.")
        if type(reverse) is not bool:
            raise ValueError("Motor reversal must be on or off.")
        local = self.number % STEPS
        switch = None
        if self.number and not local:
            self.enter(self.visit + 1)
            if self.body in TOURS:
                switch = self.start()
        self.altered |= reverse
        self.reversed = reverse
        draw = self.draws[local]
        primary = self.primary.advance(draw, reverse)
        control = self.reference.advance(draw, reverse)
        self.commands.append((np.array(primary["action"]), reverse, primary["reward"], primary["chosen"]))
        self.number += 1
        self.finished = self.body in TOURS and self.number == STEPS * len(ROUTE)
        return {
            "type": "step",
            "number": self.number,
            "visit": self.visit,
            "step": local + 1,
            "transition": switch,
            "finished": self.finished,
            "reversed": self.reversed,
            "altered": self.altered,
            "model": primary,
            "reference": control,
        }

    def inspect(self, number):
        """Check a completed choice on isolated simulator copies without advancing either run."""
        from ..continual.candidates import evaluate_candidates

        if type(number) is not int or not self.visit * STEPS < number <= self.number:
            raise ValueError("Select a completed decision in the current round.")
        index = (number - 1) % STEPS
        _, reverse, observed, chosen = self.commands[index]
        if chosen is None:
            raise ValueError("Random exploration has no ranked proposals.")
        body = deepcopy(self.origin)
        for action, flip, _, _ in self.commands[:index]:
            body.step(-action if flip else action)
        proposals = self.draws[index][2]
        values = evaluate_candidates(body, proposals, reverse=reverse)
        if values[chosen, 0] != observed:
            raise ValueError("The chosen command did not reproduce. No diagnostic is available.")
        return {"type": "inspection", "number": number, "proposals": proposals.tolist(), "outcomes": values.tolist()}
