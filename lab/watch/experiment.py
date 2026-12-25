"""Private, demand-driven runs of the trained checkpoints for the 3D viewer.

A decision is the unit of transport. It includes the physical poses recorded
while that command was held. View state and the comparison never enter the agent.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..continual import (
    adaptive_check,
    adaptive_reward,
    command_interval,
    command_scale,
    control_check,
    control_selection,
    demo,
    latency_check,
    motion_check,
    planning_check,
    practice_check,
    selection,
    timing_check,
    transfer_check,
)
from ..continual.adaptation import live_files as adaptation_files
from ..continual.attention import live_files
from ..continual.context import ContextAgent
from ..continual.crane import Crane
from ..continual.decisions import live_files as decision_files
from ..continual.gated import RecurrentAgent
from ..continual.lifetime import EARLY, ROUTE, STEPS, schedule
from ..continual.loop import live_files as loop_files
from ..continual.mixed import ROUTES
from ..continual.polar import PolarArm
from ..continual.proposals import live_files as proposal_files
from ..continual.rover import Rover
from ..continual.tanks import Tanks
from ..continual.tray import TiltTray
from ..continual.trust import live_files as trust_files
from ..continual.value import ValueAgent
from ..continual.wheel import Wheel
from ..continual.wire_memory import WireAgent
from ..continual.wired import Wired
from ..transfer import TICKS
from ..transfer.heldout import SCENARIOS, Trial
from ..worlds.base import DT
from .live_hidden import BODIES as HIDDEN_BODIES
from .live_hidden import HiddenGoal


@dataclass(frozen=True)
class Checkpoint:
    label: str
    file: str
    kind: str
    description: str
    folder: Path = demo.FOLDER
    calibration: str = "original"
    immediate: bool = False
    practice: bool = False
    cautious: bool = False
    timing: bool = False
    latency: bool = False
    control: bool = False
    effects: bool = False
    sampling: str = "uniform"
    ticks: int = TICKS
    menu_type: str = "fixed"
    reward_history: str | None = None
    gpu_spec: dict | None = None
    research_id: str | None = None

    @property
    def path(self):
        return self.folder / self.file

    def installed(self):
        trial = RESEARCH.get(self.research_id, {})
        if any(field in trial and not (self.folder / trial[field]).is_file() for field in ("base_file", "rank_file")):
            return False
        return self.path.is_file() and (
            self.research_id != "r7-transformer" or (self.folder / live_files.BASE_FILE).is_file()
        )

    def load(self, method, seed):
        if self.research_id is not None or self.gpu_spec is not None:
            if method != "frozen":
                raise ValueError("This research checkpoint uses fixed weights.")
            if self.research_id is not None:
                registry, _ = RESEARCH_FILES[self.research_id]
                net = registry.load(self.research_id, self.folder)
                if registry is loop_files:
                    return loop_files.Live(self.research_id, net, seed)
                if registry in (trust_files, proposal_files):
                    return net.make_agent(seed)
            else:
                from ..continual.attention import gpu_files

                net = gpu_files.load(self.gpu_spec, self.folder)
            return ContextAgent(net, method, seed)
        net = demo.load(
            self.path,
            recurrent=self.kind == "offset",
            wire=self.kind == "wire",
            centered=self.kind == "centered",
        )
        learner = {"offset": RecurrentAgent, "wire": WireAgent, "centered": ContextAgent, "fixed": ValueAgent}
        net = (
            adaptive_reward.configure(net, self.reward_history)
            if self.reward_history
            else selection.configure(net, self.calibration)
        )
        if self.cautious:
            return command_scale.ScaleAgent(
                net, seed, practice_check.RULE, practice_check.coefficients(), method=method
            )
        return learner[self.kind](net, method, seed)


TRANSFER = demo.FOLDER.with_name("round-6")
ATTENTION = demo.FOLDER.with_name("round-7")
DECISIONS = demo.FOLDER.with_name("round-8")
ADAPTATION = demo.FOLDER.with_name("round-9")
TRUST = demo.FOLDER.with_name("round-10")
PROPOSALS = demo.FOLDER.with_name("round-11")
LOOP = demo.FOLDER.with_name("round-12")
RESEARCH_FILES = {
    key: (registry, folder)
    for registry, folder in (
        (loop_files, LOOP),
        (proposal_files, PROPOSALS),
        (trust_files, TRUST),
        (adaptation_files, ADAPTATION),
        (live_files, ATTENTION),
        (decision_files, DECISIONS),
    )
    for key in registry.SPECS
}
RESEARCH = {key: registry.SPECS[key] for key, (registry, _) in RESEARCH_FILES.items()}
# Pin the complete nomination here. Loading the viewer needs only the checkpoint,
# independent of the development archive used by gpu_file_confirm.selected().
GPU_SPEC = {
    "init": 341,
    "case": "large-original/adaptive",
    "sha256": "78a1bee8bad33a13e3d405206b605eceb85e353dc389fd590cb247bfeddc7834",
    "parameters": 277818,
}
GPU_REFERENCES = ("adaptive", "candidate")
RESEARCH_REFERENCES = (*GPU_REFERENCES, "selected")
DEFAULT_MODEL = "candidate"
DEFAULT_SEED = control_check.seeds(control_check.INITS[0]).start
PLANNING_FILE = f"{transfer_check.CANDIDATE}-{planning_check.INITS[0]}.npz"


def transfer_checkpoint(case, label, description):
    """Use exactly the inference recipe from the locked comparison."""
    source = next(s for s, variants in transfer_check.CASES.items() if case in variants)
    file = f"{source}-{transfer_check.INITS[0]}.npz"
    return Checkpoint(label, file, "centered", description, TRANSFER, transfer_check.CASES[source][case])


def practice_checkpoint(case, label, description):
    source = "base" if case == "cautious" else case
    return Checkpoint(
        label,
        f"{source}-{practice_check.INITS[0]}.npz",
        "centered",
        description,
        TRANSFER,
        transfer_check.CALIBRATION,
        immediate=True,
        practice=True,
        cautious=case == "cautious",
    )


def timed_checkpoint(case, label, description):
    train_ticks, ticks, mode = timing_check.CASES[case]
    return Checkpoint(
        label,
        timing_check.checkpoint(timing_check.INITS[0], train_ticks),
        "centered",
        description,
        TRANSFER,
        transfer_check.CALIBRATION,
        immediate=True,
        timing=True,
        ticks=ticks,
        menu_type=mode,
    )


def control_checkpoint(case, label, description, *, effects=False, file=None, reward_history=None):
    study = motion_check if effects else control_check
    family, ticks, calibration, sampling = study.CASES[case]
    return Checkpoint(
        label,
        file or study.checkpoint(case if effects else family, study.INITS[0]),
        "centered",
        description,
        TRANSFER,
        calibration,
        immediate=True,
        timing=True,
        latency=True,
        control=True,
        effects=effects,
        ticks=ticks,
        menu_type="budget",
        sampling=sampling,
        reward_history=reward_history,
    )


def latency_checkpoint(case, label, description):
    _, ticks = latency_check.CASES[case]
    return Checkpoint(
        label,
        latency_check.checkpoint(case, latency_check.INITS[0]),
        "centered",
        description,
        TRANSFER,
        transfer_check.CALIBRATION,
        immediate=True,
        timing=True,
        latency=True,
        ticks=ticks,
        menu_type="budget",
    )


# Research comparisons share an 80 ms recording interval.
LARGE = Checkpoint(
    "Large 341",
    "large-original-341.npz",
    "centered",
    "Research comparison. This model trained on a GPU and runs here on the CPU. Its 277,818 weights stay fixed while it adapts to recent rewards.",
    ATTENTION,
    "p0.001",
    immediate=True,
    timing=True,
    latency=True,
    control=True,
    ticks=4,
    menu_type="budget",
    sampling="radius-square",
    reward_history=adaptive_check.CHOSEN,
    gpu_spec=GPU_SPEC,
)

# Paths are a closed list. Clients select an identifier, never a file.
MODELS = {
    "immediate": Checkpoint(
        "Planning · previous live model",
        PLANNING_FILE,
        "centered",
        "Ranks 25 commands from the first observation. Every 100 ms it plans again using the latest measurements.",
        TRANSFER,
        transfer_check.CALIBRATION,
        immediate=True,
    ),
    "scheduled": Checkpoint(
        "Transfer · explore first",
        PLANNING_FILE,
        "centered",
        "Identical weights to Plan immediately. Random commands replace the first eight decisions and about 15% thereafter.",
        TRANSFER,
        transfer_check.CALIBRATION,
    ),
    "adaptive": control_checkpoint(
        "candidate",
        "Adaptive 341",
        "Uses the last two prediction errors to mix reward estimates from eight and sixteen observations. This experiment earned more reward on average than fit 460, with more drone crashes.",
        file=f"ends-4-{adaptive_check.INIT}.npz",
        reward_history=adaptive_check.CHOSEN,
    ),
    "gpu": LARGE,
    **{
        key: replace(
            LARGE,
            label=spec["label"],
            file=spec["file"],
            kind="loop" if key in loop_files.SPECS else LARGE.kind,
            calibration="none" if key in loop_files.SPECS else LARGE.calibration,
            sampling="continuous" if key in loop_files.SPECS else LARGE.sampling,
            menu_type="none" if key in loop_files.SPECS else LARGE.menu_type,
            folder=RESEARCH_FILES[key][1],
            description=spec["description"],
            reward_history=adaptive_check.CHOSEN if spec["adaptive"] else None,
            gpu_spec=None,
            research_id=key,
        )
        for key, spec in RESEARCH.items()
    },
    "selected": control_checkpoint(
        "candidate",
        "Selected fit · 341",
        "The strongest of six 80 ms files on a common set of validation starts. Compare with Scaled proposals to keep training settings fixed and change only the trained weights.",
        file="ends-4-341.npz",
    ),
    "effect": control_checkpoint(
        "effect",
        "Motion difference",
        "Learns how much each sensor would move after a command compared with zero. Trained on the same simulated histories as its comparison.",
        effects=True,
    ),
    "original480": control_checkpoint(
        "original",
        "Motion · original 80 ms",
        "The 80 ms model trained from the same starting weights without the extra penalty on movement differences.",
        effects=True,
    ),
    "candidate": control_checkpoint(
        "candidate",
        "Scaled proposals · 460",
        "Plans every 80 ms with the variable-delay weights. Each candidate is multiplied by its largest absolute motor value, giving more options near zero. No body-specific rules.",
    ),
    "original460": control_checkpoint(
        "original",
        "Original 100 ms",
        "Immediate planner retrained from the same initial weights with 100 ms commands and no added delay.",
    ),
    "parent": control_checkpoint(
        "parent",
        "Uniform proposals",
        "Uses the same trained weights and 80 ms planning interval as Scaled proposals. Commands are drawn uniformly.",
    ),
    "variable": latency_checkpoint(
        "variable",
        "Delay · variable",
        "Trained at 80 ms with half of simulated worlds receiving commands 40 ms late. No motor delay is disclosed to the model.",
    ),
    "original440": latency_checkpoint(
        "original",
        "Delay · original 100 ms",
        "Immediate planner retrained from the same initial weights at 100 ms. No added latency during training.",
    ),
    "fast440": latency_checkpoint(
        "fast", "Delay · original 80 ms", "Faster controller trained at 80 ms without additional motor delay."
    ),
    "constant": latency_checkpoint(
        "constant",
        "Delay · fixed 20 ms",
        "Every training world received commands 20 ms late. The mean delay matches variable training. 80 ms control interval.",
    ),
    "joint440": latency_checkpoint(
        "joint", "Delay · fixed 40 ms", "Trained on 100 ms commands arriving 40 ms late in every generated world."
    ),
    "faster": timed_checkpoint(
        "faster",
        "Timing · 80 ms",
        "Trained at 80 ms. Alternates between 19 and 21 options for 250 decisions per round.",
    ),
    "original": timed_checkpoint(
        "original", "Timing · 100 ms", "Matched training at 100 ms. Compares 25 options for 200 decisions per round."
    ),
    "short_training": timed_checkpoint(
        "training", "Timing · shorter training step", "Trained at 80 ms, then controls every 100 ms with 25 options."
    ),
    "short_control": timed_checkpoint(
        "control",
        "Timing · shorter control step",
        "Trained at 100 ms, then controls every 80 ms with alternating menus of 19 and 21 options.",
    ),
    "wide": timed_checkpoint(
        "wide",
        "Timing · 80 ms, 25 choices",
        "Trained at 80 ms. Uses 25 options every 80 ms, 25% more proposals per round.",
    ),
    "practice": practice_checkpoint(
        "practice",
        "Practice · self-directed",
        "Revisited generated worlds under its own control. Trained on alternative actions at states it reached.",
    ),
    "base": practice_checkpoint(
        "base", "Practice · before training", "The same starting weights, before the 512 additional training updates."
    ),
    "matched": practice_checkpoint(
        "matched",
        "Practice · random history",
        "Same worlds, goals, probe commands and updates. Random actions determined where the model practiced.",
    ),
    "more_random": practice_checkpoint(
        "random",
        "Practice · extra random data",
        "The original training recipe continued for another 512 updates on random trajectories.",
    ),
    "cautious": practice_checkpoint(
        "cautious",
        "Practice · command cost",
        "Original starting weights. A coefficient fitted in generated worlds reduces large commands after prediction errors.",
    ),
    "transfer": transfer_checkpoint(
        "transfer",
        "Transfer · training study",
        "Trained on two possible futures from the same state. Checks its reward predictions against the last eight outcomes.",
    ),
    "baseline": transfer_checkpoint(
        "centered",
        "Centered motion · matched",
        "The previous training method, starting from the same weights as the transfer model.",
    ),
    "training": transfer_checkpoint(
        "training",
        "Transfer · training only",
        "The transfer model with the previous reward correction. Compares how the same weights use recent outcomes.",
    ),
    "calibration": transfer_checkpoint(
        "calibration",
        "Centered · calibrated",
        "The matched centered model with the transfer model’s reward correction.",
    ),
    "path360": transfer_checkpoint(
        "path",
        "Two-step · matched",
        "Predicts two consecutive commands during training. Starts from the same weights as the transfer model.",
    ),
    "stronger_penalty": transfer_checkpoint(
        "stronger_penalty",
        "Transfer · less adaptation",
        "Same network with a weaker adjustment to new rewards. Higher average control score, worse after goal changes.",
    ),
    "calibrated_path": transfer_checkpoint(
        "calibrated_path",
        "Two-step · calibrated",
        "The matched two-step predictor with the transfer model’s reward correction.",
    ),
    "relabel": transfer_checkpoint(
        "relabel",
        "Reached goals only",
        "Learns from outcomes it reached. Uses consecutive actions without alternative branches, with the new calibration.",
    ),
    "contrast": transfer_checkpoint(
        "contrast",
        "Alternative actions only",
        "Learns from paired commands on the original goal distribution, with the new calibration.",
    ),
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
    "tray": "Tilting tray",
    "crane": "Overhead crane",
    "tanks": "Connected tanks",
    "wheel": "Reaction wheel",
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
CONTROLS = {
    "neutral": "Zero commands",
    "random": "Random commands",
    "frozen": "Same model · frozen",
    "previous": "Same model · old feedback",
}
GOAL_MODELS = {
    key
    for key, spec in loop_files.SPECS.items()
    if spec["seed"] == loop_files.FIRST_GOAL or any(k in spec for k in ("duration", "physical", "consequence"))
}


def bodies(model):
    if MODELS[model].timing:
        return motion_check.BODIES if MODELS[model].control else timing_check.BODIES
    if model == "switch":
        return (*SCENARIOS, "offsets")
    return (*[key for key in WORLDS if key != "delayed_arm"], "lab", "rovers")


def references(model, learn):
    if model == "gpu":
        return [] if learn else list(GPU_REFERENCES)
    if model in RESEARCH:
        if learn:
            return []
        preferred = RESEARCH[model]["reference"]
        keys = dict.fromkeys((preferred, *RESEARCH_REFERENCES, "gpu", *RESEARCH))
        return [key for key in keys if key != model]
    controls = ["neutral", "random"]
    if learn:
        controls.append("frozen")
    if model in ("candidate", "selected"):
        controls.append("immediate")  # Previous deployed file, separate from the matched 100 ms retraining.
    if model != "switch":
        controls.extend(
            key
            for key in MODELS
            if key not in (model, "switch")
            and (key != "gpu" or (model in GPU_REFERENCES and not learn))
            and (key not in RESEARCH or (model in RESEARCH_REFERENCES and not learn))
            and MODELS[key].timing == MODELS[model].timing
            and MODELS[key].latency == MODELS[model].latency
            and MODELS[key].control == MODELS[model].control
            and MODELS[key].effects == MODELS[model].effects
        )
    return controls


def hidden_references(model):
    return [key for key in references(model, False) if key in GOAL_MODELS or key == "r10-rank"] + ["previous"]


def menu():
    available = {k: m for k, m in MODELS.items() if m.installed()}
    if not any(key in available for key in GPU_REFERENCES):
        available.pop("gpu", None)
    # Never advertise a frozen trial without an installed comparison.
    for key in RESEARCH:
        if key in available and not any(k in available for k in references(key, False)):
            del available[key]

    def options(model, learn):
        return [key for key in references(model, learn) if key in CONTROLS or key in available]

    def research_info(key):
        if key not in RESEARCH:
            return {}
        spec = RESEARCH[key]
        extra = {"online": spec["online"], "fullRate": spec["full"]} if key in loop_files.SPECS else {}
        if key in GOAL_MODELS:
            extra["hiddenBodies"] = tuple(HIDDEN_BODIES)
            extra["hiddenReferences"] = [k for k in hidden_references(key) if k in available or k == "previous"]
        return {"research": True, **extra, **{field: spec[field] for field in ("group", "report", "parameters")}}

    return {
        "type": "hello",
        "defaultModel": next(
            (key for key in (DEFAULT_MODEL, "immediate", "transfer", "centered") if key in available), None
        ),
        "defaultSeed": DEFAULT_SEED,
        "ticks": TICKS,
        "tickMs": round(1000 * DT),
        "steps": STEPS,
        "models": {
            k: {
                "label": m.label,
                "file": m.file,
                "calibration": m.calibration,
                "rewardHistory": m.reward_history,
                "immediate": m.immediate,
                "study": m.folder.name,
                "practice": m.practice,
                "timing": m.timing,
                "latency": m.latency,
                "control": m.control,
                "effects": m.effects,
                "sampling": m.sampling,
                "ticks": m.ticks,
                "steps": command_interval.DURATION // m.ticks,
                "info": m.description,
                "bodies": bodies(k),
                "kind": m.kind,
                **research_info(k),
                "frozen": options(k, False),
                "slow": options(k, True),
            }
            for k, m in available.items()
        },
        "worlds": {**WORLDS, **HIDDEN_BODIES, **{k: title for k, (title, _) in TOURS.items()}},
        "controls": CONTROLS,
        "tours": {key: [names[i] for i in ROUTE] for key, (_, names) in TOURS.items()},
    }


def make_body(name, seed, offset, *, previous=False):
    if name in HIDDEN_BODIES:
        return HiddenGoal(name, seed, previous=previous)
    if offset:
        return Trial(name, seed)
    if name == "wheel":
        return Wheel(seed)
    if name == "tanks":
        return Tanks(seed)
    if name == "crane":
        return Crane(seed)
    if name == "tray":
        return TiltTray(seed)
    if name == "polar":
        return PolarArm(seed)
    if name in ("rover", "delayed_rover"):
        return Rover(seed, delayed=name == "delayed_rover")
    return Wired(name, seed)


def pose(body, *, scene=False):
    """Call the world's side-effect-free view only. Never sample the sensors again."""
    if isinstance(body, timing_check.Delay):
        body = body.body
    if isinstance(body, HiddenGoal):
        return body.view(scene=scene)
    if isinstance(body, (Rover, PolarArm, TiltTray, Crane, Tanks, Wheel)):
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

    def __init__(self, names, model, method, seed, offset, delay=0, onset=0, *, previous=False):
        self.ticks = MODELS[model].ticks if model in MODELS else TICKS
        self.duration = {} if self.ticks == TICKS else {"ticks": self.ticks}
        self.model = model
        self.agent = MODELS[model].load(method, seed) if model in MODELS else None
        self.offset = offset
        self.bodies = [make_body(name, seed + 100_000 * i, offset, previous=previous) for i, name in enumerate(names)]
        if delay:
            self.bodies = [
                latency_check.Onset(body) if onset else timing_check.Delay(body, delay) for body in self.bodies
            ]
            self.duration = {"ticks": self.ticks}
        self.last = [0.0] * len(names)
        if model in trust_files.SPECS or model in proposal_files.SPECS or model in loop_files.SPECS:
            self.parameters = RESEARCH[model]["parameters"]
        else:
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
        if MODELS[self.model].immediate:
            explore = False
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
        details = {}
        issued = None
        if self.model in trust_files.SPECS or self.model in proposal_files.SPECS:
            # The rule chooses and retains the issued command for the next observation.
            issued = self.agent.choose(before, options, horizon=2)
            chosen = self.agent.last_index
            rank, first, details = trust_files.trace(self.agent)
            if self.model in proposal_files.SPECS:
                spec = proposal_files.SPECS[self.model]
                details.update(proposalSource=spec["source"], retained=spec["kept"])
        elif isinstance(self.agent, command_scale.ScaleAgent):
            self.agent.choose(before, options, horizon=2)
            chosen, means, adjusted = self.agent.decision
            rank = 2 * means
            first = self.agent.predicted[1]
        else:
            forecasts = self.agent.forecasts(before, options, horizon=2)
            rank = forecasts.sum(axis=1)
            chosen = int(rank.argmax())
            first = forecasts[chosen, 0]
        trace = {
            **details,
            "explore": bool(explore),
            "readings": before[:-1].tolist(),
            "prediction": float(first),
            "count": 0 if explore else len(choices),
            "chosen": None if explore else chosen,
            "scores": [] if explore else rank.tolist(),
        }
        if isinstance(self.agent, command_scale.ScaleAgent):
            trace["adjusted"] = adjusted.tolist()
        checkpoint = MODELS[self.model]
        if checkpoint.reward_history:
            trace["longFraction"] = self.agent.model.last_mix
        if checkpoint.research_id is not None or checkpoint.gpu_spec is not None:
            # The learned sensor gains use local motion even for the longer
            # histories. Leave the predictor's reward weighting untouched.
            gain, _ = self.agent.model._gain(self.agent.past, self.sensors)
            trace["gains"] = gain[:, 0].tolist()
        elif isinstance(self.agent.model, adaptive_reward.CalibratedHistory):
            trace["gains"] = self.agent.model.last_gain[:, 0].tolist()
        elif isinstance(self.agent, ContextAgent):
            window = self.agent.model.reward_window
            gain = self.agent.model.adjust(self.agent.memory[-window:], self.agent.past)[-1]
            trace["gains"] = gain[:, 0].tolist()
        return (options[chosen].copy() if issued is None else issued), trace

    def record(self, before, command, reward):
        self.last[self.index] = reward
        self.scores.append(reward)
        if self.agent is not None:
            change = self.reading() - before
            if self.offset:
                self.agent.observe(command, change)
            else:
                self.agent.observe(command, change, before=before)

    def advance(self, draw, reversed_motors):
        before = self.reading()
        poses = []
        crashes = self.body.crashes
        if isinstance(self.agent, loop_files.Live):
            details, feedback = self.agent.advance(
                self.body, before, reversed_motors, lambda: poses.append(pose(self.body))
            )
            self.last[self.index] = feedback
            self.scores.append(details["reward"])
        else:
            command, details = self.plan(before, draw)
            reward = self.body.step(
                -command if reversed_motors else command, on_tick=lambda: poses.append(pose(self.body)), **self.duration
            )
            self.record(before, command, reward)
            details.update(action=command.tolist(), reward=float(reward))
        self.total_crashes += self.body.crashes - crashes
        if isinstance(self.body, HiddenGoal):
            # Feedback is the endpoint reward. Display the true objective over
            # all four ticks even when the comparison receives stale feedback.
            details["feedback"] = float(self.last[self.index])
            details["reward"] = self.scores[-1] = float(np.mean(self.body.scores[-self.ticks :]))
        return {**details, **self.summary(poses)}

    def early(self):
        values = self.scores[:EARLY] if self.ticks == TICKS else np.repeat(self.scores, self.ticks)[: EARLY * TICKS]
        return float(np.mean(values))

    def late(self):
        cut = command_interval.DURATION // 2 // self.ticks
        if len(self.scores) <= cut:
            return None
        return float(np.mean(np.repeat(self.scores[cut:], self.ticks)))

    def summary(self, poses):
        if isinstance(self.body, HiddenGoal):
            scores = np.asarray(self.body.scores)
            half = command_interval.DURATION // 2
            mean = float(scores.mean())
            early = float(scores[: half // 2].mean())
            late = float(scores[half:].mean()) if len(scores) > half else None
        else:
            mean, early, late = float(np.mean(self.scores)), self.early(), self.late()
        return {
            "mean": mean,
            "early": early,
            "late": late,
            "crashes": self.body.crashes - self.initial_crashes,
            "totalCrashes": self.total_crashes,
            "poses": poses,
        }

    def schedule(self, seed, visit):
        if isinstance(self.agent, loop_files.Live):
            return [None] * (command_interval.DURATION // self.ticks)
        if self.ticks == TICKS:
            return schedule(seed, visit, self.motors, STEPS, grid=self.offset)
        config = MODELS[self.model]
        menus = command_interval.proposals(seed, self.motors, self.ticks, config.menu_type, visit=visit)
        return [(False, menu[0], control_selection.transform(menu, config.sampling)) for menu in menus]


class ReferenceClock:
    """Display equal physical time when the two policies run at different rates.

    A frame can end inside a reference command. Measure its partial reward
    for the viewer only. Wait for the last tick before giving the model any
    feedback. An intervention can change the motor signs between two ticks.
    """

    def __init__(self, pilot):
        self.pilot = pilot
        self.partial = []
        self.rewards = []
        self.delay = pilot.body if isinstance(pilot.body, timing_check.Delay) else None
        # A reversal can occur in the middle of a slower command. Store
        # the actual signed input for each pending physics tick.
        self.queue = [self.delay.pending] * self.delay.delay if self.delay else []

    def advance(self, draws, ticks, reverse):
        ref = self.pilot
        poses, started = [], []
        crashes = ref.body.crashes
        for offset in range(ticks):
            if not self.partial:
                self.delayed_command = self.delay is not None and (
                    not isinstance(self.delay, latency_check.Onset) or self.delay.active
                )
                self.before = ref.reading()
                self.command, details = ref.plan(self.before, draws[len(ref.scores)])
                started.append({"tickOffset": offset, "action": self.command.tolist(), **details})
            signed = -self.command if reverse else self.command
            if self.delay:
                self.queue.append(signed)
                pending = self.queue.pop(0)
                reward = self.delay.body.step(pending if self.delayed_command else signed, ticks=1)
                if isinstance(self.delay, latency_check.Onset):
                    self.delay.elapsed += 1
            else:
                reward = ref.body.step(signed, ticks=1)
            poses.append(pose(ref.body))
            self.rewards.append(reward)
            self.partial.append(reward)
            if len(self.partial) == ref.ticks:
                if self.delayed_command:
                    # Preserve the evaluation's operation order and resulting
                    # feedback when a command crosses frame boundaries.
                    d = self.delay.delay
                    first = sum(self.partial[:d]) / d
                    last = sum(self.partial[d:]) / (ref.ticks - d)
                    observed = self.delay.combine(first, last, ref.ticks)
                    self.delay.pending = self.queue[-1].copy()
                else:
                    observed = sum(self.partial) / ref.ticks
                ref.record(self.before, self.command, observed)
                self.partial.clear()
        ref.total_crashes += ref.body.crashes - crashes
        if self.partial:
            # There can be no completed decision in the very first frame.
            summary = {
                "mean": float(np.mean(self.rewards)),
                "late": (
                    float(np.mean(self.rewards[command_interval.DURATION // 2 :]))
                    if len(self.rewards) > command_interval.DURATION // 2
                    else None
                ),
                # Once the command crossing the five-second mark has finished,
                # keep its original window estimate even during partial frames.
                "early": ref.early()
                if len(ref.scores) * ref.ticks >= EARLY * TICKS
                else float(np.mean(self.rewards[: EARLY * TICKS])),
                "crashes": ref.body.crashes - ref.initial_crashes,
                "totalCrashes": ref.total_crashes,
                "poses": poses,
            }
        else:
            summary = ref.summary(poses)
        return {
            **summary,
            "started": started,
            "action": self.command.tolist(),
            "reward": float(np.mean(self.rewards[-ticks:])),
        }


class Experiment:
    """One socket owns this state. A single body continues across 20-second windows.

    Circuits follow the original six visits and stop. Each returning body keeps
    its physical state and previous reward. The learner survives every visit.
    """

    def __init__(
        self,
        *,
        model=DEFAULT_MODEL,
        body="arm",
        seed=DEFAULT_SEED,
        method="frozen",
        reference="neutral",
        delay=0,
        onset=0,
    ):
        if type(seed) is not int or not 0 <= seed <= 2_147_483_647:
            raise ValueError("Choose a whole seed from 0 to 2147483647.")
        self.hidden = isinstance(body, str) and body in HIDDEN_BODIES
        if not isinstance(model, str) or model not in MODELS or (body not in bodies(model) and not self.hidden):
            raise ValueError("Choose a supported checkpoint and body.")
        if self.hidden and (model not in GOAL_MODELS or method != "frozen" or delay or onset):
            raise ValueError("The hidden goal test uses a fixed Round 12 goal model with no added delay.")
        comparisons = hidden_references(model) if self.hidden else references(model, method == "slow")
        if method not in ("frozen", "slow") or reference not in comparisons:
            raise ValueError("Choose a supported update rule and comparison.")
        if any(key in MODELS and not MODELS[key].installed() for key in (model, reference)):
            raise ValueError("A checkpoint is no longer installed. Reload the viewer to choose another.")
        allowed = (0, 40, 60) if MODELS[model].latency else (0, 40) if MODELS[model].timing else (0,)
        if type(delay) is not int or delay not in allowed:
            raise ValueError("Unsupported motor delay for this controller.")
        if type(onset) is not int or onset not in (0, 10) or (onset and delay != 60):
            raise ValueError("The hidden change requires a 60 ms delay starting at ten seconds.")
        self.onset = onset
        self.delay = delay
        latency = delay // round(1000 * DT)
        self.model, self.method, self.body, self.seed = model, method, body, seed
        self.names = TOURS[body][1] if body in TOURS else (body,)
        self.offset = model == "switch"
        self.primary = Pilot(self.names, model, method, seed, self.offset, latency, onset)
        control = model if reference in ("frozen", "previous") else reference
        self.reference = Pilot(
            self.names,
            control,
            "frozen" if reference == "frozen" else method,
            seed,
            self.offset,
            latency,
            onset,
            previous=reference == "previous",
        )
        self.steps = command_interval.DURATION // self.primary.ticks
        self.number = 0
        self.finished = False
        self.reversed = self.altered = False
        self.enter(0)

    def enter(self, visit):
        self.visit = visit
        self.index = ROUTE[visit] if self.body in TOURS else 0
        for pilot in self.primary, self.reference:
            pilot.enter(self.index)
        self.draws = self.primary.schedule(self.seed, visit)
        self.ref_draws = (
            self.reference.schedule(self.seed, visit)
            if self.reference.ticks != TICKS or self.primary.ticks != TICKS
            else self.draws
        )
        if self.primary.ticks != self.reference.ticks and not self.visit:
            self.ref_clock = ReferenceClock(self.reference)
        elif self.primary.ticks == self.reference.ticks:
            self.ref_clock = None
        else:
            # Always reach a common boundary after a complete 20-second
            # window. Retain the pending physical inputs across windows.
            self.ref_clock.rewards.clear()
        # A single physical snapshot per round suffices for the optional audit.
        # Reconstruct a prefix from issued commands. Never rerun or clone training.
        self.origin = deepcopy(self.primary.body)
        self.commands = []
        # A generated menu depends on this pilot's own history. Keep it separate
        # from the original random draws shared with the independent comparison.
        self.offered = []

    def start(self):
        return {
            "type": "ready",
            "ticks": self.primary.ticks,
            "referenceTicks": self.reference.ticks,
            "delay": self.delay,
            "onset": self.onset,
            "steps": self.steps,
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
            raise ValueError("This trial has finished. Restart to run it again.")
        if type(reverse) is not bool:
            raise ValueError("Motor reversal must be on or off.")
        local = self.number % self.steps
        switch = None
        if self.number and not local:
            self.enter(self.visit + 1)
            if self.body in TOURS:
                switch = self.start()
        self.altered |= reverse
        self.reversed = reverse
        draw = self.draws[local]
        primary = self.primary.advance(draw, reverse)
        if self.model in proposal_files.SPECS:
            self.offered.append(self.primary.agent.last_options)
        if self.ref_clock:
            control = self.ref_clock.advance(self.ref_draws, self.primary.ticks, reverse)
        else:
            control = self.reference.advance(self.ref_draws[local], reverse)
        self.commands.append((np.array(primary["action"]), reverse, primary["reward"], primary["chosen"]))
        self.number += 1
        self.finished = (self.body in TOURS and self.number == self.steps * len(ROUTE)) or (
            self.hidden and self.number == self.steps
        )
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

        if type(number) is not int or not self.visit * self.steps < number <= self.number:
            raise ValueError("Select a completed decision in the current round.")
        index = (number - 1) % self.steps
        if self.model in loop_files.SPECS:
            raise ValueError("This controller issues continuous actions without ranked proposals.")
        _, reverse, observed, chosen = self.commands[index]
        if chosen is None:
            raise ValueError("Random exploration has no ranked proposals.")
        body = deepcopy(self.origin)
        for action, flip, _, _ in self.commands[:index]:
            body.step(-action if flip else action, **self.primary.duration)
        proposals = self.offered[index] if self.offered else self.draws[index][2]
        values = evaluate_candidates(body, proposals, reverse=reverse, **self.primary.duration)
        if values[chosen, 0] != observed:
            raise ValueError("The chosen command did not reproduce. No diagnostic is available.")
        return {"type": "inspection", "number": number, "proposals": proposals.tolist(), "outcomes": values.tolist()}
