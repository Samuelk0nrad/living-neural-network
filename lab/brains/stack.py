"""Use the lab's existing layers together for one uninterrupted life.

    uv run -m lab.watch stack --world "quad:course='mixed'"
    uv run -m lab.bench "stack:vision='senses',balance=None" --lives see,hear

The outer layer reduces images and audio. The balance loop must see sudden
changes and frozen readings before the estimator tries to fill them in.
Only the core sees the estimates. There is no decision based on body names.
"""

from dataclasses import replace
from math import prod

from ..api import Port
from ..camera import check_camera
from ..layers import Layer
from . import load
from .belief import Belief
from .eyes import Eyes
from .reflex import Reflex
from .reflex2 import Reflex2
from .senses import Senses


class _Connected(Layer):
    """A colour encoder may be gathering frames before opening its first output."""

    def __init__(self, seed, inner):
        super().__init__(seed, inner)
        self.active = set()

    def attach(self, port):
        self.inner.attach(port)
        self.active.add(port.name)

    def detach(self, name):
        self.inner.detach(name)
        self.active.discard(name)

    def step(self, senses, valence, dt):
        return self.inner.step(senses, valence, dt) if self.active else {}

    @property
    def prediction(self):
        return self.inner.prediction if self.active else None


class Stack(Layer):
    """A socket can be reused with a different sensor, layout or motor count.

    Preserve the old slots in the learners. When an earlier device returns,
    its wire identities and the weights associated with them return too.
    """

    forwards_images = True

    def __init__(self, seed=0, core="steady", vision="eyes", balance="reflex2", estimate="belief"):
        if not isinstance(core, str) or core.partition(":")[0] == "stack":
            raise ValueError("core must be the name of a brain, e.g. 'steady'")
        brain = load(core)(seed)
        for option, name, choices in (
            ("estimate", estimate, {"belief": Belief}),
            ("balance", balance, {"reflex": Reflex, "reflex2": Reflex2}),
            ("vision", vision, {"senses": Senses, "eyes": Eyes}),
        ):
            if name is None:
                continue
            if name not in choices:
                raise ValueError(f"{option} must be one of {', '.join(choices)} or None")
            if name == "eyes":
                brain = _Connected(seed, brain)
            brain = choices[name](seed=seed, inner=brain)
        super().__init__(seed, inner=brain)
        self.slots: dict[Port, str] = {}
        self.active: dict[str, str] = {}
        self.outside: dict[str, str] = {}

    def attach(self, port: Port):
        if port.kind not in ("sensor", "actuator") or port.size < 1:
            raise ValueError("A port needs a valid kind and at least one wire.")
        if port.shape and (min(port.shape) < 1 or prod(port.shape) != port.size):
            raise ValueError(f"{port.name!r} has a shape inconsistent with its size.")
        if port.kind == "sensor" and port.modality in ("image", "audio"):
            if port.modality == "image" and len(port.shape) not in (2, 3):
                raise ValueError("An image needs a (height, width[, channels]) shape.")
            if port.modality == "audio" and not port.shape:
                raise ValueError("Audio needs a (samples,) or (microphones, samples) shape.")
            if port.size > 1024:
                check_camera(self.inner, sample_count=port.size, modality=port.modality)
        slot = self.slots.setdefault(port, f"p{len(self.slots)}")
        if self.active.get(port.name) == slot:
            return
        if port.name in self.active:
            self.detach(port.name)
        self.inner.attach(replace(port, name=slot))
        self.active[port.name] = slot
        self.outside[slot] = port.name

    def detach(self, name):
        slot = self.active.get(name)
        if slot is not None:
            self.inner.detach(slot)
            del self.active[name], self.outside[slot]

    def step(self, senses, valence, dt):
        if not self.active:
            return {}
        seen = {self.active[name]: value for name, value in senses.items() if name in self.active}
        commands = self.inner.step(seen, valence, dt)
        return {self.outside[key]: value for key, value in commands.items() if key in self.outside}

    @property
    def prediction(self):
        if not self.active:
            return None
        forecast = self.inner.prediction
        if forecast is None:
            return None
        return {self.outside[key]: value for key, value in forecast.items() if key in self.outside}


BRAIN = Stack
