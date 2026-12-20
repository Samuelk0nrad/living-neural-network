"""Use the lab's existing layers together for one uninterrupted life.

    uv run -m lab.watch stack --world "quad:course='mixed'"
    uv run -m lab.bench "stack:vision='senses',balance=None" --lives see,hear

The outer layer reduces images and audio. The balance loop must see sudden
changes and frozen readings before the estimator tries to fill them in.
Only the core sees the estimates. There is no decision based on body names.
"""

from ..layers import Layer
from . import load
from .belief import Belief
from .eyes import Eyes
from .reflex import Reflex
from .reflex2 import Reflex2
from .senses import Senses


class Stack(Layer):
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
            brain = choices[name](seed=seed, inner=brain)
        super().__init__(seed, inner=brain)


BRAIN = Stack
