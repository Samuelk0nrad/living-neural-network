"""Simulated bodies a brain can live in."""

from .arm import Arm
from .base import DT, World
from .cartpole import CartPole
from .drone import Drone
from .exam import Beam, Boat, Shower
from .forager import Forager
from .quad import Quad
from .rough import Rough
from .scene import Scene
from .tracker import Tracker

WORLDS = {world.name: world for world in (Tracker, CartPole, Drone, Forager, Arm, Quad, Boat, Beam, Shower, Rough, Scene)}

__all__ = ["DT", "WORLDS", "World"]
