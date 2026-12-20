"""Exam bodies: worlds no brain may be tuned on.

The bench's exam lives (`exam_*` in `lab/suite.py`) put brains into these bodies to
measure how general a brain is. Whoever builds or tunes a brain must not run, read or
tune on them; only the project lead does. Each one is a different kind of control
problem from the five everyday worlds:

- `boat`: a body that cannot move sideways and has to turn before it can go.
- `beam`: a fast, unstable chain (motor -> tilt -> speed -> position) that punishes
  overshoot.
- `shower`: a slow process with dead time, where acting on the latest reading alone
  makes things swing.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..api import Port
from .base import DT, World, closeness

DOWN_TICKS = 50  # one second of pain after an accident


class Boat(World):
    """A boat on a pond with a left and a right propeller; it should stay at a buoy.

    Both propellers push forward (or backward, if reversed); pushing harder on one side
    turns the boat. Water drag slows both the speed and the turning. The keel stops
    any sideways motion, so to reach a buoy beside it the boat must turn first. The
    buoy jumps to a new place every 10 to 20 seconds.

    Senses are in the boat's own frame: where the buoy is (ahead, to the left), the
    forward speed and the turning rate.
    """

    name = "boat"
    POND = 3.0  # the shore is this far from the middle in x and y
    PUSH, TWIST = 1.0, 3.0  # forward m/s² and turning rad/s² per unit of propeller command
    DRAG, TURN_DRAG = 1.0, 2.0  # 1/s

    def __init__(self, seed=0):
        super().__init__(seed)
        self.pos = np.zeros(2)
        self.heading = self.rng.uniform(-np.pi, np.pi)
        self.speed = 0.0  # forward, m/s
        self.turn = 0.0  # rad/s, positive to the left
        self.time = 0.0
        self._new_buoy()

    def _new_buoy(self):
        self.buoy = self.rng.uniform(-2.0, 2.0, 2)
        self.buoy_at = self.time + self.rng.uniform(10, 20)

    def _buoy_in_boat_frame(self):
        c, s = np.cos(self.heading), np.sin(self.heading)
        offset = self.buoy - self.pos
        return np.array([c * offset[0] + s * offset[1], -s * offset[0] + c * offset[1]])  # ahead, left

    def ports(self):
        return [
            Port("buoy", "sensor", 2),
            Port("log", "sensor", 2),  # forward speed and turning rate
            Port("propellers", "actuator", 2),  # left, right
        ]

    def sense(self):
        return {"buoy": self._buoy_in_boat_frame() / 2, "log": np.array([self.speed, self.turn / 2])}

    def step(self, actions):
        left, right = np.clip(actions["propellers"], -1, 1)
        self.speed += (self.PUSH * (left + right) - self.DRAG * self.speed) * DT
        self.turn += (self.TWIST * (right - left) - self.TURN_DRAG * self.turn) * DT
        self.heading = (self.heading + self.turn * DT + np.pi) % (2 * np.pi) - np.pi
        self.pos += self.speed * DT * np.array([np.cos(self.heading), np.sin(self.heading)])
        if np.any(np.abs(self.pos) > self.POND):  # ran aground: stops dead
            self.pos = np.clip(self.pos, -self.POND, self.POND)
            self.speed = 0.0

        self.time += DT
        if self.time >= self.buoy_at:
            self._new_buoy()
        return closeness(np.linalg.norm(self.buoy - self.pos), 0.7)

    def expert(self):
        ahead, left = self._buoy_in_boat_frame()
        distance = np.hypot(ahead, left)
        # Go forward or backward, whichever needs less turning.
        backward = ahead < 0
        bearing = np.arctan2(left, ahead)
        if backward:
            bearing = bearing - np.pi if bearing > 0 else bearing + np.pi  # measured from the stern
        steer = 2.0 * bearing * min(distance / 0.3, 1.0) - 0.6 * self.turn  # hardly steer when on the buoy
        go = 2.0 * ahead * max(np.cos(bearing), 0.0) - 1.2 * self.speed
        go = np.clip(go, -1, 1)
        steer = np.clip(steer, -1, 1)
        return {"propellers": np.clip([go - steer, go + steer], -1, 1)}

    def view(self):
        return {"pos": self.pos.tolist(), "heading": self.heading, "buoy": self.buoy.tolist()}


class Beam(World):
    """A ball on a beam that tilts; the ball should sit on a mark.

    The motor sets how fast the beam tilts, and the tilt is limited to ±0.35 rad. The
    ball rolls downhill with about 7 · sin(tilt) m/s² and a little friction. The mark
    moves every 8 to 14 seconds. A ball that rolls off an end hurts for a second, then
    it is put back in the middle with the beam level.

    Senses: ball position relative to the mark, ball speed, tilt, and the mark's place.
    """

    name = "beam"
    HALF = 1.0  # the beam reaches this far from the middle
    MAX_TILT, TILT_SPEED = 0.35, 1.0  # rad, rad/s at full command
    ROLL, FRICTION = 7.0, 0.1

    def __init__(self, seed=0):
        super().__init__(seed)
        self.time = 0.0
        self.down = 0
        self.falls = 0
        self._put_back()
        self._new_mark()

    def _put_back(self):
        self.x, self.v, self.tilt = 0.0, 0.0, 0.0

    def _new_mark(self):
        self.mark = self.rng.uniform(-0.7, 0.7)
        self.mark_at = self.time + self.rng.uniform(8, 14)

    def ports(self):
        return [Port("ball", "sensor", 2), Port("beam", "sensor", 2), Port("tilt", "actuator", 1)]

    def sense(self):
        return {
            "ball": np.array([self.x - self.mark, self.v]),
            "beam": np.array([self.tilt / self.MAX_TILT, self.mark]),
        }

    def step(self, actions):
        self.time += DT
        if self.time >= self.mark_at:
            self._new_mark()
        if self.down:
            self.down -= 1
            if not self.down:
                self._put_back()
            return -1.0

        command = float(np.clip(actions["tilt"][0], -1, 1))
        self.tilt = float(np.clip(self.tilt + self.TILT_SPEED * command * DT, -self.MAX_TILT, self.MAX_TILT))
        self.v += (self.ROLL * np.sin(self.tilt) - self.FRICTION * self.v) * DT
        self.x += self.v * DT
        if abs(self.x) > self.HALF:
            self.down = DOWN_TICKS
            self.falls += 1
            return -1.0
        return closeness(abs(self.x - self.mark), 0.3)

    def expert(self):
        # Three nested wishes: where the ball should go, how fast, so which tilt.
        speed = 1.5 * (self.mark - self.x)
        tilt = np.arcsin(np.clip(2.5 * (speed - self.v) / self.ROLL, -1, 1))
        tilt = np.clip(tilt, -self.MAX_TILT, self.MAX_TILT)
        return {"tilt": np.clip([12.0 * (tilt - self.tilt)], -1, 1)}

    def tag(self):
        return int(self.down > 0)  # 1 while the ball is off the beam

    def view(self):
        return {"x": self.x, "tilt": self.tilt, "mark": self.mark, "down": self.down > 0}


class Shower(World):
    """A shower with one mixing valve; the water should feel as warm as wanted.

    The motor turns the valve at a limited speed. Water from the valve needs 0.6 s to
    reach the skin and then mixes in with a time constant of about one second, so
    every change is felt late. Someone else in the house uses water now and then,
    which slowly shifts the temperature. The wanted temperature changes every 15 to
    30 seconds.

    Senses: felt minus wanted temperature, and the valve position.
    """

    name = "shower"
    COLD, HOT = 15.0, 55.0  # °C at the valve's ends
    VALVE_SPEED = 0.4  # full travel in 2.5 s
    DEAD_TIME, MIXING = 0.6, 1.0  # seconds
    UPSET, UPSET_TIME, UPSET_SMOOTH = 4.0, 20.0, 5.0  # other users: size (°C), time scale and smoothing (s)

    def __init__(self, seed=0):
        super().__init__(seed)
        self.valve = 0.5
        self.demand = 0.0  # how much water the others draw: wanders at random
        self.upset = 0.0  # what that does to the temperature: follows the demand smoothly
        self.time = 0.0
        self.pipe = deque([self._outlet()] * round(self.DEAD_TIME / DT), maxlen=round(self.DEAD_TIME / DT))
        self.felt = self._outlet()
        self._new_wish()

    def _outlet(self):
        return self.COLD + (self.HOT - self.COLD) * self.valve + self.upset

    def _new_wish(self):
        self.wanted = self.rng.uniform(30, 42)
        self.wish_at = self.time + self.rng.uniform(15, 30)

    def ports(self):
        return [Port("skin", "sensor", 1), Port("handle", "sensor", 1), Port("valve", "actuator", 1)]

    def sense(self):
        return {"skin": np.array([(self.felt - self.wanted) / 5]), "handle": np.array([2 * self.valve - 1])}

    def step(self, actions):
        command = float(np.clip(actions["valve"][0], -1, 1))
        self.valve = float(np.clip(self.valve + self.VALVE_SPEED * command * DT, 0.0, 1.0))
        # The others' demand wanders (an Ornstein-Uhlenbeck process); the temperature
        # follows it smoothly, so the disturbance has no sudden steps.
        kick = self.UPSET * np.sqrt(2 * DT / self.UPSET_TIME) * self.rng.standard_normal()
        self.demand += -self.demand * DT / self.UPSET_TIME + kick
        self.upset += (self.demand - self.upset) * DT / self.UPSET_SMOOTH
        arriving = self.pipe[0]  # water that left the valve DEAD_TIME ago
        self.pipe.append(self._outlet())
        self.felt += (arriving - self.felt) * DT / self.MIXING

        self.time += DT
        if self.time >= self.wish_at:
            self._new_wish()
        return closeness(abs(self.felt - self.wanted), 2.0)

    def expert(self):
        # Knows the disturbance: put the valve where the water will come out right.
        right = (self.wanted - self.COLD - self.upset) / (self.HOT - self.COLD)
        return {"valve": np.clip([10.0 * (right - self.valve)], -1, 1)}

    def view(self):
        return {"valve": self.valve, "felt": self.felt, "wanted": self.wanted}
