"""A two-wheeled creature that looks for food and should leave poison alone."""

from __future__ import annotations

import numpy as np

from ..api import Port
from .base import DT, World

RAYS = 16
FIELD_OF_VIEW = np.deg2rad(150)
SIGHT = 0.9  # how far the eye sees
ITEM_RADIUS = 0.06
EAT_DISTANCE = 0.1
SPEED, TURN = 0.5, 3.0
WALL = 0.95
TASTE_SECONDS = 0.2  # how long a bite keeps feeling good or bad


class Forager(World):
    """A square pen with 6 green and 4 red items. Green is food, red is poison.

    The eye is a row of 16 pixels with three colours (green item, red item, wall);
    nearer things are brighter. The optional nose has two nostrils that smell food
    even when it is out of sight. `swap_rule` makes green poisonous and red edible.
    """

    name = "forager"

    def __init__(self, seed=0, nose=False):
        super().__init__(seed)
        self.has_nose = nose
        self.pos = np.zeros(2)
        self.heading = self.rng.uniform(0, 2 * np.pi)
        self.items = self.rng.uniform(-0.9, 0.9, (10, 2))
        self.green = np.arange(10) < 6
        self.green_is_food = True
        self.taste = 0.0
        self.bumped = False
        self.eaten = {"food": 0, "poison": 0}
        self.ray_angles = (np.arange(RAYS) + 0.5) / RAYS * FIELD_OF_VIEW - FIELD_OF_VIEW / 2

    @property
    def food(self):
        return self.green == self.green_is_food

    def ports(self):
        ports = [
            Port("eye", "sensor", RAYS * 3, "image", (1, RAYS, 3)),
            Port("bumper", "sensor", 1),
            Port("wheels", "actuator", 2),
        ]
        if self.has_nose:
            ports.append(Port("nose", "sensor", 2))
        return ports

    def _eye(self):
        image = np.zeros((RAYS, 3))
        offsets = self.items - self.pos
        distance = np.linalg.norm(offsets, axis=1)
        bearing = np.arctan2(offsets[:, 1], offsets[:, 0]) - self.heading
        bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
        half_width = np.arctan2(ITEM_RADIUS, distance) + FIELD_OF_VIEW / RAYS / 2
        covers = np.abs(bearing[None, :] - self.ray_angles[:, None]) < half_width[None, :]
        seen = np.where(covers & (distance[None, :] < SIGHT), distance[None, :], np.inf)
        nearest = seen.argmin(axis=1)
        item_distance = seen[np.arange(RAYS), nearest]

        # Distance to the wall of the pen along every ray.
        direction = self.heading + self.ray_angles
        with np.errstate(divide="ignore"):
            to_x = (np.sign(np.cos(direction)) - self.pos[0]) / np.cos(direction)
            to_y = (np.sign(np.sin(direction)) - self.pos[1]) / np.sin(direction)
        wall_distance = np.minimum(to_x, to_y)

        item_first = item_distance < wall_distance
        rays = np.flatnonzero(item_first)
        image[rays, np.where(self.green[nearest[rays]], 0, 1)] = 1 - item_distance[rays] / SIGHT
        wall = ~item_first & (wall_distance < SIGHT)
        image[wall, 2] = 1 - wall_distance[wall] / SIGHT
        return image.ravel()

    def _nose(self):
        food = self.items[self.food]
        smell = []
        for side in (0.6, -0.6):  # left and right nostril
            nostril = self.pos + 0.06 * np.array([np.cos(self.heading + side), np.sin(self.heading + side)])
            smell.append(np.exp(-np.linalg.norm(food - nostril, axis=1) / 0.4).sum() / 2)
        return np.array(smell)

    def sense(self):
        senses = {"eye": self._eye(), "bumper": np.array([float(self.bumped)])}
        if self.has_nose:
            senses["nose"] = self._nose()
        return senses

    def step(self, actions):
        left, right = np.clip(actions["wheels"], -1, 1)
        self.heading += TURN * (right - left) / 2 * DT
        self.pos += SPEED * (left + right) / 2 * DT * np.array([np.cos(self.heading), np.sin(self.heading)])
        self.bumped = bool(np.any(np.abs(self.pos) > WALL))
        self.pos = np.clip(self.pos, -WALL, WALL)

        self.taste *= np.exp(-DT / TASTE_SECONDS)
        for i in np.flatnonzero(np.linalg.norm(self.items - self.pos, axis=1) < EAT_DISTANCE):
            is_food = bool(self.food[i])
            self.taste += 1.0 if is_food else -1.0
            self.eaten["food" if is_food else "poison"] += 1
            while np.linalg.norm(self.items[i] - self.pos) < 0.3:  # a new one appears elsewhere
                self.items[i] = self.rng.uniform(-0.9, 0.9, 2)
        return float(np.clip(self.taste, -1, 1)) - 0.2 * self.bumped

    def expert(self):
        food, poison = self.items[self.food], self.items[~self.food]
        to_food = food - self.pos
        nearest = to_food[np.linalg.norm(to_food, axis=1).argmin()]
        wanted = nearest / (np.linalg.norm(nearest) + 1e-9)
        away = self.pos - poison
        distance = np.linalg.norm(away, axis=1)
        close = distance < 0.3
        wanted += (away[close] / distance[close, None] ** 3 * 0.004).sum(axis=0)  # steer round poison
        error = np.arctan2(wanted[1], wanted[0]) - self.heading
        error = (error + np.pi) % (2 * np.pi) - np.pi
        turn = np.clip(2.0 * error, -1, 1)
        forward = np.clip(1.0 - abs(error), 0.1, 1.0)
        return {"wheels": np.clip([forward - turn, forward + turn], -1, 1)}

    def event(self, name):
        if name == "swap_rule":
            self.green_is_food = not self.green_is_food
        elif name == "plug:nose":
            self.has_nose = True
        else:
            super().event(name)

    def view(self):
        return {
            "pos": self.pos.tolist(),
            "heading": self.heading,
            "items": self.items.tolist(),
            "food": self.food.tolist(),
        }
