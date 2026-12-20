"""A puck that should stay on a moving target."""

from __future__ import annotations

from collections import deque

import numpy as np

from ..api import Port
from .base import DT, World, closeness

# The retina: a 9 x 9 picture around the puck, two colour channels (target, decoy).
PIXELS = -1.6 + 0.4 * np.arange(9)  # pixel centres, the same along x and y
BLOB = 0.3  # width of an object's blob in the picture

# The ears: four microphones facing +x, -x, +y, -y, 16 samples per tick.
MICS = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
RATE = 800  # samples per second
SAMPLES = round(RATE * DT)
HUM = {"target": 103.0, "decoy": 257.0}  # Hz
HEARING = 0.7  # at this distance a sound is half as loud as close by
EAR_NOISE = 0.02

# The rough body: noisy, late nerves and sluggish thrusters.
ROUGH_NOISE, ROUGH_DELAY, THRUST_LAG = 0.05, 2, 0.1


class Tracker(World):
    """A puck with two thrusters on a table; a target wanders around and sometimes jumps.

    Options switch devices on and off so that lives can plug them in later:
    `camera` sees the target exactly, `sonar` sees it roughly and only five times a
    second, `y_motor` is the second thruster, and `blink` makes the camera lose the
    target for about a second at a time. `junk` adds two useless devices: a sensor
    that only carries noise and a motor that is connected to nothing.

    `retina` and `ears` are raw senses that can stand in for the camera. With either of
    them a second object, the decoy, wanders about; it looks and sounds different from
    the target and does not matter for the valence.

    - `retina`: an image of shape (9, 9, 2), centred on the puck and covering ±1.8 in x
      and y. It arrives flat in C order: element `(row * 9 + column) * 2 + channel`,
      where the row runs along y and the column along x, both from -1.6 to +1.6 in
      steps of 0.4. Channel 0 shows the target, channel 1 the decoy, each as a soft
      blob; an object outside the picture is drawn at its edge.
    - `ears`: audio of shape (4, 16), four microphones facing +x, -x, +y and -y, 16
      samples each per tick (800 per second), flat microphone by microphone. The
      target hums at 103 Hz, the decoy at 257 Hz. A microphone hears a source louder
      when it is near and when the microphone faces it. Where something is shows in
      how loud each pitch is, not in the raw samples, which swing around zero.

    `rough` makes the body worse in three ways: noise on every sense value, senses
    that arrive two ticks late, and thrusters that need 0.1 s to follow a command.
    """

    name = "tracker"

    def __init__(
        self,
        seed=0,
        camera=True,
        sonar=False,
        y_motor=True,
        blink=False,
        junk=False,
        retina=False,
        ears=False,
        rough=False,
    ):
        super().__init__(seed)
        self.has = {"camera": camera, "sonar": sonar, "y_motor": y_motor, "junk": junk, "retina": retina, "ears": ears}
        # Own random streams, so that new devices never change the target's path.
        self.junk_rng = np.random.default_rng([seed, 5])
        self.decoy_rng = np.random.default_rng([seed, 6])
        self.sound_rng = np.random.default_rng([seed, 7])
        self.rough_rng = np.random.default_rng([seed, 8])
        self.drift = np.zeros(2)
        self.split = not y_motor  # one port per thruster, so the second can arrive later
        self.blink = blink
        self.rough = rough
        self.pos = np.zeros(2)
        self.vel = np.zeros(2)
        self.centre = self.rng.uniform(-0.5, 0.5, 2)
        self.phases = self.rng.uniform(0, 2 * np.pi, 4)
        self.time = 0.0
        self.ticks = 0
        self.jump_at = self.rng.uniform(6, 12)
        self.visible = True
        self.blink_at = self.rng.uniform(1.5, 3.0)
        self.sonar_reading = np.zeros(2)
        self._move_target()

        # The decoy moves like the target, on its own path. It is always simulated (it
        # costs nothing and touches no other random numbers) but only seen or heard
        # through the retina and the ears.
        self.decoy_centre = self.decoy_rng.uniform(-0.5, 0.5, 2)
        self.decoy_phases = self.decoy_rng.uniform(0, 2 * np.pi, 4)
        self.decoy_jump_at = self.decoy_rng.uniform(5, 10)
        self._move_decoy()
        self.hum_phases = {source: self.sound_rng.uniform(0, 2 * np.pi) for source in HUM}

        self.applied = np.zeros(2)  # rough body: the thrust the thrusters actually give
        self.nerves = deque(maxlen=ROUGH_DELAY + 1)  # rough body: the last few readings, oldest first
        if rough:
            self.nerves.extend([self._fresh_senses()] * (ROUGH_DELAY + 1))

    def _move_target(self):
        t, p = self.time, self.phases
        wobble = np.array(
            [
                np.sin(0.31 * t + p[0]) + 0.5 * np.sin(0.73 * t + p[1]),
                np.cos(0.27 * t + p[2]) + 0.5 * np.sin(0.61 * t + p[3]),
            ]
        )
        self.target = self.centre + 0.35 * wobble

    def _move_decoy(self):
        t, p = self.time, self.decoy_phases
        wobble = np.array(
            [
                np.sin(0.23 * t + p[0]) + 0.5 * np.sin(0.67 * t + p[1]),
                np.cos(0.37 * t + p[2]) + 0.5 * np.sin(0.53 * t + p[3]),
            ]
        )
        self.decoy = self.decoy_centre + 0.45 * wobble

    def ports(self):
        ports = [Port("motion", "sensor", 2)]
        if self.has["camera"]:
            ports.append(Port("camera", "sensor", 3 if self.blink else 2))
        if self.has["sonar"]:
            ports.append(Port("sonar", "sensor", 2))
        if self.has["retina"]:
            ports.append(Port("retina", "sensor", 9 * 9 * 2, "image", (9, 9, 2)))
        if self.has["ears"]:
            ports.append(Port("ears", "sensor", len(MICS) * SAMPLES, "audio", (len(MICS), SAMPLES)))
        if self.has["junk"]:
            ports += [Port("static", "sensor", 4), Port("spare", "actuator", 1)]
        if self.split:
            ports.append(Port("thrust_x", "actuator", 1))
            if self.has["y_motor"]:
                ports.append(Port("thrust_y", "actuator", 1))
        else:
            ports.append(Port("thrust", "actuator", 2))
        return ports

    def _retina(self):
        image = np.empty((9, 9, 2))
        for channel, thing in enumerate((self.target, self.decoy)):
            p = np.clip(thing - self.pos, PIXELS[0], PIXELS[-1])  # outside the picture: drawn at its edge
            along_x = np.exp(-((PIXELS - p[0]) ** 2) / (2 * BLOB**2))
            along_y = np.exp(-((PIXELS - p[1]) ** 2) / (2 * BLOB**2))
            image[:, :, channel] = np.outer(along_y, along_x)  # rows are y, columns are x
        return image.ravel()

    def _ears(self):
        times = self.time + np.arange(SAMPLES) / RATE  # the next tick starts where this one ends
        sound = EAR_NOISE * self.sound_rng.standard_normal((len(MICS), SAMPLES))
        for source, thing in (("target", self.target), ("decoy", self.decoy)):
            offset = thing - self.pos
            distance = np.linalg.norm(offset)
            facing = np.maximum(0.0, MICS @ offset / np.sqrt(distance**2 + 0.01))
            loudness = (0.25 + facing) / (1 + (distance / HEARING) ** 2)
            wave = np.sin(2 * np.pi * HUM[source] * times + self.hum_phases[source])
            sound += np.outer(loudness, wave)
        return sound.ravel()

    def _fresh_senses(self):
        """What the sensors measure right now."""
        offset = self.target - self.pos
        senses = {"motion": self.vel / 2}
        if self.has["camera"]:
            if self.blink:
                senses["camera"] = np.append(offset, 1.0) if self.visible else np.zeros(3)
            else:
                senses["camera"] = offset
        if self.has["sonar"]:
            senses["sonar"] = self.sonar_reading
        if self.has["retina"]:
            senses["retina"] = self._retina()
        if self.has["ears"]:
            senses["ears"] = self._ears()
        if self.has["junk"]:  # two channels of white noise, two that drift slowly
            self.drift = 0.99 * self.drift + 0.1 * self.junk_rng.standard_normal(2)
            senses["static"] = np.concatenate([self.junk_rng.standard_normal(2), self.drift])
        return senses

    def sense(self):
        if not self.rough:
            return self._fresh_senses()
        # Rough body: what arrives is two ticks old and noisy. A sensor plugged in
        # since then has no old reading yet and arrives fresh.
        late = self.nerves[0]
        senses = {name: late.get(name, value) for name, value in self._fresh_senses().items()}
        return {
            name: value + ROUGH_NOISE * self.rough_rng.standard_normal(value.shape) for name, value in senses.items()
        }

    def _thrust(self, actions):
        if not self.split:
            return np.asarray(actions["thrust"], dtype=float)
        y = actions["thrust_y"][0] if self.has["y_motor"] else 0.0
        return np.array([actions["thrust_x"][0], y])

    def step(self, actions):
        thrust = self._thrust(actions)
        if self.rough:  # sluggish thrusters
            self.applied += (thrust - self.applied) * DT / THRUST_LAG
            thrust = self.applied
        self.vel += (6.0 * thrust - 2.0 * self.vel) * DT
        self.pos += self.vel * DT
        outside = np.abs(self.pos) > 1.5
        self.pos = np.clip(self.pos, -1.5, 1.5)
        self.vel[outside] = 0.0

        self.time += DT
        self.ticks += 1
        if self.time >= self.jump_at:
            self.centre = self.rng.uniform(-0.5, 0.5, 2)
            self.jump_at = self.time + self.rng.uniform(6, 12)
        self._move_target()
        if self.time >= self.decoy_jump_at:
            self.decoy_centre = self.decoy_rng.uniform(-0.5, 0.5, 2)
            self.decoy_jump_at = self.time + self.decoy_rng.uniform(5, 10)
        self._move_decoy()
        if self.blink and self.time >= self.blink_at:
            self.visible = not self.visible
            pause = self.rng.uniform(1.5, 3.0) if self.visible else self.rng.uniform(0.7, 1.5)
            self.blink_at = self.time + pause
        if self.ticks % 10 == 0:
            self.sonar_reading = self.target - self.pos + self.rng.normal(0, 0.3, 2)
        if self.rough:
            self.nerves.append(self._fresh_senses())
        return closeness(np.linalg.norm(self.target - self.pos), 0.5)

    def expert(self):
        thrust = np.clip(12.0 * (self.target - self.pos) - 3.0 * self.vel, -1, 1)
        if not self.split:
            actions = {"thrust": thrust}
        else:
            actions = {"thrust_x": thrust[:1]}
            if self.has["y_motor"]:
                actions["thrust_y"] = thrust[1:]
        if self.has["junk"]:
            actions["spare"] = np.zeros(1)
        return actions

    def event(self, name):
        kind, _, device = name.partition(":")
        if kind not in ("plug", "unplug") or device not in self.has:
            super().event(name)
        self.has[device] = kind == "plug"

    def tag(self):
        return int(self.blink and not self.visible)  # 1 while the camera cannot see the target

    def view(self):
        view = {"puck": self.pos.tolist(), "target": self.target.tolist(), "visible": self.visible}
        if self.has["retina"] or self.has["ears"]:
            view["decoy"] = self.decoy.tolist()
        return view
