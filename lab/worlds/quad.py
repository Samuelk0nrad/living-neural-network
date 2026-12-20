"""A quadcopter in a room with obstacles, with no flight controller at all."""

from __future__ import annotations

import zlib

import numpy as np

from ..api import Port
from .base import DT, World

# ---------- the body ----------

MASS, GRAVITY = 1.0, 9.81
INERTIA = np.array([0.025, 0.025, 0.04])  # about the body's x (forward), y (left) and z (up) axes
ARM = 0.12  # each rotor sits this far from the centre along both body axes (X frame)
F_MAX = 2.4 * MASS * GRAVITY / 4  # one rotor at full power; all four lift 2.4 times the weight
MOTOR_LAG = 0.06  # seconds for a rotor to get most of the way to a new thrust
YAW_RATIO = 0.02  # yaw torque per newton of rotor thrust: the rotors' air drag twists the body
DRAG = 0.25  # linear air drag, N per m/s
SPIN_DRAG = 0.02  # angular damping, N m per rad/s: tiny, so nothing rights the body
RADIUS = 0.2  # the body is a sphere of this radius for collisions
SUBSTEPS = 4
H = DT / SUBSTEPS
LAG_STEP = 1.0 - np.exp(-H / MOTOR_LAG)

# Rotors: front-right, front-left, back-left, back-right (body x forward, y left, z up).
ROTORS = np.array([[ARM, -ARM], [ARM, ARM], [-ARM, ARM], [-ARM, -ARM]])
SPIN = np.array([1.0, -1.0, 1.0, -1.0])  # diagonal pairs spin the same way
# Rotor forces -> (total thrust, roll torque, pitch torque, yaw torque), and back.
MIX = np.array([np.ones(4), ROTORS[:, 1], -ROTORS[:, 0], YAW_RATIO * SPIN])
UNMIX = np.linalg.inv(MIX)

# ---------- the room ----------

ROOM = np.array([[-5.0, -5.0, 0.0], [5.0, 5.0, 4.0]])
LAUNCH = np.array([0.0, 0.0, 1.5])
RELEASE_HEIGHT = 1.5
DOWN_TICKS = 50  # one second on the floor after a crash
TARGET_CLEARANCE = 0.8  # targets float at least this far from everything
REACH_DISTANCE, REACH_SECONDS, TARGET_SECONDS = 0.4, 1.0, 30.0
GUST_FORCE, GUST_TICKS = 3.0, 50
WEAK = 0.65  # a weak rotor keeps this share of its thrust
COURSES = ("open", "pillars", "mixed")

# ---------- the senses ----------

RANGE = 4.0  # lidar range, from the body's surface


def _ray_directions():
    """24 lidar rays (rows +40°, 0°, -40° elevation; eight headings each), then down and up."""
    rays = []
    for elevation in np.deg2rad([40.0, 0.0, -40.0]):
        for azimuth in np.arange(8) * np.pi / 4:
            rays.append([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
    rays += [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    return np.array(rays)


RAYS = _ray_directions()  # in the body frame

# ---------- the expert's map ----------

CELL = 0.4  # planning grid: 25 x 25 x 10 cells
GRID = np.round((ROOM[1] - ROOM[0]) / CELL).astype(int)
PLAN_CLEARANCE = RADIUS + 0.15  # a cell is free if its centre is at least this far from everything
SIGHT_CLEARANCE = RADIUS + 0.1  # a straight flight is safe if the whole line keeps this distance
V_MAX = 1.5  # the expert's cruising speed, m/s


def _cell_centres():
    axes = [ROOM[0, i] + CELL * (np.arange(GRID[i]) + 0.5) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


CENTRES = _cell_centres()  # (25, 25, 10, 3)
OFFSETS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
STEP_COST = np.linalg.norm(OFFSETS, axis=1) * CELL


class Quad(World):
    """A quadcopter with four raw rotors in a 10 x 10 x 4 m room, chasing a floating ball.

    There is no flight controller, no self-levelling and no hover bias: the brain sets the
    four rotor commands directly. A zero command climbs, hovering needs about -0.17 on
    every rotor, and the body tips over unless the brain keeps it level. All senses are
    in the drone's own frame, the way a real drone feels the world: spin rates, the
    direction of up, its own velocity, the direction to the ball, and lidar distances.

    `course` picks the obstacles: "open" (empty room), "pillars" or "mixed" (pillars,
    a wall with a doorway, a bar to fly over or under, a floating box).
    """

    name = "quad"

    def __init__(self, seed=0, course="mixed"):
        super().__init__(seed)
        if course not in COURSES:
            raise ValueError(f"course must be one of {', '.join(COURSES)}")
        self.seed = seed
        # Separate random streams, so that the ball's path does not depend on the
        # course, on gusts, or on how the flight went.
        self.target_rng = np.random.default_rng([seed, 1])
        self.event_rng = np.random.default_rng([seed, 2])
        self.time = 0.0
        self.down = 0
        self.crashes = 0
        self.reached = 0
        self.health = np.ones(4)
        self.gust = np.zeros(3)
        self.gust_left = 0
        self.longest = 0.0
        self.rot = np.eye(3)  # body -> world: columns are the body's forward, left and up axes
        self._build(course)
        self._launch(LAUNCH)
        self._new_target()

    # ---------- obstacles ----------

    def _build(self, course):
        self.course = course
        self.boxes, self.cylinders = layout(course, self.seed)
        clearance = self._clearance(CENTRES.reshape(-1, 3)).reshape(CENTRES.shape[:3])
        self.free = clearance >= PLAN_CLEARANCE
        # Where a crashed drone may be put back: 1.5 m up, well away from everything.
        xs = np.arange(-4.4, 4.41, 0.1)
        spots = np.stack(np.meshgrid(xs, xs, [RELEASE_HEIGHT], indexing="ij"), -1).reshape(-1, 3)
        self.spots = spots[self._clearance(spots) >= 0.6]
        self.plan_for = None

    def _clearance(self, points):
        return clearance(points, self.boxes, self.cylinders)

    def _cast(self, origin, dirs):
        """Distance along each ray from `origin` to the first surface (rays start inside the room)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / np.where(dirs == 0.0, 1e-12, dirs)
            # The room: leave through the nearest wall, floor or ceiling.
            walls = np.where(inv > 0, ROOM[1] - origin, ROOM[0] - origin) * inv
            hit = walls.min(axis=1)
            if len(self.boxes):
                t1 = (self.boxes[None, :, 0] - origin) * inv[:, None]  # (K, B, 3)
                t2 = (self.boxes[None, :, 1] - origin) * inv[:, None]
                near = np.minimum(t1, t2).max(axis=2)
                far = np.maximum(t1, t2).min(axis=2)
                t = np.where((near <= far) & (far > 0), np.maximum(near, 0.0), np.inf)
                hit = np.minimum(hit, t.min(axis=1))
            if len(self.cylinders):
                c = self.cylinders
                ox, oy = origin[0] - c[:, 0], origin[1] - c[:, 1]
                dx, dy = dirs[:, 0:1], dirs[:, 1:2]
                a = dx * dx + dy * dy
                b = 2 * (ox * dx + oy * dy)
                cc = ox * ox + oy * oy - c[:, 2] ** 2
                disc = b * b - 4 * a * cc
                t = (-b - np.sqrt(np.maximum(disc, 0.0))) / (2 * np.maximum(a, 1e-12))
                t = np.where(cc < 0, 0.0, t)  # already inside
                z = origin[2] + t * dirs[:, 2:3]
                ok = (disc >= 0) & (t >= 0) & (z >= c[:, 3]) & (z <= c[:, 4]) & (a > 1e-12)
                hit = np.minimum(hit, np.where(ok, t, np.inf).min(axis=1))
        return hit

    def _free_spot(self, near):
        """The release spot nearest to `near` (horizontally), 1.5 m above the floor."""
        return self.spots[np.argmin(np.sum((self.spots[:, :2] - near[:2]) ** 2, axis=1))].copy()

    # ---------- life ----------

    def _launch(self, where):
        """Put the body down at rest and level, keeping its heading."""
        heading = np.arctan2(self.rot[1, 0], self.rot[0, 0])
        c, s = np.cos(heading), np.sin(heading)
        self.rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        self.pos = np.array(where, dtype=float)
        self.vel = np.zeros(3)
        self.omega = np.zeros(3)  # body frame
        self.thrust = np.zeros(4)  # the rotors spin up from rest
        self.airborne_at = self.time

    def _new_target(self):
        # Always the same number of draws, so the sequence of balls is the same on every course.
        candidates = self.target_rng.uniform([-4.2, -4.2, 1.0], [4.2, 4.2, 3.0], (64, 3))
        ok = self._clearance(candidates) >= TARGET_CLEARANCE
        self.target = candidates[np.argmax(ok)] if ok.any() else self._free_spot(candidates[0])
        self.target_at = self.time + TARGET_SECONDS
        self.near = 0.0

    def ports(self):
        return [
            Port("gyro", "sensor", 3),
            Port("level", "sensor", 3),
            Port("flow", "sensor", 3),
            Port("beacon", "sensor", 3),
            Port("lidar", "sensor", 24, "image", (3, 8, 1)),
            Port("updown", "sensor", 2),
            Port("rotors", "actuator", 4),
        ]

    def _ranges(self):
        """Lidar distances from the body's surface, for all 26 rays."""
        return np.maximum(self._cast(self.pos, RAYS @ self.rot.T) - RADIUS, 0.0)

    def sense(self):
        to_body = self.rot.T
        beacon = to_body @ (self.target - self.pos) / 4
        length = np.linalg.norm(beacon)
        if length > 2:
            beacon *= 2 / length
        reading = 1 - np.minimum(self._ranges(), RANGE) / RANGE
        return {
            "gyro": self.omega / 4,
            "level": to_body[:, 2].copy(),  # world up, seen from the body
            "flow": to_body @ self.vel / 2,
            "beacon": beacon,
            "lidar": reading[:24],
            "updown": reading[24:],
        }

    def step(self, actions):
        self.time += DT
        if self.gust_left:
            self.gust_left -= 1
            if not self.gust_left:
                self.gust = np.zeros(3)
        if self.time >= self.target_at:
            self._new_target()
        if self.down:
            self.down -= 1
            if not self.down:
                self._launch(self._free_spot(self.pos))
            return -1.0

        command = np.clip(np.asarray(actions["rotors"], dtype=float), -1, 1)
        wanted = F_MAX * (command + 1) / 2 * self.health
        rot, omega, vel, pos = self.rot, self.omega, self.vel, self.pos
        for _ in range(SUBSTEPS):
            self.thrust += (wanted - self.thrust) * LAG_STEP
            total, *torque = MIX @ self.thrust
            # Euler's equations for a rigid body, in the body frame.
            spin = INERTIA * omega
            gyroscopic = _cross(omega, spin)
            omega = omega + (np.array(torque) - gyroscopic - SPIN_DRAG * omega) / INERTIA * H
            rot = rot @ _rotation(omega * H)
            force = rot[:, 2] * total - DRAG * vel + self.gust
            force[2] -= MASS * GRAVITY
            vel = vel + force / MASS * H
            pos = pos + vel * H
        self.rot, self.omega, self.vel, self.pos = _orthonormal(rot), omega, vel, pos

        if self._clearance(pos)[0] < RADIUS:
            self.down = DOWN_TICKS
            self.crashes += 1
            self.longest = max(self.longest, self.time - self.airborne_at)
            self.vel, self.omega, self.thrust = np.zeros(3), np.zeros(3), np.zeros(4)
            return -1.0

        distance = float(np.linalg.norm(self.target - pos))
        if distance < REACH_DISTANCE:
            self.near += DT
            if self.near >= REACH_SECONDS - 1e-9:
                self.reached += 1
                self._new_target()
        else:
            self.near = 0.0
        # Flying is never worse than -0.4, so a crash (-1) always stands out. A gentle slope
        # points to the ball from across the room; on top of it, the ball itself is a sharp peak.
        slope = max(0.0, 1.0 - distance / 12.0)
        return -0.4 + 0.6 * slope + 0.8 * float(np.exp(-((distance / 0.7) ** 2)))

    def event(self, name):
        kind, _, value = name.partition(":")
        if kind == "course" and value in COURSES:
            self._build(value)
            if self._clearance(self.pos)[0] < RADIUS + 0.05:
                self.down = 0
                self._launch(self._free_spot(self.pos))
            if self._clearance(self.target)[0] < TARGET_CLEARANCE:
                self._new_target()
        elif name == "new_target":
            self._new_target()
        elif name == "gust":
            direction = self.event_rng.standard_normal(3) * [1.0, 1.0, 0.5]
            self.gust = GUST_FORCE * direction / np.linalg.norm(direction)
            self.gust_left = GUST_TICKS
        elif name == "weak_rotor":
            if (self.health < 1).any():
                self.health = np.ones(4)
            else:
                self.health[self.event_rng.integers(4)] = WEAK
        else:
            super().event(name)

    def tag(self):
        return int(self.down > 0)

    # ---------- the expert ----------

    def _plan(self):
        """Distance to the ball from every free cell of the grid, through free cells only."""
        goal = _cell(self.target)
        dist = np.full(GRID, np.inf)
        dist[goal] = 0.0
        for _ in range(200):
            better = _relax(dist)
            better[~self.free] = np.inf
            better[goal] = 0.0
            if np.array_equal(better, dist):
                break
            dist = better
        # Each cell's best neighbour: the next step on the shortest way to the ball.
        padded = np.pad(dist, 1, constant_values=np.inf)
        costs = np.stack([padded[1 + i:1 + i + GRID[0], 1 + j:1 + j + GRID[1], 1 + k:1 + k + GRID[2]] + c
                          for (i, j, k), c in zip(OFFSETS, STEP_COST)])
        best = costs.argmin(axis=0)
        index = np.indices(GRID)
        self.next_cell = np.stack([index[a] + OFFSETS[best, a] for a in range(3)], axis=-1)
        self.dist = dist
        self.plan_for = (self.target.tobytes(), self.course)

    def _sees(self, points, clearance):
        """Whether the straight line from the drone to each point keeps `clearance` from everything."""
        fractions = np.linspace(0.0, 1.0, 16)[1:]
        path = self.pos + (points[:, None] - self.pos) * fractions[:, None]
        return (self._clearance(path.reshape(-1, 3)).reshape(len(points), -1) >= clearance).all(axis=1)

    def _carrot(self):
        """A point to fly at: the farthest point along the planned path that is in plain sight.

        Returns it and the length of the way from there to the ball.
        """
        if self.plan_for != (self.target.tobytes(), self.course):
            self._plan()
        # Close to a wall the drone may be in a cell that is not free; then it must not
        # get any closer than it already is.
        need = min(SIGHT_CLEARANCE, float(self._clearance(self.pos)[0]) - 0.02)
        here = np.array(_cell(self.pos))
        cells = np.vstack([here, here + OFFSETS])
        cells = cells[np.all((cells >= 0) & (cells < GRID), axis=1)]
        cells = cells[np.isfinite(self.dist[tuple(cells.T)])]
        if not len(cells):
            return self.pos.copy(), 0.0  # nowhere to go: hover
        centres = CENTRES[tuple(cells.T)]
        score = self.dist[tuple(cells.T)] + np.linalg.norm(centres - self.pos, axis=1)
        visible = self._sees(centres, need)
        start = tuple(cells[np.argmin(np.where(visible, score, score + 100.0))])

        path = [start]
        for _ in range(10):
            if self.dist[path[-1]] == 0:
                break
            path.append(tuple(self.next_cell[path[-1]]))
        points = np.array([self.target, *(CENTRES[c] for c in path[::-1])])  # farthest first
        seen = self._sees(points, need)
        if seen[0]:
            return self.target, 0.0
        pick = int(np.argmax(seen)) if seen.any() else len(points) - 1
        cell = path[len(path) - pick]
        return points[pick], float(self.dist[cell])

    def expert(self):
        """Path planner, position loop, attitude loop and mixer: a whole flight controller."""
        if self.down:
            return {"rotors": np.full(4, -1.0)}
        # Looking for the carrot costs more than everything else here: do it 10 times a second.
        key = (self.target.tobytes(), self.course)
        if getattr(self, "carrot_for", None) != key or self.time >= self.carrot_at:
            self.carrot, self.carrot_beyond = self._carrot()
            self.carrot_for, self.carrot_at = key, self.time + 0.1 - 1e-9
        carrot = self.carrot
        remaining = float(np.linalg.norm(carrot - self.pos)) + self.carrot_beyond
        offset = carrot - self.pos
        distance = max(float(np.linalg.norm(offset)), 1e-6)
        # Slow down near the ball and near anything solid; get pushed away from surfaces.
        probes = self.pos + np.vstack([np.zeros(3), 0.05 * np.eye(3), -0.05 * np.eye(3)])
        near = self._clearance(probes)
        gradient = (near[1:4] - near[4:7]) / 0.1
        speed = min(V_MAX, 1.2 * remaining, 0.4 + 3.0 * max(near[0] - RADIUS, 0.0))
        v_wanted = offset / distance * speed
        a_wanted = 3.0 * (v_wanted - self.vel) + 8.0 * max(0.5 - near[0], 0.0) * gradient
        # Force that gives this acceleration against gravity, drag and any gust (it knows all).
        force = MASS * a_wanted + DRAG * self.vel - self.gust
        force[2] = np.clip(force[2] + MASS * GRAVITY, 0.4 * MASS * GRAVITY, 1.8 * MASS * GRAVITY)
        sideways = np.linalg.norm(force[:2])
        limit = np.tan(np.deg2rad(35)) * force[2]
        if sideways > limit:
            force[:2] *= limit / sideways

        # The body's up axis should point along that force; keep the current heading.
        z = force / np.linalg.norm(force)
        y = _cross(z, self.rot[:, 0])
        y /= np.linalg.norm(y)
        wanted_rot = np.column_stack([_cross(y, z), y, z])
        error = wanted_rot.T @ self.rot - self.rot.T @ wanted_rot
        attitude_error = 0.5 * np.array([error[2, 1], error[0, 2], error[1, 0]])
        torque = INERTIA * (-64.0 * attitude_error - 12.8 * self.omega)
        thrust = float(force @ self.rot[:, 2])

        rotor_force = UNMIX @ np.array([thrust, *torque]) / self.health
        return {"rotors": np.clip(2 * rotor_force / F_MAX - 1, -1, 1)}

    # ---------- the viewer ----------

    def view(self):
        return {
            "pos": _rounded(self.pos),
            "rot": _rounded(self.rot.ravel(), 4),  # body -> world, row by row
            "thrust": _rounded(self.thrust / F_MAX),
            "health": _rounded(self.health, 2),
            "target": _rounded(self.target),
            "room": _rounded(ROOM.ravel()),
            "boxes": [_rounded(b.ravel()) for b in self.boxes],
            "cylinders": [_rounded(c) for c in self.cylinders],
            "rays": _rounded(np.minimum(self._ranges(), RANGE) + RADIUS),  # from the centre
            "ray_dirs": _rounded(RAYS.ravel()),
            "range": RANGE + RADIUS,
            "arm": ARM,
            "radius": RADIUS,
            "course": self.course,
            "down": self.down > 0,
            "crashes": self.crashes,
            "reached": self.reached,
            "air": round(0.0 if self.down else self.time - self.airborne_at, 1),
            "longest": round(max(self.longest, 0.0 if self.down else self.time - self.airborne_at), 1),
            "near": round(self.near, 2),
            "gust": _rounded(self.gust) if self.gust_left else None,
            "weak": int(np.argmin(self.health)) if (self.health < 1).any() else -1,
        }


# ---------- helpers ----------


def clearance(points, boxes, cylinders, room=True):
    """Distance from each point to the nearest surface (negative inside something)."""
    points = np.atleast_2d(points)
    nearest = np.full(len(points), np.inf)
    if room:
        nearest = np.minimum(points - ROOM[0], ROOM[1] - points).min(axis=1)
    if len(boxes):
        lo, hi = boxes[:, 0], boxes[:, 1]
        d = np.maximum(lo[None] - points[:, None], points[:, None] - hi[None])  # (N, B, 3)
        outside = np.linalg.norm(np.maximum(d, 0.0), axis=2)
        nearest = np.minimum(nearest, (outside + np.minimum(d.max(axis=2), 0.0)).min(axis=1))
    if len(cylinders):
        c = cylinders
        radial = np.hypot(points[:, None, 0] - c[:, 0], points[:, None, 1] - c[:, 1]) - c[:, 2]
        vertical = np.maximum(c[:, 3] - points[:, None, 2], points[:, None, 2] - c[:, 4])
        outside = np.hypot(np.maximum(radial, 0.0), np.maximum(vertical, 0.0))
        nearest = np.minimum(nearest, (outside + np.minimum(np.maximum(radial, vertical), 0.0)).min(axis=1))
    return nearest


def _rounded(values, digits=3):
    return [round(float(v), digits) for v in np.ravel(values)]


def _rotation(turn):
    """Rotation matrix for a turn vector (axis times angle), by Rodrigues' formula."""
    angle = float(np.sqrt(turn @ turn))
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = turn / angle
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _orthonormal(rot):
    """Undo the slow drift of rounding errors: make the columns unit length and perpendicular."""
    x = rot[:, 0] / np.linalg.norm(rot[:, 0])
    y = rot[:, 1] - x * (x @ rot[:, 1])
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, _cross(x, y)])


def _cross(a, b):
    """Cross product of two 3-vectors (np.cross is slow for tiny arrays)."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _cell(point):
    """Index of the planning cell that holds a point."""
    return tuple(np.clip(((point - ROOM[0]) / CELL).astype(int), 0, GRID - 1))


def _relax(dist):
    """One round of 'my distance is at most my neighbour's plus the step'."""
    padded = np.pad(dist, 1, constant_values=np.inf)
    out = dist.copy()
    for (i, j, k), cost in zip(OFFSETS, STEP_COST):
        np.minimum(out, padded[1 + i:1 + i + GRID[0], 1 + j:1 + j + GRID[1], 1 + k:1 + k + GRID[2]] + cost, out=out)
    return out


# ---------- courses ----------

FLOOR_TO_CEILING = (ROOM[0, 2], ROOM[1, 2])
GAP = 1.0  # every passage between obstacles is at least this wide


def layout(course, seed):
    """Obstacles of a course: boxes (B, 2, 3) as low and high corners, cylinders (C, 5) as x, y, r, z0, z1.

    Each course has its own random stream. A layout is only accepted if the launch point
    is clear and every free part of the room can be reached by the drone with room to spare.
    """
    rng = np.random.default_rng([seed, zlib.crc32(course.encode())])
    for _ in range(200):
        boxes, cylinders = _draw(course, rng)
        if _reachable(boxes, cylinders):
            return boxes, cylinders
    raise RuntimeError(f"no layout found for course {course!r}")


class _Shapes:
    """A growing set of obstacles that can tell whether a new one fits in."""

    def __init__(self):
        self.boxes, self.cylinders = [], []

    def arrays(self):
        boxes = np.array(self.boxes, dtype=float).reshape(-1, 2, 3)
        cylinders = np.array(self.cylinders, dtype=float).reshape(-1, 5)
        return boxes, cylinders

    def fits(self, outline, room_gap):
        """Whether a new obstacle (points on its outline) leaves wide passages around it."""
        boxes, cylinders = self.arrays()
        others = clearance(outline, boxes, cylinders, room=False).min()
        walls = (ROOM[1, :2] - np.abs(outline[:, :2])).min()  # distance to the side walls
        launch = np.linalg.norm(outline - LAUNCH, axis=1).min()
        return others >= GAP and walls >= room_gap and launch >= 1.2


def _pillar_outline(x, y, r):
    angles = np.arange(12) * np.pi / 6
    ring = np.stack([x + r * np.cos(angles), y + r * np.sin(angles)], -1)
    return np.array([[px, py, z] for px, py in ring for z in np.linspace(0.5, 3.5, 5)])


def _box_outline(lo, hi):
    axes = [np.linspace(lo[i], hi[i], 5) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return grid[np.any((grid == lo) | (grid == hi), axis=1)]


def _add_pillars(shapes, rng, count):
    for _ in range(count):
        for _ in range(100):
            x, y, r = rng.uniform(-4.2, 4.2), rng.uniform(-4.2, 4.2), rng.uniform(0.2, 0.35)
            if shapes.fits(_pillar_outline(x, y, r), GAP):
                shapes.cylinders.append([x, y, r, *FLOOR_TO_CEILING])
                break


def _draw(course, rng):
    shapes = _Shapes()
    if course == "pillars":
        _add_pillars(shapes, rng, 7)
    elif course == "mixed":
        # A wall across most of the room, with a doorway and a gap at one end.
        side = rng.choice([-1.0, 1.0])
        x = side * rng.uniform(1.8, 2.6)
        end = rng.choice([-1.0, 1.0])  # which end of the wall is open
        span = (-5.0, 3.4) if end > 0 else (-3.4, 5.0)
        door = rng.uniform(span[0] + 2.0, span[1] - 2.0)
        for y0, y1 in ((span[0], door - 1.0), (door + 1.0, span[1])):
            shapes.boxes.append([[x - 0.1, y0, 0.0], [x + 0.1, y1, 4.0]])
        # A bar across the other half of the room, to fly over or under.
        bar_x = -side * rng.uniform(1.8, 3.2)
        bar_z = rng.uniform(1.4, 2.0)
        shapes.boxes.append([[bar_x - 0.15, -5.0, bar_z], [bar_x + 0.15, 5.0, bar_z + 0.3]])
        # A floating box.
        for _ in range(100):
            size = rng.uniform([0.8, 0.8, 0.6], [1.2, 1.2, 0.9])
            lo = np.array([rng.uniform(-4.0, 4.0 - size[0]), rng.uniform(-4.0, 4.0 - size[1]), rng.uniform(1.0, 1.8)])
            if shapes.fits(_box_outline(lo, lo + size), GAP):
                shapes.boxes.append([lo, lo + size])
                break
        _add_pillars(shapes, rng, 5)
    return shapes.arrays()


def _reachable(boxes, cylinders):
    """Every cell with room to spare must be connected to the launch point through free cells."""
    if clearance(LAUNCH, boxes, cylinders)[0] < 1.0:
        return False
    room = clearance(CENTRES.reshape(-1, 3), boxes, cylinders).reshape(CENTRES.shape[:3])
    free = room >= PLAN_CLEARANCE
    seen = np.zeros(GRID, dtype=bool)
    seen[tuple(((LAUNCH - ROOM[0]) / CELL).astype(int))] = True
    while True:
        grown = np.isfinite(_relax(np.where(seen, 0.0, np.inf))) & free
        if np.array_equal(grown, seen):
            break
        seen = grown
    return bool(np.all(seen[room >= PLAN_CLEARANCE + 0.1]))
