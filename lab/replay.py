"""Sample the simulator after its real control steps for later 3D playback.

The recorder is an observer. The brain never sees this view, and the scoring
code still uses all 50 steps per second. Recordings survive a resumed bench
through its ordinary per-seed checkpoint.
"""

import base64
import gzip
import hashlib
import json
import os

from .flight import Flight
from .worlds import DT


class Recorder(Flight):
    """Keep 10 views per second plus every crash, relaunch and target hit."""

    def __init__(self, ticks, spec, life, seed):
        super().__init__(ticks)
        self.meta = dict(version=1, brain=spec, life=life, seed=seed, dt=DT, ticks=ticks)
        self.frames = []
        self.previous = None

    def __call__(self, tick, world, senses, actions, valence):
        super().__call__(tick, world, senses, actions, valence)
        status = (bool(world.down), self.targets, self.crashes)
        if status == self.previous and (tick + 1) % 5 and tick + 1 != self.ticks:
            return
        self.previous = status
        view = world.view()
        # All three flight lives keep the same room and sensor layout.
        static = ("room", "boxes", "cylinders", "range", "ray_dirs", "arm", "radius", "course")
        if not self.frames:
            self.meta["room"] = {key: view[key] for key in static}
        frame = {key: value for key, value in view.items() if key not in static}
        frame["tick"] = tick + 1  # elapsed steps, not the zero-based callback index
        self.frames.append(frame)

    def result(self):
        counters = super().result()
        movie = {**self.meta, "summary": counters, "frames": self.frames}
        raw = json.dumps(movie, separators=(",", ":"), allow_nan=False).encode()
        # A checkpoint stores JSON. Keep the same payload there so it can also
        # recover a deleted replay, without running the brain a second time.
        packed = gzip.compress(raw, compresslevel=5, mtime=0)
        return {**counters, "recording": base64.b64encode(packed).decode("ascii")}


def publish(recording, folder):
    """Write an immutable, compressed sidecar. A replay URL names its exact contents."""
    data = base64.b64decode(recording, validate=True)
    key = hashlib.sha256(data).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.json.gz"
    if path.exists() and path.read_bytes() == data:
        return key
    draft = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        draft.write_bytes(data)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)
    return key
