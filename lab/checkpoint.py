"""Keep completed lives through a stop, never the state of a learning brain."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .life import Record, Segment, live
from .worlds import DT


def source_key(spec, label, world_stamp):
    """Fingerprint the loaded core, layers and dependencies after constructing the brain.

    Records contain unscored trajectories. Scoring changes re-use these trajectories,
    while changes to the task, brain or weights require simulating them again.
    """
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    digest.update(repr((label, spec, world_stamp, sys.version, np.__version__)).encode())
    paths = {root / name for name in ("api.py", "layers.py", "plugs.py", "checkpoint.py")}
    for name, module in tuple(sys.modules.items()):
        if name == "network" or name == "lab.brains" or name.startswith("lab.brains."):
            if getattr(module, "__file__", None):
                paths.add(Path(module.__file__))
    paths.update((root / "brains" / "weights").glob("*.npz"))
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:24]


def completed_life(cache, label, stamp, spec, life, seed, brain, watch=None):
    """Return a record, cache-hit flag and any observer data from that same life."""
    if watch is not None:
        # A run without an observer cannot supply counters a later one requests.
        module = sys.modules[type(watch).__module__]
        observer_code = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        stamp = (stamp, type(watch).__qualname__, observer_code)
    directory = cache / "runs" / source_key(spec, label, stamp)
    key = hashlib.sha256(repr(life).encode()).hexdigest()[:16]
    path = directory / f"{life.name}-{seed}-{key}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                fields = json.loads(str(data["metadata"]))
                fields["segments"] = [Segment(**s) for s in fields["segments"]]
                record = Record(valence=data["valence"], tags=data["tags"], **fields)
                observation = json.loads(str(data["observation"])) if watch is not None else None
                ticks = sum(round(p.minutes * 60 / DT) for p in life.phases)
                if (not record.error and not record.faults and record.segments and record.segments[-1].stop == ticks
                        and record.tags.shape == record.valence.shape == (ticks,) and np.isfinite(record.valence).all()):
                    return record, True, observation
        except (OSError, EOFError, BadZipFile, ValueError, KeyError, TypeError, IndexError):
            pass  # A damaged cache entry is a miss. Only replace it after a successful run.
    record = live(life, seed, brain=brain, watch=watch)
    observation = watch.result() if watch is not None else None
    if not record.error and not record.faults:
        directory.mkdir(parents=True, exist_ok=True)
        fields = {k: v for k, v in vars(record).items() if k not in ("valence", "tags", "segments")}
        fields["segments"] = [vars(s) for s in record.segments]
        draft = path.with_suffix(f".{os.getpid()}.tmp")
        extra = {"observation": json.dumps(observation, allow_nan=False)} if observation is not None else {}
        try:
            with draft.open("wb") as stream:
                np.savez_compressed(stream, valence=record.valence, tags=record.tags, metadata=json.dumps(fields), **extra)
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)
    return record, False, observation
