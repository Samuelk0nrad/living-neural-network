"""Private, local snapshots for a single live viewer. Never used by the bench.

Only the CLI chooses the slot. There is deliberately no file import route.
Pickle preserves shared objects, generator states and the trained models, but
is executable. Authenticate every byte with a private per-slot key before
decoding anything. A changed runtime or model source also stops a restore.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import pickle
import re
import secrets
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TAG = b"living-neural-network/watch/1\0"
KEY_SIZE = 32


def sources():
    """Fingerprint simulation code, including only loaded learner modules."""
    lab = ROOT / "lab"
    files = {lab / f"{stem}.py" for stem in ("api", "camera", "layers", "life", "plugs", "watch/session")}
    files.update((lab / "worlds").glob("*.py"))
    if "lab.watch.storage" in sys.modules:
        files.add(lab / "watch/storage.py")
    for name, module in tuple(sys.modules.items()):
        if name == "network" or name == "lab.brains" or name.startswith("lab.brains."):
            if getattr(module, "__file__", None):
                files.add(Path(module.__file__).resolve())
    if "lab.brains.eyes" in sys.modules:
        files.update((lab / "brains/weights").glob("*.npz"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def default_folder():
    state = os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state"
    return Path(state) / "living-neural-network/watch"


class LifeFile:
    """Hold the exclusive writer lock and its private key for the server lifetime."""

    def __init__(self, label, folder=None):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", label):
            raise ValueError("Use a short name with letters, digits, _ or -, starting with a letter or digit.")
        self.label = label
        self.folder = Path(folder) if folder is not None else default_folder()
        self.path = self.folder / (label + ".life")
        self.key_file = None
        self.code = None

    def __enter__(self):
        if os.name != "posix":
            raise ValueError("Local life slots require POSIX file locking.")
        import fcntl

        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = self.folder.stat()
        if self.folder.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f"Use a private state directory owned by you with mode 0700 at {self.folder}")
        name = self.folder / (self.label + ".key")
        key = os.fdopen(os.open(name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b")
        try:
            info = os.fstat(key.fileno())
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ValueError("The live viewer's local key must be private.")
            try:
                fcntl.flock(key, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError(f"Another viewer is already using {self.label!r}.") from None
            self.key = key.read(KEY_SIZE + 1)
            if not self.key and not self.path.exists():
                self.key = secrets.token_bytes(KEY_SIZE)
                key.write(self.key)
                key.flush()
                os.fsync(key.fileno())
            if len(self.key) != KEY_SIZE:
                raise ValueError("Missing or incomplete local key. The saved life was left alone.")
        except BaseException:
            key.close()
            raise
        self.key_file = key
        return self

    def __exit__(self, *exc):
        self.key_file.close()
        self.key = self.key_file = None

    def _mac(self):
        return hmac.new(self.key, TAG + self.label.encode() + b"\0", "sha256")

    def save(self, data):
        if self.code is None:
            self.code = sources()
        info = {"runtime": [sys.version, np.__version__], "source": self.code}
        # Never truncate the previous life on an exception or an interrupted write.
        mac = self._mac()
        file = tempfile.NamedTemporaryFile(dir=self.folder, delete=False)
        path = Path(file.name)
        try:
            with file:
                file.write(bytes(mac.digest_size))
                file.write(json.dumps(info, separators=(",", ":")).encode() + b"\n")
                pickle.dump(data, file, protocol=5)
                file.seek(mac.digest_size)
                while chunk := file.read(1024 * 1024):
                    mac.update(chunk)
                file.seek(0)
                file.write(mac.digest())
                file.flush()
                os.fsync(file.fileno())
            path.replace(self.path)
        finally:
            path.unlink(missing_ok=True)

    def restore(self):
        if not self.path.exists():
            return None
        # Decode the same immutable bytes we authenticated, without reopening the file.
        data = self.path.read_bytes()
        mac = self._mac()
        start = mac.digest_size
        mac.update(memoryview(data)[start:])
        if not hmac.compare_digest(data[:start], mac.digest()):
            raise ValueError("This saved life is damaged or from a different local slot.")
        boundary = data.index(b"\n", start)
        info = json.loads(data[start:boundary])
        if info["runtime"] != [sys.version, np.__version__]:
            raise ValueError("Python or NumPy changed. Open the saved life with the original runtime.")
        for name, expected in info["source"].items():
            path = ROOT / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{name} changed. Use the original checkout or another --keep name.")
        self.code = info["source"]
        return pickle.loads(memoryview(data)[boundary + 1:])
