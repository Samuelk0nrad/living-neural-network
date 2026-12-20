"""Local progress for the results page. No pending score is published here."""

import json
import os
from pathlib import Path
import time


DIRECTORY = Path(__file__).resolve().parent / ".cache" / "progress"


class Progress:
    """One writer per bench process. Count trials only after the parent receives them."""

    def __init__(self, name, total):
        self.path = DIRECTORY / f"{os.getpid()}.json"
        self.row = dict(name=name, total=total, done=0, failed=0, started=time.time(), last=None)

    def _publish(self):
        draft = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            draft.write_text(json.dumps(self.row, allow_nan=False))
            draft.replace(self.path)
        except OSError:
            # A missing dashboard must never discard a completed simulation.
            pass

    def __enter__(self):
        self._publish()
        return self

    def completed(self, life, seed, record):
        self.row["done"] += 1
        self.row["failed"] += int(bool(record.error or record.faults))
        self.row["last"] = f"{life} · seed {seed}"
        self._publish()

    def __exit__(self, *exc):
        for path in (self.path, self.path.with_suffix(".tmp")):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def current():
    rows = []
    for path in DIRECTORY.glob("*.json"):
        try:
            pid = int(path.stem)
            if pid <= 0 or path.is_symlink():
                continue
            if os.name == "posix":
                os.kill(pid, 0)  # existence check only, no signal sent
            row = json.loads(path.read_text())
            if not isinstance(row["name"], str) or not 0 <= row["failed"] <= row["done"] <= row["total"]:
                continue
            rows.append({**row, "seconds": max(0, int(time.time() - row["started"]))})
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            continue  # interrupted process or a concurrent rename/removal
    return sorted(rows, key=lambda row: row["started"])
