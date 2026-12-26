"""Bounded four-device training with independent, restartable offline scoring.

Invoke from the exported project root. This process never accesses a cloud API.
Every training subprocess has a single visible device. Scores only use CPUs.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, writer):
    path.parent.mkdir(exist_ok=True, parents=True)
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    part.replace(path)


def save(path, data):
    raw = encode(data)
    publish(path, lambda stream: stream.write(raw))


def save_result(path, key, job, files, **extra):
    """Publish one bundle only after all files have closed and passed validation."""
    payload = {name: p.read_bytes() for name, p in files.items()}
    manifest = {"job": key, "spec": sha(encode(job)), "digests": {k: sha(v) for k, v in payload.items()}, **extra}

    def write(stream):
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
            for name, data in payload.items():
                bundle.writestr(name, data)
            bundle.writestr("record.json", encode(manifest))

    publish(path, write)


def members(path, key, job, destination=None):
    """Check all bytes before trusting a restart or passing weights to the scoring process."""
    with zipfile.ZipFile(path) as archive:
        record = json.loads(archive.read("record.json"))
        if record["job"] != key or record["spec"] != sha(encode(job)):
            raise ValueError(f"{key} was produced by a different experiment")
        names = record["digests"]
        if not names or sorted(archive.namelist()) != sorted([*names, "record.json"]):
            raise ValueError(f"Unexpected checkpoint inventory for {key}")
        for name, digest in names.items():
            entry = archive.getinfo(name)
            if not re.fullmatch(r"[a-z0-9_-]+\.(?:json|npz)", name) or entry.file_size > 64 * 2**20:
                raise ValueError(f"Invalid record member for {key}")
            data = archive.read(entry)
            if sha(data) != digest:
                raise ValueError(f"Damaged result for {key}")
            if destination is not None:
                (destination / name).write_bytes(data)
    return record


def train_one(root, key, job, tiny):
    import torch

    from lab.continual.loop import local_study as ls

    torch.set_num_threads(1)
    if not tiny and torch.cuda.device_count() != 1:
        raise RuntimeError("The training worker must see exactly one accelerator")
    if not tiny:
        torch.cuda.set_per_process_memory_fraction(0.82)
    t = time.monotonic()
    spec = ls.Study.from_dict(job["study"])
    parent = Path("inputs") / job["parent"]
    if sha(parent.read_bytes()) != job["parent_sha256"]:
        raise ValueError("Parent payload changed")
    if tiny and job.get("test_failure"):
        raise ValueError("Deliberate setup for the interrupted-queue test")
    device = "cpu" if tiny else "cuda"
    with tempfile.TemporaryDirectory() as work:
        train = Path(work) / key
        ls.run(spec, train, device=device, graph=not tiny, initial=parent, report=128)
        elapsed = time.monotonic() - t
        manifest = read(train / "manifest.json")
        if manifest["parent"]["sha256"] != job["parent_sha256"]:
            raise ValueError("Lineage mismatch")
        if manifest != read(train / "control.json"):
            raise ValueError("Endpoint is not the final step")
        expected = {f"control-{lesson.name}.npz" for lesson in spec.lessons}
        if spec.pre:
            expected.update(f"physics-{lesson.name}.npz" for lesson in spec.lessons)
        if expected != set(manifest["files"]):
            raise ValueError("Incomplete panel")
        for file, digest in manifest["files"].items():
            if sha((train / file).read_bytes()) != digest:
                raise ValueError("Changed checkpoint before transfer")
        # No serialized optimizer or executable objects cross the worker boundary.
        files = {f.name: f for f in train.iterdir() if f.suffix in (".npz", ".json")}
        save_result(
            root / "train" / (key + ".zip"),
            key,
            job,
            files,
            training_s=elapsed,
            reserved_mib=0 if tiny else torch.cuda.max_memory_reserved() / 2**20,
            torch=str(torch.__version__),
            device="cpu" if tiny else torch.cuda.get_device_name(0),
        )


def score_one(root, key, job, tiny):
    with tempfile.TemporaryDirectory() as work:
        training = Path(work) / key
        training.mkdir()
        record = members(root / "train" / (key + ".zip"), key, job, training)
        output = Path(work) / "scores"
        start = time.monotonic()
        # Run in this process. No GPU is visible to the scorer.
        import score_panel

        score_panel.main([str(training), str(output)] + (["--tiny"] if tiny else []))
        files = {name: output / name for name in ("flight.npz", "flight.json", "transfer.json")}
        expected = read(training / "manifest.json")["files"]
        raw = read(files["transfer.json"])
        if not raw or len(read(files["flight.json"])) != 2 * len(job["study"]["lessons"]):
            raise ValueError("Incomplete score panel")
        save_result(
            root / "score" / (key + ".zip"),
            key,
            job,
            files,
            scoring_s=time.monotonic() - start,
            models=expected,
            training_record=sha(encode(record)),
        )


def devices(tiny):
    if tiny:
        return [""] * 4
    import numpy as np
    import torch

    if str(torch.__version__) != "2.13.0+cu130" or np.__version__ != "2.5.5":
        raise RuntimeError("Unexpected numerical environment")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("Four working GPUs are required")
    labels = [torch.cuda.get_device_name(i) for i in range(4)]
    if not all("L4" in name.split() for name in labels):
        raise RuntimeError(f"Unexpected devices {labels}")
    print("Device verification", labels, torch.__version__, np.__version__, flush=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(visible) != 4 or len(set(visible)) != 4 or any(not v for v in visible):
        raise ValueError("Expect four distinct visible device IDs")
    return visible


class Queue:
    """One sequential queue per device. Scoring never occupies a training slot."""

    def __init__(self, plan, root, tiny):
        self.plan, self.root, self.tiny = plan, root, tiny
        self.jobs = plan["jobs"]
        self.ident = sha(encode(plan))
        self.queues = plan["queues"]
        ordered = [k for q in self.queues for k in q]
        if len(self.queues) != 4 or sorted(ordered) != sorted(self.jobs) or not ordered:
            raise ValueError("Provide four device queues with no omissions or duplicate jobs")
        if any(not re.fullmatch("[a-z0-9-]+", k) for k in ordered):
            raise ValueError("Unexpected job ID")
        self.device = devices(tiny)
        self.lock = threading.Lock()
        self.stages = {"train": {}, "score": {}}
        self.start = int(os.environ["RUN_START"])
        self.until = self.start + 12900  # 3 hours 35 minutes, installation included
        self.end = self.start + 13755  # leave 45 seconds for final publication and shell exit
        self.listing = root / "progress.json"
        if self.listing.exists():
            old = read(self.listing)
            if old["started"] != self.start:
                raise ValueError("A restart must preserve the initial deadline")
            if old["plan"] != self.ident or old["tiny"] != self.tiny:
                raise ValueError("Reusing a checkpoint directory for a different plan")
        self.scorers = []
        self.stopped = threading.Event()

    def status(self, stage=None, key=None, state=None, *, final=False):
        with self.lock:
            if stage is not None:
                self.stages[stage][key] = state
            counts = {
                s: {k: list(d.values()).count(k) for k in ("running", "failed", "done", "deferred")}
                for s, d in self.stages.items()
            }
            summary = {
                "plan": self.ident,
                "tiny": self.tiny,
                "jobs": len(self.jobs),
                "started": self.start,
                "elapsed_s": int(time.time()) - self.start,
                "final": final,
                "counts": counts,
                "running": {s: [k for k, state in d.items() if state == "running"] for s, d in self.stages.items()},
                "failed": {s: [k for k, state in d.items() if state == "failed"] for s, d in self.stages.items()},
                "last": [stage, key, state],
            }
            save(self.listing, summary)
            if final:
                save(self.root / "summary.json", dict(summary, stages=self.stages))
            print("STATUS", json.dumps(summary, separators=(",", ":")), flush=True)

    def invoke(self, stage, key, device):
        path = self.root / stage / (key + ".zip")
        failed = self.root / "failures" / (stage + "-" + key + ".json")
        if path.is_file():
            try:
                prior = members(path, key, self.jobs[key])
                matches = True
                if stage == "score":
                    training = members(self.root / "train" / (key + ".zip"), key, self.jobs[key])
                    with zipfile.ZipFile(self.root / "train" / (key + ".zip")) as bundle:
                        models = json.loads(bundle.read("manifest.json"))["files"]
                    matches = prior["training_record"] == sha(encode(training)) and prior["models"] == models
            except (OSError, KeyError, ValueError, RuntimeError, TypeError, zipfile.BadZipFile):
                matches = False
            if matches:
                print("Reused", stage, key, flush=True)
                self.status(stage, key, "done")
                return True
            print("Quarantined incomplete or unpaired artifact", stage, key, flush=True)
            path.replace(path.with_suffix(".invalid"))
        if failed.exists():
            if read(failed)["spec"] != sha(encode(self.jobs[key])):
                raise ValueError("Different failed plan")
            self.status(stage, key, "failed")
            return False
        if self.stopped.is_set() or time.time() >= self.until:
            self.status(stage, key, "deferred")
            return False
        self.status(stage, key, "running")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
        command = [sys.executable, "-B", "-u", __file__, "--" + stage, key]
        if self.tiny:
            command.append("--tiny")
        try:
            if self.stopped.is_set() or time.time() >= self.until:
                self.status(stage, key, "deferred")
                return False
            run = subprocess.run(
                command,
                env=env,
                timeout=max(1, self.end - time.time()),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if run.returncode:
                raise RuntimeError(f"Child exit {run.returncode}\n{run.stdout[-1800:]}")
            members(path, key, self.jobs[key])
            print("Completed", stage, key, run.stdout[-200:], flush=True)
        except subprocess.TimeoutExpired:
            self.status(stage, key, "deferred")
            return False
        except (OSError, ValueError, KeyError, RuntimeError, zipfile.BadZipFile) as exc:
            save(failed, {"spec": sha(encode(self.jobs[key])), "reason": str(exc)[-2000:]})
            print("FAILED", stage, key, str(exc)[-1600:], flush=True)
            self.status(stage, key, "failed")
            return False
        self.status(stage, key, "done")
        return True

    def lane(self, index, scorers):
        consecutive = 0
        for key in self.queues[index]:
            if self.stopped.is_set() or time.time() >= self.until:
                break
            if self.invoke("train", key, self.device[index]):
                consecutive = 0
                future = scorers.submit(self.invoke, "score", key, "")
                with self.lock:
                    self.scorers.append(future)
            else:
                consecutive += 1
                if consecutive >= 3:
                    # Three different recipes failing in a row suggests an environment problem.
                    self.stopped.set()
                    break

    def run(self):
        self.status()
        with (
            ThreadPoolExecutor(max_workers=1 if self.tiny else 16) as scorers,
            ThreadPoolExecutor(max_workers=1 if self.tiny else 4) as lanes,
        ):
            workers = [lanes.submit(self.lane, i, scorers) for i in range(4)]
            for f in as_completed(workers):
                f.result()
            for f in as_completed(self.scorers):
                f.result()
        self.status(final=True)
        if self.stopped.is_set() or not any(v == "done" for v in self.stages["train"].values()):
            raise RuntimeError("Training setup failed or produced no checkpoints")
        if not any(v == "done" for v in self.stages["score"].values()):
            raise RuntimeError("No complete score panels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Local CPU-only integration test")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train")
    group.add_argument("--score")
    args = parser.parse_args()
    root = Path(os.environ["CKPT"])
    plan = read(Path("plan.json"))
    if bool(plan.get("tiny")) != args.tiny:
        raise ValueError("A local test must not use a production plan or vice versa")
    if args.train:
        train_one(root, args.train, plan["jobs"][args.train], args.tiny)
    elif args.score:
        score_one(root, args.score, plan["jobs"][args.score], args.tiny)
    else:
        Queue(plan, root, args.tiny).run()


if __name__ == "__main__":
    main()
