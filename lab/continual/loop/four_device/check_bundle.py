"""Offline test of an exported experiment, with no external services or GPU access."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path


def run(folder):
    folder = folder.resolve()
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        stage = base / "training"
        shutil.copytree(folder, stage)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONDONTWRITEBYTECODE="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CKPT=str(base / "out"),
            RUN_START=str(int(time.time())),
        )
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], check=True, cwd=stage, env=env)
        payload = json.loads((stage / "plan.json").read_bytes())
        plan = {"jobs": {}, "queues": [[], [], [], []], "tiny": True}
        choices = ["twin-1241", "hard-1242", "response-1243", "prior-1244", "larger-1241"]
        for i, key in enumerate(choices):
            task = payload["jobs"][key]
            spec = task["study"]
            spec.update(
                goals=4, steps=8, pre=2 if spec["pre"] else 0, batch=4, teacher_horizon=4, ramp=2, teacher_stride=2
            )
            if i == 0:
                task["test_failure"] = True
            plan["jobs"][key] = task
            plan["queues"][max(0, i - 1)].append(key)
        (stage / "plan.json").write_text(json.dumps(plan))
        root = Path(env["CKPT"])

        def launch():
            result = subprocess.run(
                [sys.executable, "-B", "-u", "queue_four.py", "--tiny"],
                cwd=stage,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if result.returncode:
                raise RuntimeError(result.stdout[-3500:])
            summary = json.loads((root / "summary.json").read_bytes())
            assert summary["failed"] == {"train": choices[:1], "score": []}, result.stdout[-3500:]
            for kind in ("train", "score"):
                assert summary["counts"][kind]["done"] == 4, summary
            print("Local CPU simulation", summary["counts"], flush=True)

        launch()
        paths = list(root.glob("*/*.zip"))
        assert len(paths) == 8
        broken = root / "score" / "hard-1242.zip"
        before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths if p != broken}
        with zipfile.ZipFile(broken) as z:
            previously = {name: z.read(name) for name in z.namelist() if name != "record.json"}
        broken.replace(broken.with_suffix(".zip.part"))
        launch()
        assert all((p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) == v for p, v in before.items())
        with zipfile.ZipFile(broken) as z:
            assert all(z.read(name) == data for name, data in previously.items())
        assert not list(root.rglob("*.part"))
        print("Restart preserved all complete bundles and reproduced missing measures", flush=True)
        # Keep a complete-looking score for a stale training record and interrupt
        # a different archive. Both must be isolated and re-created.
        with zipfile.ZipFile(broken) as z:
            changed = json.loads(z.read("record.json"))
        changed["training_record"] = "0" * 64
        with zipfile.ZipFile(broken, "w") as z:
            for name, data in previously.items():
                z.writestr(name, data)
            z.writestr("record.json", json.dumps(changed))
        damaged = root / "score" / "larger-1241.zip"
        damaged.write_bytes(b"partial")
        launch()
        for path in (broken, damaged):
            assert path.with_suffix(".invalid").exists()
        with zipfile.ZipFile(broken) as z:
            assert json.loads(z.read("record.json"))["training_record"] != "0" * 64
            assert all(z.read(name) == data for name, data in previously.items())
        altered = dict(env, RUN_START=str(int(env["RUN_START"]) + 10000))
        wrong = subprocess.run(
            [sys.executable, "-B", "-u", "queue_four.py", "--tiny"],
            cwd=stage,
            env=altered,
            capture_output=True,
            text=True,
            check=False,
        )
        assert wrong.returncode and "preserve the initial deadline" in wrong.stderr
        print("Damaged and stale scores quarantined. Changed start time rejected.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
