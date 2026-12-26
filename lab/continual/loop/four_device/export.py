"""Reproduce the code and data allowlist for one offline four-device experiment."""

import argparse
import ast
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

from study_plan import assignments

SOURCE = "04ed896c2c7cc3c267cfea465907996e3ed5a498"
ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
MODULES = [
    "__init__",
    "cell",
    "config",
    "cold_lesson",
    "cold_scan",
    "dense_lesson",
    "factor_training",
    "link_world",
    "local_compare",
    "local_study",
    "mechanics",
    "policy",
    "practice",
    "practice_stream",
    "pulse",
    "pulse_control",
    "pulse_eval",
    "range_lesson",
    "range_sensors",
    "rigs",
    "rotor_lesson",
    "screen_archive",
    "teacher",
    "thrust_world",
    "train",
]
KEEP = {
    "rigs": ({"torch"}, {"Rig"}),
    "train": (
        {"gc", "hashlib", "json", "math", "asdict", "np", "torch", "Loop", "STAMP", "TIME_FEATURE", "Recipe"},
        {"_initialize", "_rate", "save", "release_graphs"},
    ),
}


def get(path):
    return subprocess.check_output(["git", "show", SOURCE + ":" + path], cwd=ROOT)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trim(raw, bindings, definitions):
    """Retain the original function bodies without unrelated experiment imports."""
    source = raw.decode()
    parts = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            node.names = [n for n in node.names if (n.asname or n.name) in bindings]
            if node.names:
                parts.append(ast.unparse(node))
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions:
            parts.append("\n\n" + ast.get_source_segment(source, node))
    return ("\n".join(parts) + "\n").encode()


def files():
    for path in ("lab/__init__.py", "lab/continual/__init__.py"):
        yield path, get(path)
    for name in MODULES:
        path = f"lab/continual/loop/{name}.py"
        raw = get(path)
        if name in KEEP:
            raw = trim(raw, *KEEP[name])
        compile(raw, path, "exec")
        yield path, raw
    for name in ("queue_four.py", "score_panel.py", "run.sh", "requirements.txt"):
        yield name, (HERE / name).read_bytes()


def export(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    data = dict(files())
    jobs, queues = {}, [[] for _ in range(4)]
    parents = {}
    seen = set()
    for slot, key, path, study in assignments():
        if path not in parents:
            content = get("research/round-12/" + path)
            parents[path] = sha(content)
            data["inputs/" + parents[path] + ".npz"] = content
        digest = parents[path]
        job = {"study": study, "parent": digest + ".npz", "parent_sha256": digest}
        identity = json.dumps(job, sort_keys=True)
        if key in jobs or identity in seen:
            raise ValueError(f"Duplicated job {key}")
        seen.add(identity)
        queues[slot].append(key)
        jobs[key] = job
    plan = {"source": SOURCE, "parents": parents, "jobs": jobs, "queues": queues}
    data["plan.json"] = (json.dumps(plan, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    data["SHA256SUMS"] = "".join(f"{sha(v)}  {k}\n" for k, v in sorted(data.items())).encode()
    for name, raw in sorted(data.items()):
        file = folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("xb") as f:
            f.write(raw)
        file.chmod(0o755 if name == "run.sh" else 0o644)
    archive = folder.with_suffix(".tar.gz")
    with (
        archive.open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as compressed,
        tarfile.open(fileobj=compressed, mode="w") as tar,
    ):
        for name, raw in sorted(data.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o755 if name == "run.sh" else 0o644
            tar.addfile(info, io.BytesIO(raw))
    print("Jobs per device", [len(q) for q in queues])
    print(
        "Inputs", len(parents), "files", len(data), "bytes", archive.stat().st_size, "SHA256", sha(archive.read_bytes())
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
