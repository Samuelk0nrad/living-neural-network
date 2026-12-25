"""Verify the live simulator against every Round 10 link and the saved dashboard."""

import argparse
import asyncio
import json
from functools import partial
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .. import motion_check, proposal_sampling, timing_check
from ..attention import live_check
from ..context import ContextAgent
from ..results import compact
from . import archive, live_files, portable, spec


def recorded(key, plan, *, runs):
    """Use the archived policy and an independent physical visit to reconstruct the command stream."""
    row = live_files.expected(runs, key, plan)
    seed = plan["seed"]
    body = motion_check.body(plan["body"], seed)
    if plan["delay"]:
        body = timing_check.Delay(body, plan["delay"] // 20)
    info = live_files.SPECS[key]
    model, _ = portable.load(info["init"], info["case"])
    agent = model.make_agent(seed) if hasattr(model, "make_agent") else ContextAgent(model, "frozen", seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    trace = []
    for menu in proposal_sampling.menus(seed, body.motors, "radius-square"):
        command = agent.choose(before, menu, horizon=2)
        reward = body.step(command, ticks=4)
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        trace.append((command.tolist(), reward))
    if len(trace) != row["decisions"] or float(np.mean([r for _, r in trace])) != row["mean"]:
        raise ValueError(f"{key} did not reproduce its archived visit")
    return {**row, "trace": trace}


def served(port, *, key="trust", folder=spec.FOLDER):
    """Check the new study and all linked notes in the actual lab process."""
    base = f"http://127.0.0.1:{port}"
    with urlopen(base + "/study.json", timeout=15) as response:
        study = json.load(response)[key]
    if study != compact(json.loads((folder / "data/dashboard.json").read_text())):
        raise ValueError("The live study is stale")
    static = Path(__file__).resolve().parents[2] / "watch/static"
    files = {
        f: static / f
        for f in ("dashboard.html", "dashboard.js", "dashboard.css", "live.html", "live-core.js", "live.js")
    }
    files.update({"api/notes/" + k: folder.parent / k for k in study["notes"]})
    for path, file in files.items():
        with urlopen(base + "/" + path, timeout=10) as response:
            if response.read() != file.read_bytes():
                raise ValueError(f"The live copy of {path} is stale")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    served(args.port)
    rows = [r for tag in ("", "repeat-") for r in archive.read_json(archive.paths(tag)["visits"])["runs"]]
    asyncio.run(
        live_check.check(
            args.port, files=live_files, folder=spec.FOLDER, prefix="r10-", lookup=partial(recorded, runs=rows)
        )
    )
