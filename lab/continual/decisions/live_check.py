"""Compare every 3D demo with archived visits or an independent run of the motion-only checkpoint."""

import argparse
import asyncio
import json
from functools import cache

from .. import motion_check
from ..attention import live_check, transfer_audit
from . import live_files, stages, study


@cache
def _records():
    recipes = live_files.records(json.loads(study.SOURCE.read_text()))[1]
    visits = {
        r["case"]: r
        for r in json.loads(stages.SOURCE.read_text())["runs"]
        if r["init"] == live_files.STAGE_INIT and r["case"] in ("physics", "restart")
    }
    if any(visits[k]["sha256"] != live_files.STAGE_HASHES[k] for k in ("physics", "restart")):
        raise ValueError("Expected the first scheduled phase comparisons")
    return {**recipes, **visits}


def trace(key, plan, *, load=None):
    """Derive every command and reward independently of the 3D service."""

    def record(models, owner, body, seen, actions, menus, targets, recent_failure, command):
        endpoints, rewards, _ = transfer_audit.branches(body, [command])
        return command.tolist(), float(rewards[0, 0]), endpoints[0, 0], rewards[0, 0]

    visit, _, steps = transfer_audit.visit(
        {key: (load or live_files.load)(key)},
        key,
        plan["body"],
        plan["seed"],
        plan["delay"],
        inspect=record,
        factory=motion_check.body,
        checks=range(transfer_audit.STEPS),
    )
    return {**visit, "trace": steps}


def expected(key, plan):
    observed = trace(key, plan)
    if key == "r8-world":
        # There was no whole-visit competition for this diagnostic checkpoint.
        return observed
    run = _records()[key.removeprefix("r8-")]
    timing = "delayed" if plan["delay"] else "trials"
    (visit,) = [t for t in run[timing] if (t["seed"], t["body"]) == (plan["seed"], plan["body"])]
    if {k: v for k, v in observed.items() if k != "trace"} != visit:
        raise ValueError(f"Different evaluation for {key}")
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    asyncio.run(
        live_check.check(parser.parse_args().port, files=live_files, folder=study.FOLDER, prefix="r8-", lookup=expected)
    )
