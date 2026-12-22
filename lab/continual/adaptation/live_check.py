"""Reproduce every command, visit aggregate and final inspection from each Round 9 viewer link."""

import argparse
import asyncio
import json
from functools import cache

from ..attention import live_check
from ..decisions.live_check import trace
from . import evaluate, live_files, study


@cache
def records():
    return {r["case"]: r for r in json.loads(evaluate.SOURCE.read_text())["runs"] if r["init"] == live_files.INIT}


def expected(key, plan):
    observed = trace(key, plan, load=live_files.load)
    row = records()[key.removeprefix("r9-")]
    field = "delayed" if plan["delay"] else "trials"
    (visit,) = [v for v in row[field] if (v["seed"], v["body"]) == (plan["seed"], plan["body"])]
    if {k: v for k, v in observed.items() if k != "trace"} != visit:
        raise ValueError(f"{key} did not reproduce its visit")
    return observed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    asyncio.run(live_check.check(args.port, files=live_files, folder=study.FOLDER, prefix="r9-", lookup=expected))
