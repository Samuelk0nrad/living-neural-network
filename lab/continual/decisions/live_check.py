"""Run every Round 8 comparison through the actual viewer and check against both archived visits."""

import argparse
import asyncio
import json
from functools import cache

from ..attention import live_check
from . import live_files, study


@cache
def _records():
    return live_files.records(json.loads(study.SOURCE.read_text()))[1]


def expected(key, plan):
    run = _records()[key.removeprefix("r8-")]
    timing = "delayed" if plan["delay"] else "trials"
    (visit,) = [t for t in run[timing] if (t["seed"], t["body"]) == (plan["seed"], plan["body"])]
    return visit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    asyncio.run(
        live_check.check(parser.parse_args().port, files=live_files, folder=study.FOLDER, prefix="r8-", lookup=expected)
    )
