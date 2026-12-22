"""Reproduce every command, visit aggregate and final inspection from each Round 9 viewer link."""

import argparse
import asyncio
import json
from functools import cache
from urllib.request import urlopen

import numpy as np
import websockets

from ..attention import live_check
from ..decisions.live_check import trace
from ..results import compact
from . import dashboard, evaluate, live_files, study


@cache
def records(name):
    p = evaluate.Protocol(name, "original")
    return {r["case"]: r for r in json.loads(p.source.read_text())["runs"] if r["init"] == p.INITS[0]}


def expected(key, plan):
    observed = trace(key, plan, load=live_files.load)
    spec = live_files.SPECS[key]
    row = records(spec["cohort"])[spec["case"]]
    field = "delayed" if plan["delay"] else "trials"
    (visit,) = [v for v in row[field] if (v["seed"], v["body"]) == (plan["seed"], plan["body"])]
    if {k: v for k, v in observed.items() if k != "trace"} != visit:
        raise ValueError(f"{key} did not reproduce its visit")
    return observed


def served_examples(port):
    with urlopen(f"http://127.0.0.1:{port}/study.json", timeout=15) as response:
        served = json.load(response)["research"]["rewardExamples"]
    # The static dashboard stores eight decimals. Verify that exact serialization,
    # then compare unrounded outcomes and scores to the WebSocket stream.
    series = dashboard.examples()
    if served != compact(series):
        raise ValueError("The served examples differ from the installed networks")
    return series


async def inspect_examples(port):
    """Match the served dashboard to all frozen forecasts and the live driver to every fork."""
    series = await asyncio.to_thread(served_examples, port)
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws/experiment", proxy=None) as socket:
        await asyncio.wait_for(socket.recv(), timeout=10)

        async def send(kind, **fields):
            await socket.send(json.dumps(dict(fields, type=kind)))
            msg = json.loads(await asyncio.wait_for(socket.recv(), timeout=20))
            if msg["type"] == "error":
                raise ValueError(msg["text"])
            return msg

        for body in dict.fromkeys(item["body"] for item in series.values()):
            records = sorted([row for row in series.values() if row["body"] == body], key=lambda r: r["step"])
            for delay, field in ((0, "trials"), (40, "delayed")):
                first = records[0]
                await send(
                    "start",
                    method="frozen",
                    model=first["driver"],
                    reference=first["selected"],
                    seed=first["seed"],
                    body=body,
                    delay=delay,
                )
                step = 0
                for item in records:
                    while step < item["step"]:
                        msg = await send("step")
                        step += 1
                        if msg["number"] != step:
                            raise ValueError("Missing or repeated decision")
                    sample = item[field]
                    driver = sample["observers"][item["driver"]]
                    if msg["model"]["chosen"] != driver["chosen"] or not np.array_equal(
                        msg["model"]["scores"], np.sum(driver["rewards"], axis=1)
                    ):
                        raise ValueError("Live driver disagrees with the dashboard")
                    inspected = await send("inspect", number=step)
                    if inspected["proposals"] != sample["actions"] or inspected["outcomes"] != sample["rewards"]:
                        raise ValueError("Alternative commands or rewards differ from the dashboard")
                print(
                    "Verified", len(records), "decisions with 21 alternatives on", body, "at", delay, "ms", flush=True
                )


async def check(port):
    await live_check.check(port, files=live_files, folder=study.FOLDER, prefix="r9-", lookup=expected)
    await inspect_examples(port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    asyncio.run(check(args.port))
