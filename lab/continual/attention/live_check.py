"""Replay the Round 7 demo links against a local viewer and compare both sides with their saved visits."""

import argparse
import asyncio
import json
import re
from functools import cache
from urllib.parse import parse_qs, urlsplit

import numpy as np
import websockets

from . import live_files, trust


def trials(folder=trust.FOLDER, specs=live_files.SPECS, prefix="r7-"):
    """Read the actual links. Require one distinct default pairing per installed demo."""
    page = (folder / "live.md").read_text()
    plans = {}
    for url in re.findall(r"http://127[.]0[.]0[.]1:8770/live.html[?][^ )]+", page):
        params = parse_qs(urlsplit(url).query, strict_parsing=True)
        if any(len(values) != 1 for values in params.values()):
            raise ValueError(f"Ambiguous viewer URL {url}")
        request = {key: values[0] for key, values in params.items()}
        key = request["model"]
        if not key.startswith(prefix):
            continue
        if request.pop("stop", None) != "1" or request["reference"] != specs[key]["reference"]:
            raise ValueError(f"Unexpected comparison in {url}")
        request["seed"] = int(request["seed"])
        request["delay"] = int(request.get("delay", 0))
        if request["delay"] not in (0, 40) or request != plans.setdefault(key, request):
            raise ValueError(f"Expected a single archived configuration for {key}")
    if plans.keys() != specs.keys():
        raise ValueError(f"The live guide must include all {folder.name} models")
    return plans.values()


@cache
def _archive(study):
    return json.loads((trust.FOLDER / "data" / f"{study}.json").read_text())["runs"]


def expected(key, plan):
    if key in ("adaptive", "selected"):
        study, case = "memory", "adaptive" if key == "adaptive" else "fixed8"
    else:
        demo = live_files._DEMOS[key]
        study, case = demo.study, demo.case
        if study == "scale":
            case += "/adaptive"
    run = live_files._record(_archive(study), case)
    timing = "delayed" if plan["delay"] else "trials"
    (visit,) = [t for t in run[timing] if (t["seed"], t["body"]) == (plan["seed"], plan["body"])]
    return visit


async def replay(socket, plan, *, lookup=expected):
    async def send(**params):
        await socket.send(json.dumps(params))
        msg = json.loads(await asyncio.wait_for(socket.recv(), timeout=20))
        if msg["type"] == "error":
            raise ValueError(msg["text"])
        return msg

    records = {side: lookup(plan[side], plan) for side in ("model", "reference")}
    initial = await send(type="start", method="frozen", **plan)
    if initial["type"] != "ready" or initial["ticks"] != 4:
        raise ValueError("Expected an 80 ms trial")
    proposals = dict.fromkeys(records, 0)
    for step in range(1, 251):
        msg = await send(type="step")
        if msg["type"] != "step" or msg["number"] != step:
            raise ValueError(f"Missing step {step}")
        for side, record in records.items():
            if len(msg[side]["poses"]) != 4:
                raise ValueError("Incomplete 3D trajectory")
            if "trace" in record:
                action, reward = record["trace"][step - 1]
                if (msg[side]["action"], msg[side]["reward"]) != (action, reward):
                    raise ValueError(
                        f"{plan[side]} issued a different command or received a different reward at step {step}"
                    )
            if "poses" in record and msg[side]["poses"] != record["poses"][step - 1]:
                raise ValueError(f"{plan[side]} showed a different pose at step {step}")
            proposals[side] += msg[side]["count"]
    for side, record in records.items():
        if record["decisions"] != 250 or proposals[side] != record["proposals"]:
            raise ValueError("Different planning budget")
        for field in ("mean", "early", "late", "crashes"):
            np.testing.assert_allclose(
                msg[side][field], record[field], atol=1e-14, rtol=0, err_msg=f"{plan[side]} {field}"
            )
    inspection = await send(type="inspect", number=250)
    if "offered" in records["model"] and inspection["proposals"] != records["model"]["offered"]:
        raise ValueError("The inspector showed different commands from those scored by the pilot")
    if inspection["outcomes"][msg["model"]["chosen"]][0] != msg["model"]["reward"]:
        raise ValueError("Inspecting the chosen command did not reproduce its first reward")


async def check(port, *, files=live_files, folder=trust.FOLDER, prefix="r7-", lookup=expected):
    """Use one new connection, leaving trials open in other tabs untouched."""
    files.check()
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws/experiment", proxy=None) as socket:
        menu = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
        if menu["defaultModel"] != "candidate" or not files.SPECS.keys() <= menu["models"].keys():
            raise ValueError(f"Use the updated viewer with the {folder.name} models installed")
        for plan in trials(folder, files.SPECS, prefix):
            await replay(socket, plan, lookup=lookup)
            print("Matched", plan["model"], "and", plan["reference"], "on", plan["body"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8770)
    asyncio.run(check(parser.parse_args().port))
