"""Compare live decisions, rewards, physical poses and actual candidate menus against the study."""

import argparse
import asyncio
import json
from functools import cache, partial

import numpy as np

from ...watch.experiment import Experiment, pose
from .. import motion_check, proposal_sampling, timing_check
from ..attention import live_check
from ..trust.live_check import served
from . import controller, followup, horizon, live_files, native, spec, visits


def plans():
    return live_check.trials(spec.ROOT, live_files.SPECS, "r11-")


def drive(key, plan):
    case = "baseline" if key == live_files.REFERENCE else live_files.SPECS[key]["case"]
    seed = plan["seed"]
    body = motion_check.body(plan["body"], seed)
    if plan["delay"]:
        body = timing_check.Delay(body, plan["delay"] // 20)
    model, _ = followup.load(live_files.INIT, case) if case in horizon.CASES else controller.load(live_files.INIT, case)
    agent = model.make_agent(seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    for menu in proposal_sampling.menus(seed, body.motors, "radius-square"):
        command = agent.choose(before, menu, horizon=2)
        snapshots = []
        reward = body.step(command, ticks=4, on_tick=lambda snapshots=snapshots: snapshots.append(pose(body)))
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        yield command.tolist(), reward, snapshots, agent.last_options


@cache
def extended_visits():
    return followup.read()


def recorded(key, plan, *, rows):
    case = "baseline" if key == live_files.REFERENCE else live_files.SPECS[key]["case"]
    if live_files.SPECS[plan["model"]]["case"] in horizon.CASES:
        values = extended_visits()[
            followup.CASES.index(case),
            spec.FITS.index(live_files.INIT),
            list(followup.seeds(live_files.INIT)).index(plan["seed"]),
            spec.BODIES.index(plan["body"]),
            native.DELAYS.index(plan["delay"]),
        ]
        entry = dict(zip(followup.FIELDS, values, strict=True))
        entry.update(decisions=250, proposals=int(entry["calls"]))
    else:
        run = rows[case, live_files.INIT]
        field = "delayed" if plan["delay"] else "trials"
        (entry,) = [r for r in run[field] if (r["body"], r["seed"]) == (plan["body"], plan["seed"])]
    trace, poses, menus = [], [], []
    for command, reward, snapshots, menu in drive(key, plan):
        trace.append((command, reward))
        poses.append(snapshots)
        menus.append(menu.copy())
    if len(trace) != entry["decisions"] or float(np.mean([r for _, r in trace])) != entry["mean"]:
        raise ValueError(f"Different driving result for {key}")
    # Server messages convert pose coordinates and arrays to JSON.
    return dict(
        entry,
        trace=trace,
        poses=json.loads(json.dumps(poses, allow_nan=False)),
        menus=menus,
        offered=menus[-1].tolist(),
    )


def verify(rows):
    for plan in plans():
        live = Experiment(**plan)
        records = {side: recorded(plan[side], plan, rows=rows) for side in ("model", "reference")}
        for step in range(250):
            frame = live.step()
            for side, data in records.items():
                actual = frame[side]
                offered = (
                    live.offered[step]
                    if side == "model"
                    else (
                        live.reference.agent.last_options if plan[side] in live_files.SPECS else live.ref_draws[step][2]
                    )
                )
                if (
                    not np.array_equal(offered, data["menus"][step])
                    or offered[actual["chosen"]].tolist() != actual["action"]
                ):
                    raise ValueError(f"Different command menu for {side} on {plan['model']}")
                if (actual["action"], actual["reward"]) != data["trace"][step] or actual["poses"] != data["poses"][
                    step
                ]:
                    raise ValueError(f"Different command, reward or pose for {side} on {plan['model']}")
        for side, data in records.items():
            if any(frame[side][k] != data[k] for k in ("mean", "early", "late", "crashes")):
                raise ValueError("Different archived visit summary")
        if live.inspect(250)["proposals"] != records["model"]["offered"]:
            raise ValueError("Different proposals in audit")
        print("Matched both drivers on", plan["model"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int)
    args = p.parse_args()
    rows = visits.read()
    if args.port:
        served(args.port, key="proposals", folder=spec.ROOT)
        asyncio.run(
            live_check.check(
                args.port, files=live_files, folder=spec.ROOT, prefix="r11-", lookup=partial(recorded, rows=rows)
            )
        )
    else:
        verify(rows)
