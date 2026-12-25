"""Replay each documented preset through the running lab and an independent physical clock."""

import argparse
import json
import re
from urllib.parse import parse_qsl

import numpy as np

from . import cohort, drive, future_check, live_files, streaming


def presets(*, hidden=False):
    for text in re.findall(r"live\.html\?([^)]*)\)", (cohort.FOLDER / "live.md").read_text()):
        row = dict(parse_qsl(text))
        if row["body"].startswith("hidden-") != hidden:
            continue
        yield {
            "model": row["model"],
            "reference": row["reference"],
            "body": row["body"],
            "seed": int(row["seed"]),
            "delay": int(row.get("delay", 0)),
        }


def check_paths(args, shape, frames):
    windows = 2 if shape["continuous"] else 1
    plan = None if shape["extra"] else np.zeros((len(frames) * windows, 1, 3), int)
    values, counts, _ = future_check.visit(
        *args, 3, 3, length=len(frames), prefix=True, continuous=shape["continuous"], schedule=plan
    )
    measured = np.array([[r["pathBefore"], r["pathAfter"]] for r in frames])
    np.testing.assert_array_equal(measured[:, :windows].reshape(-1, 1, 3), counts)
    if windows == 1:
        np.testing.assert_array_equal(measured[:, 1], 0)
    np.testing.assert_array_equal([r["calls"] for r in frames], 2 + measured.max(2).sum(1))
    np.testing.assert_allclose(
        [r["prediction"] for r in frames],
        np.array([r["pathPredictions"] for r in frames], np.float32).mean(1),
        rtol=0.0,
        atol=0.0,
    )
    return values


def check_private(args, shape, frames):
    """Compare every private update count and reward with the evaluation clock."""
    from . import spare

    scores, counts, rewards = spare.visit(*args, cap=shape["private"], cycles=len(frames), trace=True)
    observed = np.asarray([f["privateCalls"] for f in frames])
    np.testing.assert_array_equal(observed.reshape(-1, 1), counts)
    np.testing.assert_array_equal([f["calls"] for f in frames], 2 + observed.sum(1))
    np.testing.assert_allclose([f["firstReward"] for f in frames], rewards[0, ::2], atol=1e-14, rtol=0)
    means = rewards.reshape(len(frames), 2).mean(1)
    np.testing.assert_allclose([f["reward"] for f in frames], means, atol=1e-14, rtol=0)
    return np.array([[scores[0, 0], np.repeat(means, 4)[:250].mean(), scores[0, 1], scores[0, 2]]])


def check_hidden(row, frames):
    """Compare both live trajectories and the displayed targets with the study."""
    from ..goals import _score
    from . import preference, utility

    family = row["body"].removeprefix("hidden-")
    for role in ("model", "reference"):
        previous = row[role] == "previous"
        key = row["model"] if previous else row[role]
        case = key.split("-", 1)[1]
        if key in live_files.SPECS and "consequence" in live_files.SPECS[key]:
            from . import consequence

            net = consequence.model(consequence.SERIES["scaled"], live_files.SPECS[key]["consequence"], live_files.INIT)
        elif key in live_files.SPECS and "physical" in live_files.SPECS[key]:
            from . import batch_scale, coverage

            name = live_files.SPECS[key]["physical"]
            net = batch_scale.model(name) if name == "long_run" else coverage.model(name, live_files.INIT)
        elif key in live_files.SPECS and "duration" in live_files.SPECS[key]:
            from . import duration

            net = duration.model(live_files.SPECS[key]["duration"], live_files.INIT)
        else:
            net = utility.model(case, live_files.FIRST_GOAL)
        expected = preference.reversal_traces(net, case, row["seed"], family)[int(previous)]
        steps = [f[role] for f in frames]
        poses = [p for f in steps for p in f["poses"]]
        scores = _score(np.array([p["puck"] for p in poses]), np.array([p["target"] for p in poses]))
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal([f["reward"] for f in steps], expected.reshape(250, 4).mean(1))
        np.testing.assert_array_equal(
            [steps[-1][k] for k in ("mean", "early", "late")],
            [expected.mean(), expected[:250].mean(), expected[500:].mean()],
        )
    if not frames[-1]["finished"] or frames[-2]["finished"]:
        raise ValueError("The goal experiment must end at 20 seconds")


def verify(port):
    from websockets.sync.client import connect

    with connect(f"ws://127.0.0.1:{port}/ws/experiment", open_timeout=10, proxy=None) as link:
        menu = json.loads(link.recv(timeout=20))
        found = {k for k in menu["models"] if k.startswith("r12-")}
        if found != live_files.SPECS.keys() or menu["defaultModel"] != "candidate":
            raise ValueError("Unexpected models or default")

        def command(verb, **params):
            link.send(json.dumps(dict(type=verb, **params)))
            packet = json.loads(link.recv(timeout=20))
            if packet["type"] == "error":
                raise ValueError(packet["text"])
            return packet

        done, examples = set(), set()
        for row in presets():
            key = row["model"]
            shape = live_files.SPECS[key]
            trial = tuple(sorted(row.items()))
            if trial in examples:
                raise ValueError("Duplicate documented example")
            examples.add(trial)
            done.add(key)
            command("start", **row)
            frames = [command("step")["model"] for _ in range(250)]
            if not all(len(f["poses"]) == 4 and f["direct"] and f["chosen"] is None for f in frames):
                raise ValueError("Incomplete pose stream or external action selection")
            net = live_files.load(key, cohort.FOLDER)
            if "consequence" in shape:
                for frame in frames:
                    if "winChance" in frame or "prediction" in frame:
                        raise ValueError("This practice schedule has no comparable 40 ms forecast")
                    gap = np.abs(np.subtract(frame["action"], frame["firstAction"])).mean()
                    np.testing.assert_allclose(frame["commandChange"], gap, atol=2e-7, rtol=0.0)
            args = net, row["body"], [row["seed"]], row["delay"]
            if shape.get("paths"):
                values = check_paths(args, shape, frames)
            elif "private" in shape:
                values = check_private(args, shape, frames)
            elif shape["online"]:
                plan = np.full((250, 1), 2) if shape["full"] else None
                values, calls = streaming.rollout(*args, schedule=plan)
                np.testing.assert_array_equal([r["calls"] for r in frames], calls[:, 0])
            else:
                values = drive.group(*args)
            np.testing.assert_allclose(
                [frames[-1][k] for k in ("mean", "early", "late", "crashes")], values[0, :4], atol=2e-12, rtol=0.0
            )
            print(key, row["body"], row["seed"], values[0, :4].round(6), flush=True)
        if done != found:
            raise ValueError("Missing live example")
        for row in presets(hidden=True):
            command("start", **row)
            frames = [command("step") for _ in range(250)]
            check_hidden(row, frames)
            print(row["body"], row["model"], row["reference"], row["seed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", default=8770, type=int)
    verify(p.parse_args().port)
