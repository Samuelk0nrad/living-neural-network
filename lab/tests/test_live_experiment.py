"""The live socket must execute the experiments, without reading their recorded paths."""

import asyncio
import json
import unittest

import numpy as np

from lab.continual.lifetime import STEPS
from lab.continual.loop import live_files as loop_files
from lab.continual.proposals import live_files as proposal_files
from lab.continual.results import FOLDER, STATIC, read
from lab.continual.trust import live_files as trust_files
from lab.transfer import TICKS
from lab.watch.experiment import (
    ADAPTATION,
    ATTENTION,
    DECISIONS,
    LOOP,
    MODELS,
    PROPOSALS,
    TRANSFER,
    TRUST,
    Experiment,
    bodies,
    menu,
)


class LiveExperimentTests(unittest.TestCase):
    def test_planning_example_uses_real_predecision_state_and_isolated_branches(self):
        from lab.continual.decision_example import current
        from lab.continual.results import compact

        d = current()
        self.assertEqual(compact(d), json.loads(STATIC.read_text())["planning_decision"])
        run = Experiment(model=d["model"], seed=d["seed"], body=d["body"], reference="parent")
        for _ in range(d["step"]):
            frame = run.step()["model"]
        self.assertEqual(frame["readings"], d["readings"])
        self.assertEqual(frame["scores"], np.sum(d["forecasts"], axis=1).tolist())
        self.assertEqual(frame["chosen"], d["chosen"])
        self.assertEqual(frame["reward"], d["observed"])
        self.assertEqual(frame["gains"], d["gains"])
        audit = run.inspect(d["step"])
        self.assertEqual(audit["outcomes"], d["alternatives"])
        self.assertEqual(audit["proposals"], d["proposals"])

    def test_decisions_match_published_candidates_and_all_gains(self):
        for model, record in (("centered", "centered-decision"), ("motion", "decision"), ("wire", "wire-decision")):
            expected = read(record)
            run = Experiment(
                model=model,
                body=expected["body"],
                seed=expected["seed"],
                method="frozen" if model == "centered" else "slow",
            )
            self.assertEqual(run.start()["parameters"], expected["parameters"])
            for i in range(expected["step"]):
                frame = run.step()
                self.assertEqual(len(frame["model"]["poses"]), TICKS)
                self.assertEqual(frame["model"]["explore"], i + 1 < expected["step"])
            chosen = expected["chosen"]
            result = frame["model"]
            self.assertEqual(result["readings"], expected["readings"])
            self.assertEqual(result["chosen"], chosen)
            self.assertEqual(result["action"], expected["proposals"][chosen])
            self.assertEqual(result["prediction"], expected["forecasts"][chosen][0])
            self.assertEqual(result["reward"], expected["observed"])
            self.assertEqual(result.get("gains"), expected.get("gains"))
            self.assertEqual(result["scores"], np.sum(expected["forecasts"], axis=1).tolist())

    def test_all_native_bodies_match_independent_centered_comparison(self):
        expected = next(
            row
            for row in read("center-check")["runs"]
            if row["init"] == 200 and row["mode"] == "motion" and row["centered"]
        )
        for trial in expected["native"]:
            if trial["seed"] != 27100:
                continue
            with self.subTest(trial["body"]):
                run = Experiment(model="centered", body=trial["body"], seed=trial["seed"])
                json.dumps(run.start(), allow_nan=False)
                for _ in range(STEPS):
                    frame = run.step()
                json.dumps(frame, allow_nan=False)
                for key, goal in (("model", trial), ("reference", trial["neutral"])):
                    for field in ("early", "mean", "crashes"):
                        self.assertEqual(frame[key][field], goal[field])
                self.assertFalse(frame["finished"])
                previous = run.primary.body
                new = run.step()
                self.assertIs(previous, run.primary.body)
                self.assertEqual(new["step"], 1)
                self.assertEqual(new["model"]["reward"], new["model"]["mean"])

    def test_joint_life_keeps_every_action_and_outcome_across_all_six_visits(self):
        trace = read("wire-life")
        run = Experiment(model="wire", method="slow", body="lab", seed=trace["seed"])
        for visit, record in enumerate(trace["visits"]):
            for i in range(STEPS):
                frame = run.step()
                if i == 0:
                    start = frame["transition"] if visit else run.start()
                    self.assertEqual(start["name"], record["name"])
                    self.assertEqual(start["sensors"], record["sensors"])
                row = frame["model"]
                self.assertEqual(row["explore"], record["exploration"][i])
                self.assertEqual(row["action"], record["commands"][i])
                self.assertEqual(row["reward"], record["rewards"][i])
                self.assertEqual(row["crashes"], record["crash_count"][i])
                self.assertAlmostEqual(row["prediction"], record["predictions"][i], places=12)
        self.assertTrue(frame["finished"])
        with self.assertRaises(ValueError):
            run.step()

    def test_rover_model_and_comparison_reproduce_every_physics_tick(self):
        trace = read("rover-life")
        run = Experiment(model="learned", method="frozen", reference="fixed", body="rovers", seed=trace["seed"])
        for visit in range(6):
            frames = [run.step() for _ in range(STEPS)]
            for key, source in (("model", "learned_frozen"), ("reference", "fixed_frozen")):
                record = trace["cases"][source][visit]
                self.assertEqual(frames[-1][key]["mean"], record["summary"]["mean"])
                poses = [p for f in frames for p in f[key]["poses"]]
                samples = [[*(np.subtract(p["pos"], p["target"])), p["heading"]] for p in poses]
                np.testing.assert_allclose(samples, record["pose"][1:], atol=5.1e-7, rtol=0)

    def test_goal_supplied_model_uses_its_own_grid_and_circuit(self):
        run = Experiment(model="switch", method="slow", body="offsets", seed=3000)
        record = next(
            life
            for r in read("switch-returns")["runs"]
            for life in r["lives"]
            if life["seed"] == 3000 and life["method"] == "slow"
        )
        for visit in record["visits"]:
            for _ in range(STEPS):
                frame = run.step()
            self.assertNotIn("prediction", frame["model"])
            self.assertEqual(frame["model"]["mean"], visit["mean"])
            self.assertEqual(frame["model"]["crashes"], visit["crashes"])

    def test_private_learners_no_comparison_interference_and_visible_intervention(self):
        a = Experiment(model="mixed", method="slow", reference="frozen")
        b = Experiment(model="mixed", method="slow", reference="random")
        other = Experiment(model="mixed", method="frozen")
        self.assertFalse(np.shares_memory(a.primary.agent.model.weights[0], a.reference.agent.model.weights[0]))
        for _ in range(12):
            x, y, z = a.step(), b.step(), other.step()
            self.assertEqual(x["model"], y["model"])
            self.assertEqual(x["reference"], z["model"])
        x, y = a.step(True), b.step()
        self.assertTrue(x["reversed"])
        self.assertEqual(x["model"]["action"], y["model"]["action"])
        self.assertNotEqual(x["model"]["poses"], y["model"]["poses"])
        self.assertTrue(a.step(False)["altered"])
        self.assertFalse(y["altered"])

    def test_inspection_is_exact_and_never_changes_the_live_learner(self):
        for body, model in [
            ("arm", "centered"),
            ("quad", "mixed"),
            ("delayed_rover", "learned"),
            ("delayed_arm", "switch"),
            ("polar", "path"),
            ("tray", "transfer"),
        ]:
            with self.subTest(body=body):
                a = Experiment(body=body, model=model, method="slow", reference="frozen")
                b = Experiment(body=body, model=model, method="slow", reference="frozen")
                plans = []
                for step in range(24):
                    f = a.step(reverse=step >= 11)
                    self.assertEqual(f, b.step(reverse=step >= 11))
                    if not f["model"]["explore"]:
                        plans.append(f)
                self.assertGreater(len(plans), 2)
                for f in (plans[0], plans[-1]):
                    audit = a.inspect(f["number"])
                    chosen = f["model"]["chosen"]
                    self.assertEqual(audit["proposals"][chosen], f["model"]["action"])
                    self.assertEqual(audit["outcomes"][chosen][0], f["model"]["reward"])
                    self.assertEqual(len(audit["outcomes"]), f["model"]["count"])
                self.assertEqual(a.step(), b.step())
                for invalid in [True, -1, 1, 1.0, 26, 10**18]:
                    with self.assertRaises(ValueError):
                        a.inspect(invalid)

    def test_audit_history_is_scoped_to_one_window_and_resumes_a_body(self):
        for body in ("arm", "lab"):
            sim = Experiment(body=body, model="immediate", seed=48000)
            for _ in range(STEPS):
                sim.step()
            for step in range(30):
                frame = sim.step(reverse=step > 3)
            with self.assertRaises(ValueError):
                sim.inspect(12)
            num = next(i for i, row in enumerate(sim.commands, 1) if row[-1] is not None)
            self.assertEqual(len(sim.inspect(num + STEPS)["outcomes"]), 25)
            self.assertEqual(frame["visit"], 1)

    def test_live_experiment_pairs_match_the_new_measured_comparisons(self):
        trial = next(
            t
            for r in read("center-path")["runs"]
            if r["init"] == 320
            for t in r["trials"]
            if t["body"] == "polar" and t["seed"] == 42000
        )
        polar = Experiment(body="polar", model="path", reference="teacher", seed=42000)
        cable = Experiment(body="tracker", model="switched", reference="steady", seed=40000)
        cable_frames = []
        for i in range(STEPS):
            paired = polar.step()
            cable_frames.append(cable.step(reverse=i >= 100))
        for key, case in (("model", "path"), ("reference", "teacher")):
            self.assertEqual(paired[key]["mean"], trial[case]["mean"])
        for key, case in (("model", "silent_reversal"), ("reference", "baseline")):
            expected = next(
                t
                for r in read("motor-switch")["runs"]
                if r["init"] == 300 and r["condition"] == case
                for t in r["trials"]
                if t["body"] == "tracker" and t["seed"] == 40000 and t["wiring"] == "midpoint"
            )
            self.assertEqual(cable_frames[-1][key]["mean"], expected["full"])
            self.assertEqual(np.mean([f[key]["reward"] for f in cable_frames[100:120]]), expected["post20"])

    def test_first_command_ranking_trial_reproduces_the_diagnostic_branches(self):
        fit = next(r for r in read("candidates")["runs"] if r["init"] == 310)
        trial = next(t for t in fit["trials"] if t["body"] == "cartpole" and t["seed"] == 41000)
        live = Experiment(model="ranking", body=trial["body"], seed=trial["seed"])
        frames = [live.step() for _ in range(STEPS)]
        self.assertEqual(frames[-1]["model"]["mean"], trial["mean"])
        for sample in trial["samples"]:
            number = sample["step"]
            actual = frames[number - 1]["model"]
            self.assertEqual(actual["chosen"], sample["chosen"])
            np.testing.assert_array_equal(np.array(actual["scores"]) / 2, sample["predicted"])
            np.testing.assert_array_equal(np.mean(live.inspect(number)["outcomes"], axis=1), sample["actual"])

    def test_study_launch_settings_resolve_to_supported_runs(self):
        studies = json.loads(STATIC.read_text())["studies"]
        seen = set()
        for key, study in studies.items():
            for panel in study["panels"]:
                params = panel.get("live")
                if not params:
                    continue
                spec = tuple(sorted(params.items()))
                if spec in seen:
                    continue
                seen.add(spec)
                with self.subTest(study=key, trial=params):
                    start = {**params}
                    self.assertIn(start.pop("stop", None), (None, 1))
                    flip = start.pop("reverseAt", None)
                    self.assertIn(flip, (None, 1, 101))
                    live = Experiment(**start)
                    self.assertEqual(live.start()["parameters"], live.primary.parameters)
                    self.assertEqual(live.step(reverse=flip == 1)["reversed"], flip == 1)
        self.assertIn(tuple(sorted({"model": "ranking", "body": "quad", "seed": 41000, "stop": 1}.items())), seen)
        self.assertIn(
            tuple(sorted({"model": "path", "body": "polar", "reference": "teacher", "seed": 42000, "stop": 1}.items())),
            seen,
        )

    def test_default_and_original_study_match_independently_recorded_visits(self):
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        self.assertEqual(options["defaultSeed"], 56000)
        self.assertEqual(MODELS["immediate"].path, MODELS["scheduled"].path)
        self.assertEqual(MODELS["immediate"].calibration, MODELS["scheduled"].calibration)
        follow = json.loads((TRANSFER / "data/planning-check.json").read_text())["runs"][0]
        primary = json.loads((TRANSFER / "data/confirmation.json").read_text())["runs"]
        original = {r["case"]: r for r in primary if r["init"] == 360}
        for name in ("polar", "tray", "rover"):
            for experiment, cases, records in (
                (
                    Experiment(body=name, model="immediate", seed=48000, reference="scheduled"),
                    ("immediate", "scheduled"),
                    follow["scores"],
                ),
                (
                    Experiment(body=name, model="transfer", reference="baseline", seed=46000),
                    ("transfer", "centered"),
                    original,
                ),
            ):
                frames = [experiment.step() for _ in range(STEPS)]
                for key, case in zip(("model", "reference"), cases, strict=True):
                    with self.subTest(body=name, case=case):
                        expected = next(
                            r for r in records[case]["trials"] if r["body"] == name and r["seed"] == experiment.seed
                        )
                        for field in ("early", "mean", "crashes"):
                            self.assertEqual(frames[-1][key][field], expected[field])
                        if case == "immediate":
                            self.assertTrue(all(f[key]["count"] == 25 and not f[key]["explore"] for f in frames))
                            chosen = frames[0][key]["chosen"]
                            self.assertEqual(experiment.inspect(1)["outcomes"][chosen][0], frames[0][key]["reward"])
                        else:
                            self.assertTrue(all(f[key]["explore"] for f in frames[:8]))

    def test_all_contracts_are_bounded_and_json_safe(self):
        routes = menu()
        json.dumps(routes, allow_nan=False)
        self.assertEqual(set(MODELS), set(routes["models"]))
        self.assertEqual(
            # A common predictor and ranker can be shared by multiple live experiments.
            {m.path for m in MODELS.values()}
            | {TRUST / cfg["base_file"] for cfg in trust_files.SPECS.values()}
            | {PROPOSALS / cfg[field] for cfg in proposal_files.SPECS.values() for field in ("base_file", "rank_file")},
            {p for folder in (FOLDER, TRANSFER) for p in folder.glob("*.npz")}
            | set(ATTENTION.rglob("*.npz"))
            | set(DECISIONS.rglob("*.npz"))
            | set(ADAPTATION.rglob("*.npz"))
            | set((TRUST / "live").glob("*.npz"))
            | {LOOP / cfg["file"] for cfg in loop_files.SPECS.values()}
            | set((PROPOSALS / "live").glob("*.npz")),
        )
        for key in MODELS:
            if key == "gpu" or MODELS[key].research_id is not None:
                # Every frozen research file also has a dedicated live replay test.
                self.assertEqual(routes["models"][key]["slow"], [])
                continue
            for world in bodies(key):
                run = Experiment(model=key, body=world, method="slow", reference="frozen")
                json.dumps(run.start(), allow_nan=False)
                frame = run.step()
                json.dumps(frame, allow_nan=False)
                self.assertEqual(frame["model"]["poses"], frame["reference"]["poses"])
        for options in (
            {"seed": True},
            {"seed": -2},
            {"seed": 2**31},
            {"model": "../../me"},
            {"reference": "frozen"},
            {"model": "switch", "body": "quad"},
            {"body": "other"},
            {"method": "train"},
            {"reference": "candidate"},
            {"model": "transfer", "reference": "transfer"},
            {"model": "centered", "reference": "centered"},
            {"model": "motion", "reference": "switch"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Experiment(**options)


class SocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_and_invalid_audits_without_a_legacy_session(self):
        from lab.watch.server import make_app

        # Drive the actual ASGI route without a network or additional HTTP client.
        inbound, outbound = asyncio.Queue(), asyncio.Queue()
        scope = {"type": "websocket", "path": "/ws/experiment", "scheme": "ws", "headers": [], "query_string": b""}
        await inbound.put({"type": "websocket.connect"})
        worker = asyncio.create_task(make_app(None)(scope, inbound.get, outbound.put))

        async def receive():
            return await asyncio.wait_for(outbound.get(), timeout=5)

        async def send(value):
            await inbound.put({"type": "websocket.receive", "text": json.dumps(value)})
            return json.loads((await receive())["text"])

        try:
            self.assertEqual((await receive())["type"], "websocket.accept")
            self.assertEqual(json.loads((await receive())["text"])["type"], "hello")
            for bad in [None, [], {"type": "start", "seed": False}, {"type": "step"}]:
                self.assertEqual((await send(bad))["type"], "error")
            self.assertEqual((await send({"type": "start"}))["type"], "ready")
            for _ in range(16):
                frame = await send({"type": "step"})
                if not frame["model"]["explore"]:
                    break
            self.assertIn("error", await send({"type": "inspect", "number": 0}))
            audit = await send({"type": "inspect", "number": frame["number"]})
            self.assertEqual(audit["outcomes"][frame["model"]["chosen"]][0], frame["model"]["reward"])
            self.assertEqual((await send({"type": "step"}))["number"], frame["number"] + 1)
        finally:
            await inbound.put({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(worker, timeout=5)
