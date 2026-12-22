"""Round 10 must issue the same actions as the frozen controller that drove the study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from lab.continual import (
    command_interval,
    control_selection,
    motion_check,
    timing_check,
)
from lab.continual.adaptation import deployment, model
from lab.continual.attention.live_check import trials
from lab.continual.context import ContextAgent
from lab.continual.trust import live_files, replication, scoring, spec
from lab.watch.experiment import MODELS, TRUST, Experiment, menu, pose


def plans():
    return trials(TRUST, live_files.SPECS, "r10-")


def drive(key, plan):
    """Run the study's direct command loop, including the unmodified controls."""
    source = live_files.load(key)
    if key in ("r10-rank", "r10-noisy"):
        # The study's repeat uses named variants of the shared relative-ranking rule.
        source = scoring.Controller(source.net, replication.Rank(key.removeprefix("r10-"), source.rule.weights))
    seed = plan["seed"]
    body = motion_check.body(plan["body"], seed)
    if plan["delay"]:
        body = timing_check.Delay(body, plan["delay"] // 20)
    if source.rule.case in ("original", "prior"):
        net = deployment.configure(source.net, source.rule.case)
        agent = ContextAgent(net, "frozen", seed)
    else:
        agent = source.make_agent(seed)
    before = np.append(body.observation, 0.0)
    agent.connect(len(before), body.motors)
    for proposal in command_interval.proposals(seed, body.motors, 4, "budget"):
        options = control_selection.transform(proposal, "radius-square")
        command = agent.choose(before, options, horizon=2)
        if isinstance(agent, scoring.Agent):
            scores = agent.rule.scores(agent.history[None], agent.last_menu[None])[0, : len(options)]
        else:
            scores = agent.forecasts(before, options, horizon=2).mean(axis=1)
        poses = []
        reward = body.step(command, ticks=4, on_tick=lambda poses=poses: poses.append(pose(body)))
        after = np.append(body.observation, reward)
        agent.observe(command, after - before, before=before)
        before = after
        yield command.tolist(), scores, reward, poses


class TrustViewerTests(TestCase):
    def test_pinned_models_use_only_immutable_installed_files(self):
        self.assertEqual((TRUST, live_files.INIT), (spec.FOLDER, 1000))
        self.assertEqual(len(live_files.SPECS), 10)
        self.assertEqual(len({MODELS[key].path for key in live_files.SPECS}), 9)
        files = {r[field] for r in live_files.SPECS.values() for field in ("file", "base_file")}
        self.assertEqual(len(files), 10)
        self.assertEqual(sum((TRUST / f).stat().st_size for f in files), 149068)
        options = menu()
        self.assertEqual(options["defaultModel"], "candidate")
        for plan in plans():
            key = plan["model"]
            row = options["models"][key]
            repeat = key in ("r10-rank", "r10-noisy")
            self.assertEqual(plan["seed"], 180000 if repeat else 170000)
            config = live_files.SPECS[key]
            self.assertEqual((config["tag"], config["init"]), ("repeat-", 1020) if repeat else ("", 1000))
            self.assertEqual(row["frozen"][0], plan["reference"])
            self.assertEqual(row["slow"], [])
            self.assertTrue(row["group"].startswith("Round 10 · Experimental "))
            self.assertEqual((row["study"], row["report"]), ("round-10", "live.md"))
            self.assertEqual((row["ticks"], row["steps"], row["sampling"]), (4, 250, "radius-square"))
            with self.assertRaises(ValueError):
                Experiment(**plan, method="slow")
            with (
                patch.object(spec, "CACHE", Path("missing")),
                patch.object(Path, "read_text", side_effect=AssertionError("Viewer used a study archive")),
            ):
                run = Experiment(**plan)
                agent = run.primary.agent
                self.assertIsInstance(agent, scoring.Agent)
                self.assertIsNot(agent.model, run.reference.agent.model)
                for w in (*agent.model.weights, *agent.rule.weights.values()):
                    self.assertFalse(w.flags.writeable)
                base = sum(w.size for w in agent.model.weights)
                extra = sum(w.size for k, w in agent.rule.weights.items() if k not in live_files.NORMALIZATION)
                self.assertEqual(base, 4073)
                self.assertEqual(row["parameters"], base + extra)
                self.assertEqual(run.start()["parameters"], base + extra)
                if repeat:
                    self.assertEqual((agent.rule.case, extra), ("relative-regret", 801))
                    self.assertEqual(run.reference.agent.rule.case, agent.rule.case)
                    for left, right in zip(agent.model.weights, run.reference.agent.model.weights, strict=True):
                        np.testing.assert_array_equal(left, right)
                    self.assertFalse(
                        np.array_equal(agent.rule.weights["readout"], run.reference.agent.rule.weights["readout"])
                    )
                json.dumps(run.step(), allow_nan=False)

    def test_missing_and_swapped_files_do_not_substitute_another_controller(self):
        exists = Path.is_file
        head = "r10-sequence-margin"
        repeat = {"r10-rank", "r10-noisy"}
        cases = (
            (MODELS[head].path, {head}),
            (MODELS["r10-original"].path, set(live_files.SPECS) - repeat),
            (TRUST / "live/original-1020.npz", repeat),
            (MODELS["r10-noisy"].path, {"r10-noisy"}),
        )
        for missing, affected in cases:
            with patch.object(Path, "is_file", lambda p, missing=missing: p != missing and exists(p)):
                available = menu()["models"]
                self.assertEqual(set(live_files.SPECS) - available.keys(), affected)
                for row in available.values():
                    self.assertTrue(affected.isdisjoint(row["frozen"]))
                with self.assertRaisesRegex(ValueError, "installed"):
                    Experiment(model="candidate", reference=min(affected))
        with TemporaryDirectory() as tmp:
            cache, target = Path(tmp) / "cache", Path(tmp) / "target"
            for init, files in live_files.FILES.items():
                root = cache if init == 1000 else cache / "repeat"
                for case in files:
                    source = (
                        model.path(root / "base", case, init)
                        if case == "original"
                        else root / str(init) / f"{case}.npz"
                    )
                    source.parent.mkdir(parents=True, exist_ok=True)
                    source.write_bytes((TRUST / "live" / f"{case}-{init}.npz").read_bytes())
            altered = cache / "1000" / "sequence-margin.npz"
            altered.write_bytes(MODELS["r10-sequence-value"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "Different Round 10 weights"):
                live_files.install(cache, target)
            self.assertFalse(target.exists())
            altered.write_bytes(MODELS[head].path.read_bytes())
            noisy = cache / "repeat/1020/noisy.npz"
            noisy.write_bytes(MODELS["r10-rank"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "noisy at fit 1020"):
                live_files.install(cache, target)
            self.assertFalse(target.exists())
            noisy.write_bytes(MODELS["r10-noisy"].path.read_bytes())
            live_files.install(cache, target)
            live_files.check(target)
            (target / "live/original-1020.npz").write_bytes(MODELS["r10-original"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "original at fit 1020"):
                live_files.load("r10-noisy", target)
            live_files.load("r10-relative-regret", target)
            (target / MODELS[head].file).write_bytes(MODELS["r10-sequence-value"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "sequence-margin"):
                live_files.load(head, target)
            (target / live_files.BASE_FILE).write_bytes(MODELS["r9-original"].path.read_bytes())
            with self.assertRaisesRegex(ValueError, "original"):
                live_files.load("r10-switch-win", target)

    def test_real_choice_and_history_survive_inspection_reversal_and_references(self):
        run = Experiment(
            model="r10-relative-direction", reference="candidate", body="rover", seed=170000, delay=60, onset=10
        )
        for i in range(129):
            row = run.step(reverse=i >= 125)["model"]
        self.assertTrue(run.primary.body.active)
        self.assertIsNone(run.primary.agent.pending)
        history = run.primary.agent.history.copy()
        self.assertEqual(history[:, 0].sum(), 16)
        np.testing.assert_allclose(history[:, 1], run.primary.scores[-16:], rtol=0, atol=1e-15)
        audit = run.inspect(129)
        self.assertEqual(audit["outcomes"][row["chosen"]][0], row["reward"])
        self.assertEqual(audit["proposals"][row["chosen"]], row["action"])
        np.testing.assert_array_equal(run.primary.agent.history, history)
        self.assertEqual(run.number, 129)
        self.assertEqual(run.step()["number"], 130)

    def test_visit_record_requires_the_scheduled_base_rule_recipe_and_timing(self):
        for key in ("r10-sequence-value", "r10-noisy"):
            with self.subTest(key=key):
                self.check_visit_record(key)

    def check_visit_record(self, key):
        plan = next(p for p in plans() if p["model"] == key)
        case = live_files.SPECS[key]["case"]
        init = live_files.SPECS[key]["init"]
        hashes = live_files.FILES[init]
        other = 1000 if init == 1020 else 1020
        row = {"body": plan["body"], "seed": plan["seed"]}
        digest = scoring.key(hashes["original"], case, hashes[case])
        run = {
            "case": case,
            "init": init,
            "sha256": digest,
            "recipe": ["original", 4, case, "radius-square"],
            "trials": [],
            "delayed": [row],
        }
        self.assertIs(live_files.expected([run], key, plan), row)
        with self.assertRaises(ValueError):
            live_files.expected([run], key, dict(plan, delay=60))
        for change in (
            {"sha256": hashes[case]},
            {"sha256": scoring.key(live_files.FILES[other]["original"], case, hashes[case])},
            {"recipe": ["original", 4, case, "uniform"]},
            {"init": init + 1},
            {"delayed": [row, row]},
            {"delayed": [dict(row, seed=plan["seed"] + 1)]},
            {"delayed": [], "trials": [row]},
        ):
            with self.assertRaises(ValueError):
                live_files.expected([{**run, **change}], key, plan)

    def test_all_live_links_match_both_independent_drivers(self):
        for plan in plans():
            with self.subTest(model=plan["model"]):
                run = Experiment(**plan)
                drivers = {side: drive(plan[side], plan) for side in ("model", "reference")}
                proposals = 0
                for _ in range(250):
                    frame = run.step()
                    proposals += frame["model"]["count"]
                    for side, driver in drivers.items():
                        row = frame[side]
                        action, scores, reward, poses = next(driver)
                        self.assertEqual(row["chosen"], int(scores.argmax()))
                        self.assertEqual(row["action"], action)
                        self.assertEqual(row["reward"], reward)
                        self.assertEqual(row["poses"], poses)
                        if plan[side] == "r10-prior":
                            # Legacy Prior applied each step separately. Batching both can change the last bits.
                            np.testing.assert_allclose(row["scores"], scores, rtol=0, atol=1e-14)
                        else:
                            self.assertEqual(row["scores"], scores.tolist())
                        agent = run.primary.agent if side == "model" else run.reference.agent
                        alpha = row["correctionFraction"]
                        self.assertTrue(0 <= alpha <= 1)
                        prior, live = agent.last_menu[row["chosen"], 1::2]
                        if plan[side].startswith("r10-relative-") or plan[side] in ("r10-rank", "r10-noisy"):
                            self.assertEqual((row["scoreKind"], row["prediction"]), ("rank", live))
                            self.assertIn("rankAdjustment", row)
                        else:
                            self.assertEqual(
                                (row["scoreKind"], row["prediction"]), ("mean", (1 - alpha) * prior + alpha * live)
                            )
                self.assertEqual(proposals, 5000)
                final = run.inspect(250)
                chosen = frame["model"]["chosen"]
                self.assertEqual(final["outcomes"][chosen][0], frame["model"]["reward"])
