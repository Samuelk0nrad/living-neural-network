"""CPU replay and provenance checks for the paired local-policy experiments."""

import hashlib
import json
from contextlib import redirect_stdout
from copy import deepcopy
from dataclasses import asdict, replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

if find_spec("torch"):
    import torch

    from lab.continual.loop import local_study as study
    from lab.continual.loop import pulse, train
    from lab.continual.loop.cell import Loop


def metadata(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


@skipUnless(find_spec("torch"), "Torch training only")
class LocalStudy(TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = study.Study(
            seed=2260137,
            lessons=(
                pulse.LESSONS[0],
                study.RETENTION[1],
                study.RETENTION[4],
                replace(study.RETENTION[-1], couple=True, power=0.2, smooth=0.4, late=0.5),
            ),
            shapes=(study.BASIC, study.LINKS),
            goal_shapes=(study.MECHANISM, study.FLIGHT),
            width=5,
            batch=3,
            steps=6,
            stride=3,
            pre=3,
            goals=3,
            horizon=2,
            tape_extra=2,
            pattern="renew",
            pre_rate=0.002,
            goal_rate=0.004,
            bound=0.2,
            clip=0.05,
        )

    def test_packed_gradients_and_updates_match_separately_trained_ordinary_loops(self):
        cfg = replace(self.cfg, goals=4)
        torch.manual_seed(cfg.seed)
        base = Loop(cfg.width, attention=True, change=40)
        net = pulse.Packed([base] * len(cfg.lessons))
        refs = [deepcopy(base) for _ in cfg.lessons]
        limit = pulse.Packed.limit

        def capture(model, maximum):
            raw.append({k.replace("_", "."): p.grad.clone() for k, p in model.named_parameters()})
            return limit(model, maximum)

        # Train through the boundary. The reference uses plain linear layers, a
        # separate AdamW per lesson and the standard single-model gradient clip.
        for physics, shapes, rate, count, offset in (
            (True, cfg.shapes, cfg.pre_rate, cfg.pre, 10_000_000),
            (False, cfg.goal_shapes, cfg.goal_rate, cfg.goals, 20_000_000),
        ):
            raw = []
            with patch.object(pulse.Packed, "limit", capture):
                records = study.phase(net, cfg, physics, graph=False, report=1)
            end_rng = torch.get_rng_state()
            self.assertEqual(len(raw), count)
            self.assertEqual([step for step, _ in records], list(range(1, count + 1)))
            for i, (lesson, ref) in enumerate(zip(cfg.lessons, refs, strict=True)):
                ref.groups = 1  # Pulse objectives expect a count even for one ordinary Loop.
                spec = pulse.LessonBatch([lesson], cfg.batch, "cpu")
                opt = torch.optim.AdamW(ref.parameters(), lr=rate, weight_decay=0)
                torch.manual_seed(cfg.seed + offset)
                for j, (_, rows) in enumerate(records):
                    with self.subTest(physics=physics, lesson=lesson.name, step=j + 1):
                        opt.zero_grad()
                        length = cfg.steps + (cfg.tape_extra if physics else 0)
                        env = pulse.generate(shapes[j % len(shapes)], cfg.batch, length, "cpu")
                        if physics:
                            loss, stats = pulse.pretrain(
                                ref,
                                env,
                                spec,
                                steps=cfg.steps,
                                horizon=cfg.horizon,
                                stride=cfg.stride,
                                pattern=cfg.pattern,
                            )
                        else:
                            loss, stats = pulse.control(ref, env, spec, steps=cfg.steps, bound=cfg.bound)
                        loss.backward()
                        for k, p in ref.named_parameters():
                            torch.testing.assert_close(raw[j][k][i], p.grad, rtol=1e-5, atol=1e-7)
                        norm = train._step(ref, opt, train._rate(rate, j, count), cfg.clip)
                        expected = torch.cat((stats[0], norm[None]))
                        torch.testing.assert_close(torch.tensor(rows[i]), expected, rtol=1e-5, atol=2e-7)
                self.assertTrue(torch.equal(torch.get_rng_state(), end_rng))
                actual = net.unpack(i)
                for key, p in ref.named_parameters():
                    got = actual.get_parameter(key)
                    if key == "read.bias":
                        # A constant shift of all attention logits cancels in softmax.
                        # Adam amplifies rounding noise in this zero-gradient coordinate.
                        torch.testing.assert_close(got[7], p[7], rtol=0, atol=2e-4)
                        got, p = got[:7], p[:7]
                    torch.testing.assert_close(got, p, rtol=1e-5, atol=5e-7)

    def test_goal_only_restart_matches_combined_run_with_fresh_rng_and_optimizer(self):
        cfg = replace(self.cfg, lessons=(study.RETENTION[4],))
        full, split = self.root / "full", self.root / "split"
        combined = study.run(cfg, full, report=2)
        initial = full / "physics-keep.npz"
        torch.rand(100)
        resumed = study.run(replace(cfg, pre=0), split, initial=initial, report=2)
        torch.testing.assert_close(resumed.state_dict(), combined.state_dict(), rtol=0, atol=0)
        loaded, saved = study.load(split, "control")
        self.assertEqual(saved, replace(cfg, pre=0))
        torch.testing.assert_close(loaded.state_dict(), combined.state_dict(), rtol=0, atol=0)
        parent = {"sha256": study.digest(initial), "seed": cfg.seed, "step": cfg.pre}
        self.assertEqual(json.loads((split / "plan.json").read_text())["parent"], parent)
        self.assertFalse((split / "physics.json").exists())
        goal = metadata(split / "control-keep.npz")
        self.assertEqual(goal["source"], parent)
        both = metadata(full / "control-keep.npz")["history"]
        self.assertEqual([row[0] for row in both], [2, 3, 5, 6])
        self.assertEqual(both[:2], metadata(initial)["history"])
        self.assertEqual(both[2:], [[step + cfg.pre, *values] for step, *values in goal["history"]])

    def test_cold_weights_and_repeated_runs_are_exact_through_save_and_load(self):
        cfg = self.cfg
        first, second = self.root / "first", self.root / "second"
        net = study.run(cfg, first, report=2)
        torch.rand(41)
        study.run(cfg, second, report=2)
        self.assertEqual(
            {p.name: p.read_bytes() for p in first.iterdir()}, {p.name: p.read_bytes() for p in second.iterdir()}
        )
        with self.assertRaises(FileExistsError):
            study.run(cfg, first)
        physics, pre_cfg = study.load(first, "physics")
        control, post_cfg = study.load(first, "control")
        self.assertEqual((pre_cfg, post_cfg), (cfg, cfg))
        torch.testing.assert_close(control.state_dict(), net.state_dict(), rtol=0, atol=0)
        torch.manual_seed(cfg.seed)
        base = Loop(cfg.width, attention=True, change=40)
        torch.testing.assert_close(physics.unpack(0).state_dict(), base.state_dict(), rtol=0, atol=0)
        self.assertFalse(torch.equal(physics.mix_weight[1], physics.mix_weight[0]))
        self.assertFalse(torch.equal(control.mix_weight[0], physics.mix_weight[0]))
        # Skipping physics entirely must leave the cold row on exactly the same goal stream.
        direct = replace(cfg, pre=0, shapes=cfg.goal_shapes, goal_shapes=())
        goals = study.run(direct, self.root / "direct", report=1)
        torch.testing.assert_close(control.unpack(0).state_dict(), goals.unpack(0).state_dict(), rtol=0, atol=0)
        # The two relative lessons first differ when goal practice starts.
        torch.testing.assert_close(physics.unpack(1).state_dict(), physics.unpack(2).state_dict(), rtol=0, atol=0)
        self.assertFalse(torch.equal(control.mix_weight[1], control.mix_weight[2]))
        plan = json.loads((first / "plan.json").read_text())
        self.assertEqual(plan["files"], {})
        expected = {}
        for stage in ("physics", "control"):
            for lesson in cfg.lessons:
                path = first / f"{stage}-{lesson.name}.npz"
                expected[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(json.loads((first / f"{stage}.json").read_text()), plan | {"files": expected})
        self.assertEqual(json.loads((first / "manifest.json").read_text()), plan | {"files": expected})

    def test_manifests_reject_changed_plan_inventories_and_substituted_models(self):
        folder = self.root / "run"
        study.run(replace(self.cfg, lessons=self.cfg.lessons[:2], pre=1, goals=1), folder)
        final = folder / "manifest.json"
        complete = final.read_bytes()
        final.unlink()
        study.load(folder, "physics")  # May be evaluated while goals are still running.
        with self.assertRaises(ValueError):
            study.load(folder, "control")
        final.write_bytes(complete)
        with self.assertRaises(ValueError):
            study.load(folder, "unknown")
        for name in ("plan", "control", "manifest"):
            path = folder / f"{name}.json"
            original = path.read_bytes()
            for field in ("study", "files"):
                with self.subTest(name=name, field=field):
                    data = json.loads(original)
                    if field == "study":
                        data["study"]["pattern"] = "hold"
                    else:
                        data["files"]["unplanned.npz"] = "0" * 64
                    study.write(path, data)
                    with self.assertRaises(ValueError):
                        study.load(folder, "control")
                    path.write_bytes(original)
        cold = folder / "control-cold.npz"
        cold.write_bytes((folder / "control-relative.npz").read_bytes())
        with self.assertRaises(ValueError):
            study.load(folder, "control")
        endpoint = folder / "control.json"
        data = json.loads(endpoint.read_text())
        data["files"][cold.name] = study.digest(cold)
        study.write(endpoint, data)
        with self.assertRaises(ValueError):
            study.load(folder, "control")

    def test_rehashed_checkpoint_must_still_match_recipe_parent_budget_and_history(self):
        cfg = replace(self.cfg, lessons=self.cfg.lessons[:1], goals=0)
        folder = self.root / "physics-only"
        study.run(cfg, folder, report=2)
        self.assertEqual(study.load(folder, "physics")[1], cfg)
        self.assertFalse((folder / "control.json").exists())
        path = folder / "physics-cold.npz"
        with np.load(path, allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files if k != "meta"}
        original = metadata(path)
        for field in ("step", "seed", "steps", "parent", "truncated", "boundary", "metric", "weight"):
            with self.subTest(field=field):
                meta = deepcopy(original)
                arrays = deepcopy(weights)
                if field == "step":
                    meta["step"] += 1
                elif field in ("steps", "seed"):
                    meta["recipe"][field] += 1
                elif field == "parent":
                    meta["source"] = {"seed": cfg.seed, "step": 1, "sha256": "0" * 64}
                elif field == "truncated":
                    meta["history"].pop()
                elif field == "boundary":
                    meta["history"][0][0] -= 1
                elif field == "metric":
                    meta["history"][-1][1] = float("nan")
                else:
                    arrays["mix.weight"][0, 0] = np.inf
                np.savez_compressed(path, **arrays, meta=json.dumps(meta))
                for name in ("physics.json", "manifest.json"):
                    manifest = folder / name
                    data = json.loads(manifest.read_text())
                    data["files"][path.name] = study.digest(path)
                    study.write(manifest, data)
                with self.assertRaises(ValueError):
                    study.load(folder, "physics")

    def test_config_round_trips_as_plain_json_or_plan_with_explicit_overrides(self):
        cfg = self.cfg
        raw = json.loads(json.dumps(asdict(cfg)))
        self.assertEqual(study.Study.from_dict(raw), cfg)
        path = self.root / "config.json"
        for data, flags, expected in (
            (raw, [], cfg),
            (
                raw,
                ["--panel", "retain", "--goal-rate", "0.001", "--tape-extra", "5"],
                replace(cfg, lessons=study.RETENTION, goal_rate=0.001, tape_extra=5),
            ),
            (
                {"study": raw, "files": {}},
                ["--pre", "0", "--shapes", "base", "base", "--goal-shapes", "arm"],
                replace(cfg, pre=0, shapes=(study.BASIC, study.BASIC), goal_shapes=(study.LINKS,)),
            ),
        ):
            study.write(path, data)
            argv = ["study", str(self.root / "out"), "--config", str(path), *flags]
            with patch("sys.argv", argv), patch.object(study, "run") as run:
                study.main()
            self.assertEqual(run.call_args.args[0], expected)
        for bad in (
            {"lessons": cfg.lessons[:1] * 2},
            {"shapes": ()},
            {"pre": 0, "goals": 0},
            {"batch": 1},
            {"stride": 7},
            {"horizon": 4},
            {"clip": float("nan")},
            {"pattern": "unknown"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replace(cfg, **bad)
