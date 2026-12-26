"""On-policy updates remain separate from supervised replay of old visits."""

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

TORCH = find_spec("torch") is not None
if TORCH:
    import torch

    from lab.continual.loop import (
        local_study,
        practice_replay,
        pulse,
        screen_archive,
        train,
    )
    from lab.continual.loop.cell import Loop


@unittest.skipUnless(TORCH, "Optional training tools")
class PracticeReplay(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(941)
        self.old = Loop(8, attention=1, change=40)
        self.new = Loop(8, attention=1, change=40)
        self.snapshots = pulse.Packed([self.old, self.new]).eval().requires_grad_(False)
        self.cfg = local_study.Study(
            84,
            width=8,
            batch=4,
            steps=8,
            pre=0,
            goals=4,
            replay_count=8,
            shapes=(pulse.Shape("arm", 9, 3),),
            windows=(2,),
            lessons=(
                pulse.Lesson("plain"),
                pulse.Lesson("both", replay=2),
                pulse.Lesson("uniform", replay=2, replay_source="either"),
            ),
        )

    def test_choice_is_per_trajectory_with_a_balanced_tie_break(self):
        data = practice_replay.Examples(
            torch.zeros(2, 4, 2, 1), torch.tensor([[0.2, 0.4, 0.2, 0.3], [0.2, 0.2, 0.4, 0.3]])
        )
        self.assertEqual(data.sources("better").tolist(), [0, 0, 1, 1])
        self.assertEqual(data.sources("either").tolist(), [0, 1, 0, 1])
        self.assertEqual(data.sources("recent").tolist(), [1, 1, 1, 1])
        self.assertEqual(data.sources("older").tolist(), [0, 0, 0, 0])
        with self.assertRaises(ValueError):
            data.sources("typical")

    def test_matched_source_counts_and_pooled_winner(self):
        data = practice_replay.Examples(
            torch.zeros(2, 8, 2, 1), torch.tensor([[2, 1, 8, 3, 0, 0, 0, 3], [3, 0, 2, 1, 1, 1, 1, 3]])
        )
        self.assertEqual(data.sources("better").tolist(), [1, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(data.sources("shifted", 4).tolist(), [0, 1, 0, 0, 1, 1, 1, 1])
        self.assertEqual(data.sources("pooled").tolist(), [0] * 8)
        self.assertEqual(replace(data, returns=data.returns.flip(0)).sources("pooled").tolist(), [1] * 8)
        self.assertEqual(replace(data, returns=data.returns * 0).sources("pooled").tolist(), [0, 1] * 4)
        for size in (None, 1, 5, True):
            with self.assertRaises(ValueError):
                data.sources("shifted", size)

    def test_recorded_history_matches_each_command_and_has_no_gradient(self):
        for shape in (
            self.cfg.shapes[0],
            pulse.Shape("flight", 8, 2),
            pulse.Shape("cold", 12, 4),
            pulse.Shape("cold", 38, 4),
        ):
            with self.subTest(shape=shape):
                data, receipt = practice_replay.examples(self.snapshots, shape, 8, 16, 251)
                again, compare = practice_replay.examples(self.snapshots, shape, 8, 16, 251)
                self.assertEqual(receipt, compare)
                self.assertTrue(torch.equal(again.tape, data.tape))
                self.assertFalse(data.tape.requires_grad)
                s, m = shape.sensors, shape.motors
                self.assertTrue(torch.equal(data.tape[0, :, 0, :s], data.tape[1, :, 0, :s]))
                self.assertTrue(
                    torch.equal(data.tape[:, :, 1:, 2 * s + 2 : 2 * s + 2 + m], data.tape[:, :, :-1, -1 - m : -1])
                )
                cfg = replace(
                    self.cfg,
                    lessons=(
                        pulse.Lesson("then", replay=1, replay_source="older"),
                        pulse.Lesson("now", replay=1, replay_source="recent"),
                    ),
                )
                replay = practice_replay.Replay(self.snapshots, cfg, shape, 2, data)
                for _ in range(4):
                    self.assertLess(float(replay.loss(self.snapshots)), 1e-12)
                replay.reset()
                self.assertEqual(replay.cursor.item(), 0)
                self.assertLess(float(replay.loss(self.snapshots)), 1e-12)

    def test_replay_does_not_change_control_or_sampling(self):
        cfg = self.cfg
        shape = cfg.shapes[0]
        data, _ = practice_replay.examples(self.snapshots, shape, cfg.replay_count, 16, 1001)
        models = pulse.Packed([self.new] * 3)
        baseline = deepcopy(models)
        without = replace(cfg, replay_count=0, lessons=tuple(replace(x, replay=0) for x in cfg.lessons))
        local_study.phase(baseline, without, False, False, 4)
        after = torch.random.get_rng_state()
        local_study.phase(models, cfg, False, False, 4, histories={(shape, 2): data})
        self.assertTrue(torch.equal(torch.random.get_rng_state(), after))
        for a, b in zip(models.parameters(), baseline.parameters(), strict=True):
            torch.testing.assert_close(a[0], b[0], atol=0, rtol=0)
        self.assertFalse(torch.equal(models.mix_weight[2], baseline.mix_weight[2]))
        self.assertIsNone(self.snapshots.mix_weight.grad)

    def test_replay_plan_and_receipts(self):
        cfg = replace(self.cfg, factored=True)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            a, b = root / "old.npz", root / "new.npz"
            train.save(a, self.old, cfg.recipe(), 0, [])
            train.save(b, self.new, cfg.recipe(), 0, [])
            with self.assertRaises(ValueError):
                local_study.run(cfg, root / "bad", initial=b)
            with self.assertRaises(ValueError):
                local_study.run(cfg, root / "same", initial=b, previous=b)
            local_study.run(cfg, root / "trial", initial=b, previous=a)
            manifest = json.loads((root / "trial/manifest.json").read_text())
            screen_archive._study(manifest)
            self.assertEqual(manifest["replay"]["previous"]["sha256"], local_study.digest(a))
            self.assertEqual(manifest["parent"]["sha256"], local_study.digest(b))
            self.assertNotIn(str(root), str(manifest))
            original = manifest["replay"]["records"][0]
            self.assertEqual(len(original["returns"][0]), cfg.replay_count)
            for updates in (
                {"steps": original["steps"] + 1},
                {"older": 8, "ties": 8},
                {"returns": original["returns"][::-1]},
                {"tape_sha256": "0" * 64},
            ):
                manifest["replay"]["records"][0] = original | updates
                with self.assertRaisesRegex(ValueError, "replay record"):
                    screen_archive._study(manifest)
            manifest["replay"]["records"][0] = original
            manifest["replay"]["records"][0]["steps"] += 1
            with self.assertRaisesRegex(ValueError, "replay record"):
                screen_archive._study(manifest)
            net = local_study.load(root / "trial", "control")
            self.assertIsNotNone(net)

    def test_fail_closed(self):
        for kw in (
            {"replay_count": 0},
            {"replay_count": -1},
            {"replay_count": 7},
            {"replay_count": True},
            {"pre": 1},
            {"goals": 3},
            {"restart_windows": True},
        ):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                replace(self.cfg, **kw)
        for kw in ({"replay": -1}, {"replay": True}, {"replay": float("inf")}, {"replay_source": "none"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                pulse.Lesson("bad", **kw)
