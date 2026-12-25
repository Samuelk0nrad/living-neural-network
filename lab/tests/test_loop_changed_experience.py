"""Train only on generated worlds and compare revisions without changing motor or memory interfaces."""

import itertools
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import numpy as np

from lab.continual.loop import changing_motors as lesson
from lab.continual.loop import coverage as c
from lab.continual.loop import coverage_eval as trials


class Plan(TestCase):
    def test_six_variants_share_parent_rate_and_training_draws(self):
        plan = trials.CHANGING
        self.assertEqual(plan.learned, ("parent", "lag", *lesson.ALL))
        self.assertEqual(len(plan.learned), 8)
        self.assertEqual(plan.root, c.CHANGING)
        self.assertEqual(c.CHANGING.name, "changing")
        ids = np.concatenate([trials.starts(i, plan) for i in c.FITS])
        np.testing.assert_array_equal(ids, np.arange(1450000, 1450096))
        for previous in (trials.PLAN, trials.REFINEMENT, trials.RECOVERY, trials.BATCHING):
            old = np.concatenate([trials.starts(i, previous) for i in c.FITS])
            self.assertFalse(np.intersect1d(ids, old).size)
        for i in c.FITS:
            for case in lesson.ALL:
                self.assertEqual(c.schedule(case, i), c.schedule("lag", i))
                self.assertEqual(c.setting(case), lesson.setting(case))
                self.assertEqual(c.path(case, i).parent, c.CHANGING / "models")
        with self.assertRaises(ValueError):
            c.validate(changing=True, batching=True)


@skipUnless(find_spec("torch"), "Training environment required")
class NewExperience(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        self.cfg = replace(
            c.schedule("lag", 1240), sensors=8, motors=2, batch=192, steps=16, updates=16, stream=1_920_048
        )

    def test_matched_offsets_never_enter_a_sensor_or_a_physical_force(self):
        import torch

        from lab.continual.loop.rigs import Windows

        jobs = [Windows(None, self.cfg, c.setting(k)) for k in ("lag", "fixed_offset", "new_offset")]
        differed = []
        for j in range(4):
            rows = []
            for job in jobs:
                w, _ = job.draw(j)
                rows.append(w)
                if job == jobs[0]:
                    rng = torch.get_rng_state()
                else:
                    self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            raw, fixed, new = rows
            self.assertIsNone(raw.reward_offset)
            if j == 0:
                initial = fixed.reward_offset.clone()
                active = initial.abs().sum(1) > 0
                self.assertGreater(int(active.sum()), 40)
                self.assertGreater(int((~active).sum()), 30)
            self.assertTrue(torch.equal(fixed.reward_offset, initial))
            self.assertTrue((new.reward_offset.abs() <= 0.25 * new.region).all())
            self.assertTrue((new.reward_offset[~active] == 0).all())
            differed.append((new.reward_offset != initial).any(1))
            for k, ref in vars(raw).items():
                if torch.is_tensor(ref):
                    for w in rows[1:]:
                        self.assertTrue(torch.equal(ref, getattr(w, k)), k)
            state = raw.start()
            for t in (0, 1, 2):
                snapshots = []
                for env in rows:
                    self.assertTrue(torch.equal(raw.observe(state, t), env.observe(state, t)))
                    snapshots.append(env.step(state, raw.commands[t], t))
                state, base = snapshots[0]
                for x, r in snapshots[1:]:
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(state, x, strict=True)))
                    self.assertTrue(torch.equal(r[~active], base[~active]))
                    self.assertFalse(torch.equal(r, base))
                self.assertTrue(torch.equal(snapshots[1][1][~differed[-1]], snapshots[2][1][~differed[-1]]))
        self.assertFalse(differed[0].any())
        self.assertTrue(torch.equal(differed[-1], active))
        for a, b in itertools.pairwise(differed):
            self.assertFalse((a & ~b).any())
            self.assertTrue((b & ~a).any())

    def test_full_draws_and_quiet_window_only_in_its_own_layout(self):
        import torch

        from lab.continual.loop.rigs import Windows

        base = Windows(None, self.cfg, c.setting("lag"))
        jobs = {k: Windows(None, self.cfg, c.setting(k)) for k in c.CHANGES}
        for j in range(16):
            ref, _ = base.draw(j)
            rng = torch.get_rng_state()
            for k, job in jobs.items():
                env, _ = job.draw(j)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(job.step_cfg.auxiliary, 0 if k == "quiet" and j % 8 < 4 else self.cfg.auxiliary)
                self.assertEqual(job.cfg, self.cfg)
                for name, v in vars(ref).items():
                    if name in ("change", "consequence") and k in ("flips", "both_changes"):
                        continue
                    if name == "flip" and k in ("rewire", "both_changes") and j % 4:
                        continue
                    if torch.is_tensor(v):
                        self.assertTrue(torch.equal(v, getattr(env, name)), (j, k, name))
                if j % 8 >= 4 and k in ("flips", "both_changes"):
                    extra = env.change != ref.change
                    self.assertTrue(extra.any())
                    self.assertTrue((env.consequence[extra[:, 0]] == 0).all())
                    self.assertTrue((ref.change[extra] < 0).all())
                if j % 8 < 4 and j % 4 and k in ("rewire", "both_changes"):
                    self.assertFalse(torch.equal(ref.flip, env.flip))
            if j % 8 < 4:
                self.assertTrue(torch.equal(jobs["rewire"].rig.flip, jobs["both_changes"].rig.flip))

    def test_same_weights_after_interrupt_and_no_extra_outputs(self):
        from lab.continual.loop import train

        cfg = replace(self.cfg, batch=3, steps=8)
        with TemporaryDirectory() as tmp:
            for k in ("both_changes", "quiet", "new_offset"):
                target = Path(tmp) / k
                opts = {
                    "device": "cpu",
                    "graph": False,
                    "initial": c.path("parent", 1240),
                    "coverage": c.setting(k),
                    "report": 8,
                    "resume": True,
                    "record_clipping": True,
                }
                train.fit(cfg, target / "whole", **opts)
                train.fit(cfg, target / "interrupted", stop=8, **opts)
                train.fit(cfg, target / "interrupted", **opts)
                one = target / "whole/step-16.npz"
                two = target / "interrupted/step-16.npz"
                self.assertEqual(one.read_bytes(), two.read_bytes())
                with np.load(one, allow_pickle=False) as f:
                    self.assertEqual(set(f.files), {"mix.weight", "mix.bias", "read.weight", "read.bias", "meta"})
