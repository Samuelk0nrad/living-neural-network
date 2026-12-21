"""A change in scoring supervision must leave every movement update identical."""

import importlib.util
import unittest

import numpy as np

from lab.continual.attention import scale
from lab.continual.decisions import data, stages


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional training environment required")
class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from lab.continual.attention import accelerated
        from lab.continual.decisions import loss, pretrain

        cls.t, cls.base, cls.loss = torch, accelerated, loss
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.sample = data.block(705, 2, n=512)
        rng = np.random.default_rng(451)
        cls.plan = (
            [0] * 8,
            rng.integers(len(cls.sample[0]), size=(8, 130)),
            rng.integers(len(cls.sample[3]), size=(8, 12)),
        )
        cls.world = scale.model(7, "small-attention")
        trainer = pretrain.PhysicsTrainer(cls.world, "zero", device="cpu")
        trainer.prepare([cls.sample], cls.plan, capture=False)
        trainer.train()
        stages.physics_check(cls.world, 7, "small-attention")

    def fit(self, role):
        net = scale.model(7, "small-attention")
        for a, b in zip(net.weights, self.world.weights, strict=True):
            np.copyto(a, b)
        trainer = self.loss.Trainer(net, "pairs", device="cpu", reward_input=role)
        trainer.prepare([self.sample], self.plan, capture=False)
        return trainer

    def test_scoring_uses_absolute_readings_for_each_action_and_time(self):
        trainer = self.fit("measured")
        for batch in trainer.batches(0):
            x, u, y = batch
            m, s = u.shape[-1], y.shape[-1] - 1
            shape = (len(x), 2 * u.shape[1], s)
            # Predictions and target rewards cannot appear in the readout.
            fake = self.t.full(shape, float("nan"), requires_grad=True)
            y[..., -1] = float("nan")
            readings = self.loss.measured_readings(batch, fake)
            self.assertFalse(readings.requires_grad)
            for k in range(u.shape[1]):
                first = x[:, -1, m : m + s] + y[:, k, 0, :s]
                self.t.testing.assert_close(readings[:, 2 * k], first)
                self.t.testing.assert_close(readings[:, 2 * k + 1], first + y[:, k, 1, :s])

    def test_gradients_and_updates_separate_on_both_kinds_of_examples(self):
        t = self.t
        joint, detached, measured = (self.fit(r) for r in ("joint", "detached", "measured"))
        cut = sum(w.size for w in self.world.dynamics.weights)
        for part in (0, 1):
            values, gradients = [], []
            for fit in (joint, detached, measured):
                batch = fit.batches(0)[part]
                args = (fit.weights(), batch, fit.mode, fit.eye, fit.penalty)
                value = (
                    self.loss.menu_loss(*args, "pairs", fit.readout)
                    if part
                    else self.base.objective(*args[:4], penalty=args[-1], readout=fit.readout)
                )
                values.append(value.item())
                gradients.append(t.autograd.grad(value, fit.vector)[0])
            self.assertEqual(values[0], values[1])
            self.assertNotEqual(values[1], values[2])
            a, b, c = gradients
            self.assertTrue(t.equal(a[cut:], b[cut:]))
            self.assertFalse(t.equal(a[:cut], b[:cut]))
            self.assertTrue(t.equal(b[:cut], c[:cut]))
            self.assertFalse(t.equal(b[cut:], c[cut:]))
        self.assertEqual(joint.batch_loss(0).item(), detached.batch_loss(0).item())
        for trainer in (detached, measured):
            trainer.train()
        a, b = detached.vector, measured.vector
        self.assertTrue(t.equal(a[:cut], b[:cut]))
        self.assertFalse(t.equal(a[cut:], b[cut:]))
        with self.assertRaisesRegex(ValueError, "reward"):
            self.fit("not-a-mode")


class ScoringRecordTests(unittest.TestCase):
    def test_require_matched_parents_inputs_and_forecasts(self):
        import hashlib

        from lab.continual.decisions import additional, scoring
        from lab.tests.test_decision_stages import fake_probes, fresh, mock_stages

        p = scoring.Protocol("menus", "pairs-small-attention", False)
        base = fresh(p.original)
        staged = mock_stages(p.previous, base)
        raw = fresh(p)
        raw["runs"] = [r for r in raw["runs"] if r["case"] in scoring.ROLES]
        template = {r["init"]: r for r in staged["training"] if r["role"] == "physics"}
        raw["training"] = []
        for r in raw["runs"]:
            i, role = r["init"], r["case"]
            ref = template[i]
            raw["training"].append(
                {
                    **ref,
                    "role": role,
                    "sha256": r["sha256"],
                    "time": {**ref["time"], "sha256": r["sha256"]},
                    "reward_input": role,
                    "motion": hashlib.sha256(str(i).encode()).hexdigest(),
                }
            )
        indexed = scoring.validate(raw, staged, base, p)
        for key, bad in (
            ("role", "physics"),
            ("reward_input", "measured"),
            ("parent", "e" * 64),
            ("motion", "f" * 64),
            ("schedule", "0" * 64),
        ):
            training = [{**raw["training"][0], key: bad}, *raw["training"][1:]]
            with self.subTest(key=key), self.assertRaises(ValueError):
                scoring.validate({**raw, "training": training}, staged, base, p)
        baseline = fake_probes("fresh", p.original, staged, base)
        before = fake_probes("stages", p.previous, staged, base)
        records = fake_probes("scoring", p, {"training": [*staged["training"], *raw["training"]]}, base)

        def audit():
            return scoring.observations(raw, staged, base, p, records, before, baseline)

        summary = additional.compare(indexed, p, scoring.ROLES)
        self.assertIn("Measured did not pass", scoring.report(summary, audit(), p))
        sample = records["runs"][0]["rows"][0][2][0]
        for observer, error in (("physics", "Different Physics"), ("detached", "Different movement")):
            j = p.observers.index(observer)
            sample[j][4] = 0.05
            with self.assertRaisesRegex(AssertionError, error):
                audit()
            sample[j][4] = 0
