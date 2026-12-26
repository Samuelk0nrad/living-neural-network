"""Causal identification, matched command histories and native Loop pulse scoring."""

import csv
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

if find_spec("torch"):
    import torch

    from lab.continual.loop import excitation_probe as probe
    from lab.continual.loop import pulse, pulse_eval
    from lab.continual.loop.cell import Loop


@skipUnless(find_spec("torch"), "Torch training only")
class ExcitationProbe(TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(2236000)
        self.enterContext(torch.inference_mode())

    def test_equal_energy_and_paired_periods_with_and_without_reordering(self):
        # Encode complete sign vectors, so permuting each port separately would fail.
        def rows(u):
            _, b, m = u.shape
            codes = ((u > 0) * (2 ** torch.arange(m))).sum(-1)
            return codes.reshape(-1, 1 << m.bit_length(), b).sort(1).values

        for m in probe.JOINTS:
            env = probe.world(2236000 + m, m, 12, 208, stable_through=48)
            runs = {(n, mode): tapes for n, mode, tapes in probe.schedules(env.commands[:48])}
            self.assertEqual(set(runs), {(24, "native"), (24, "equal"), (48, "equal")})
            period = 1 << m.bit_length()
            for (n, mode), tapes in runs.items():
                repeat, renew = tapes["balanced"], tapes["renew"]
                torch.testing.assert_close(repeat[period:], repeat[:-period])
                torch.testing.assert_close(repeat[:period], renew[:period])
                torch.testing.assert_close(repeat.abs(), renew.abs())
                self.assertFalse(torch.equal(repeat[period:].sign(), renew[period:].sign()))
                if mode == "native":
                    self.assertTrue(torch.equal(tapes["white"], env.commands[:n]))
                    continue
                energy = tapes["white"].square().sum((0, 2))
                for key, u in tapes.items():
                    self.assertLessEqual(float(u.abs().max()), 1 + 1e-12)
                    torch.testing.assert_close(u.square().sum((0, 2)), energy)
                    if key not in ("white", "signs"):
                        torch.testing.assert_close(u.sum(0), torch.zeros_like(u[0]))
                        gram = u.transpose(0, 1).mT @ u.transpose(0, 1)
                        torch.testing.assert_close(gram, torch.eye(m) * energy[:, None, None] / m)
            matched = runs[24, "equal"]
            fixed, new = matched["fixed_order"], matched["new_order"]
            self.assertTrue(torch.equal(fixed[:period], new[:period]))
            self.assertTrue(torch.equal(fixed[period:], fixed[:-period]))
            for tape in (fixed, new):
                self.assertTrue(torch.equal(rows(tape), rows(matched["balanced"])))
            if m == 6:
                for key in probe.PATTERNS:
                    u = matched[key]
                    inputs = torch.cat((u, probe.lag(u)), -1).transpose(0, 1)
                    rank = torch.linalg.matrix_rank(inputs)
                    self.assertTrue((rank <= period).all() if key == "balanced" else (rank == 2 * m).all())
        with self.assertRaisesRegex(ValueError, "nonzero"):
            probe.equal_energy({"silent": torch.zeros(24, 2, 4)})

    def test_ridge_recovers_current_response_despite_motor_and_sensor_lags(self):
        n, b, m, s = 200, 3, 4, 6
        u = torch.randn(n, b, m, dtype=torch.float64)
        direct, delayed = torch.randn(2, b, m, s, dtype=torch.float64)
        y = torch.zeros(n + 1, b, s, dtype=torch.float64)
        previous = older = torch.zeros_like(y[0])
        for t in range(n):
            drive = torch.einsum("bm,bms->bs", u[t], direct)
            if t:
                drive += torch.einsum("bm,bms->bs", u[t - 1], delayed)
            change = drive + 0.6 * previous - 0.15 * older
            y[t + 1] = y[t] + change
            older, previous = previous, change
        fitted = probe.identify(u, y)
        self.assertLess(float((fitted - direct).norm() / direct.norm()), 0.001)
        torch.testing.assert_close(probe.identify(u, y + 100), fitted)
        torch.testing.assert_close(probe.identify(u, torch.zeros_like(y)), torch.zeros_like(fitted))
        with self.assertRaises(ValueError):
            probe.identify(u, y[1:])

    def test_forks_preserve_pending_command_and_test_only_one_axis_at_actual_endpoint(self):
        env = probe.world(2236012, 4, 4, 112, stable_through=24)
        actions = env.commands[:24].double()
        state, history = probe.replay(env, actions)
        before = tuple(x.clone() for x in state)
        self.assertTrue(torch.equal(state[3], actions[-1]))
        self.assertTrue(torch.equal(env.observe(state, 24), history[-1]))
        target = probe.truth(env, state, 24)
        for j in range(4):
            u = torch.zeros_like(actions[0])
            u[:, j] = 0.7
            high, _ = env.step(state, u, 24)
            low, _ = env.step(state, -u, 24)
            torch.testing.assert_close(target[:, j], (env.observe(high, 25) - env.observe(low, 25)) / 1.4)
        self.assertFalse(torch.equal(target, probe.truth(env, probe.start(env), 0)))
        for x, y in zip(state, before, strict=True):
            self.assertTrue(torch.equal(x, y))

    def test_policy_controls_preserve_per_port_values_and_circular_spectra(self):
        u = torch.randn(24, 5, 4, dtype=torch.float64).tanh()
        tapes = probe.permute(u, 2236020)
        self.assertTrue(torch.equal(tapes["policy"], u))
        for key, v in tapes.items():
            self.assertTrue(torch.equal(u.sort(0).values, v.sort(0).values))
            if key.endswith("shift"):
                torch.testing.assert_close(torch.fft.rfft(v, dim=0).abs(), torch.fft.rfft(u, dim=0).abs())
            if key in ("rows", "shared_shift"):
                torch.testing.assert_close(v.sum(2).sort(0).values, u.sum(2).sort(0).values)
        self.assertFalse(torch.equal(tapes["columns"], tapes["rows"]))

    def test_endpoint_cosine_counts_motors_equally_while_skill_pools_energy(self):
        y = torch.tensor([[[1.0, 0, 0], [0, 10.0, 0]], [[0, 1.0, 0], [0, 0, 1.0]]]).double()
        pred = y.clone()
        pred[0, 0] *= -1
        pred[1, 0] = 0
        order = torch.tensor([[2, 0, 1], [1, 2, 0]])
        data = probe.scores(pred, y, order)
        self.assertEqual(data["cosine"].tolist(), [0, 0.5])
        self.assertEqual(data["tip_cosine"].tolist(), [0.5, 0.5])
        row = next(probe.summarize([{"white": data}]))
        self.assertAlmostEqual(row["cosine"], 0.25)
        self.assertAlmostEqual(row["skill"], 1 - 5 / 103)

    def test_policy_contrasts_pair_fit_means_and_compare_shifts_to_each_other(self):
        def result(a, b):
            return {
                "cosine": torch.tensor([a, b], dtype=torch.float64),
                "sse": torch.ones(2),
                "strong_sse": torch.zeros(2),
                "signal": torch.ones(2),
            }

        batches = [
            {"policy": result(0, 0), "shared_shift": result(0.5, 0.5), "independent_shift": result(1, 0.5)}
            for _ in range(8)
        ]
        batches[0]["independent_shift"] = result(1, -0.5)
        row = list(probe.summarize(batches, policy=True))[-1]
        self.assertEqual((row["pairs"], row["wins"], row["lives"]), (8, 7, 16))
        self.assertEqual(row["reference"], "shared_shift")
        self.assertEqual(row["cosine_delta"], 0.1875)
        self.assertAlmostEqual(row["high"], 0.1875 + 2.365 * 0.0625)

    def test_single_motor_neural_scores_match_pulse_evaluator_for_each_pattern_and_fit(self):
        net = pulse.Packed([Loop(5, attention=True), Loop(5, attention=True)])
        lessons = (pulse.Lesson("first"), pulse.Lesson("second"))
        seed = 2236022
        env = probe.world(seed, 4, 5, 28)
        for key, u in probe.patterns(env.commands).items():
            result = probe.neural_batch(net, env, u)
            native = pulse_eval.evaluate(
                net,
                lessons,
                shapes=(pulse.Shape("arm", 10, 4),),
                seed=seed,
                batch=5,
                history=24,
                tape_steps=28,
                pattern=key,
            )
            for j, lesson in enumerate(lessons):
                skill = 1 - float(result["sse"][j].sum() / result["signal"].sum())
                self.assertAlmostEqual(skill, native["by_lesson"][lesson.name]["single"]["skill"], places=10)

    def test_archive_matches_public_checkpoints_and_all_retained_comparisons(self):
        probe.phase_retention.check(probe.RESULTS / "checkpoints.csv", probe.checkpoints())

        def table(name):
            with (probe.RESULTS / name).open() as stream:
                return list(csv.DictReader(stream))

        scheduled = table("scheduled.csv")
        for m in probe.JOINTS:
            rows = {
                r["pattern"]: r for r in scheduled if (r["joints"], r["steps"], r["energy"]) == (str(m), "24", "equal")
            }
            self.assertLess(float(rows["balanced"]["cosine"]), float(rows["white"]["cosine"]))
            self.assertGreater(float(rows["renew"]["low"]), 0)
            self.assertGreater(float(rows["new_order"]["low"]), 0)
            self.assertEqual(rows["new_order"]["reference"], "fixed_order")
        self.assertEqual(len(table("neural_by_fit.csv")), len(probe.JOINTS) * len(probe.FITS) * 2 * 3)
        for row in table("policy.csv"):
            if row["pattern"] in ("columns", "independent_shift"):
                self.assertEqual(int(row["wins"]), 8)
                self.assertEqual(int(row["pairs"]), 8)
        sources = probe.checkpoints()
        sources[0]["sha256"] = "changed"
        with patch.object(probe, "checkpoints", return_value=sources), patch.object(probe, "evaluate") as replay:
            with self.assertRaisesRegex(ValueError, "sha256"):
                probe.main([])
            replay.assert_not_called()
