"""Check physical continuity, packet boundaries and independent optimizer steps."""

import os
from contextlib import redirect_stdout
from copy import copy, deepcopy
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from lab.continual.loop import coverage

TORCH = find_spec("torch") is not None
CUDA = os.environ.get("LAB_CUDA_WINDOWS_TESTS") == "1"
SPEC = coverage.setting("both_long")


def recipe(i=1240, **changes):
    base = replace(
        coverage.schedule("both_changes", i),
        width=8,
        batch=16,
        updates=136,
        layouts=",".join(["8x2"] * 4 + ["5x1"] * 4),
    )
    return replace(base, **changes)


class Treatment(TestCase):
    def test_pilot_stays_out_of_the_short_panels(self):
        self.assertEqual(coverage.PILOT, ("both_long", "both_one", "both_long_one"))
        for case in coverage.PILOT:
            self.assertNotIn(case, (*coverage.ALL, *coverage.GPU))
            with self.assertRaises(ValueError):
                coverage.path(case, 1240)
        for key, value in coverage.setting("both_changes").items():
            if key not in ("case", "version"):
                self.assertEqual(value, SPEC[key])
        self.assertEqual(SPEC["ordinary_windows"], 4)
        self.assertNotIn("scope_seed", SPEC)
        for case in ("both_one", "both_long_one"):
            spec = coverage.setting(case)
            self.assertEqual(spec["case"], case)
            self.assertEqual(spec["scope_seed"], 923_000_000)
            self.assertEqual(spec["all_motors_probability"], 0.5)
            self.assertEqual("ordinary_windows" in spec, case == "both_long_one")


class _Fixture(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(20261225)

    def same(self, a, b):
        import torch

        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def check_replay(self, device, case="both_long"):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.coverage_group import GroupWindows
        from lab.continual.loop.cuda_windows import CudaWindows

        spec = coverage.setting(case)
        configs = [recipe(i, steps=8, layouts=",".join(["8x2"] * 4 + ["4x2"] * 4)) for i in (1240, 1241)]
        models = [Loop(c.width, attention=True, change=c.change).to(device) for c in configs]
        serial = [CudaWindows(deepcopy(m), c, spec, graph=False) for m, c in zip(models, configs, strict=True)]
        for start in (120, 128):
            # Resume on a real reporting boundary with no sampler history.
            packed = GroupWindows(models, configs, spec, graph=device == "cuda")
            for j in range(start, start + 8):
                references = torch.stack([runner(j) for runner in serial])
                self.same(packed(j), references)
                state = packed.entries[0]
                self.assertEqual(state is None, j % 4 == 3 or (j % 8 >= 4 and "ordinary_windows" not in spec))
                for lane, (model, reference) in enumerate(zip(models, serial, strict=True)):
                    if state is not None:
                        ref = reference.entries[0]
                        for x, y in zip((*state.world, *state[1:]), (*ref.world, *ref[1:]), strict=True):
                            self.assertFalse(x.requires_grad)
                            self.same(x.chunk(2)[lane], y)
                    for x, y in zip(model.parameters(), reference.net.parameters(), strict=True):
                        self.same(x.grad, y.grad)
                        with torch.no_grad():
                            x.add_(x.grad, alpha=-0.001)
                            y.add_(y.grad, alpha=-0.001)
        self.assertEqual(packed.entries, [None, None])


@skipUnless(TORCH, "Training environment required")
class MixedReversals(_Fixture):
    def scope(self, cfg, j):
        import torch

        seed = 923_000_000 + 100_000 * (cfg.stream - 1_290_000) + j
        g = torch.Generator(device="cpu").manual_seed(seed)
        full = torch.rand(cfg.batch, 1, generator=g) < 0.5
        wire = torch.randint(cfg.motors, (cfg.batch, 1), generator=g)
        return full | (wire == torch.arange(cfg.motors))

    def test_rig_events_keep_rate_and_queue_while_their_scope_varies(self):
        import torch

        from lab.continual.loop.rigs import Windows

        cfg = recipe(1241, sensors=8, motors=2, batch=256)
        base = Windows(None, cfg, SPEC)
        altered = Windows(None, cfg, coverage.setting("both_long_one"))
        old = prior = None
        for j in range(4):
            ordinary, _ = base.draw(j)
            rng = torch.get_rng_state()
            candidate, _ = altered.draw(j)
            self.same(torch.get_rng_state(), rng)
            for name, value in vars(ordinary).items():
                if torch.is_tensor(value) and name != "flip":
                    self.same(getattr(candidate, name), value)
            if j == 0:
                self.same(candidate.flip, ordinary.flip)
            else:
                event = (ordinary.flip != old).any(1, keepdim=True)
                changed = event & self.scope(cfg, j)
                self.same(candidate.flip != prior, changed)
                self.assertEqual(set(changed.sum(1).tolist()), {0, 1, 2})
                current = copy(candidate)
                current.lag = torch.full_like(current.lag, 4)
                ref = copy(current)
                ref.flip = prior
                queued, issued = current.commands[:2]
                start = current.start()[:-1]
                expected = ref.step((*start, torch.where(changed, -queued, queued)), issued, 0)
                self.same(current.step((*start, queued), issued, 0), expected)
            old, prior = ordinary.flip.clone(), candidate.flip.clone()

    def test_three_motors_preserve_native_impulses_extra_events_and_prior_wiring(self):
        import torch

        from lab.continual.loop.rigs import Windows

        cfg = recipe(1241, sensors=6, motors=3, batch=256, layouts=",".join(["8x2"] * 4 + ["6x3"] * 4))
        for case, control in (("both_one", "both_changes"), ("both_long_one", "both_long")):
            base = Windows(None, cfg, coverage.setting(control))
            altered = Windows(None, cfg, coverage.setting(case))
            prior = None
            for j in range(4, 8):
                original, _ = base.draw(j)
                rng = torch.get_rng_state()
                env, _ = altered.draw(j)
                self.same(torch.get_rng_state(), rng)
                for name, value in vars(original).items():
                    if torch.is_tensor(value) and name != "axes":
                        self.same(getattr(env, name), value)
                mask = self.scope(cfg, j)
                self.same(env.reversal_mask, mask)
                if j == 4 or case == "both_one":
                    self.same(env.axes, original.axes)
                else:
                    flips = (prior.change >= 0) & self.scope(cfg, j - 1)
                    self.same(env.axes, torch.where(flips[:, None, :], -prior.axes, prior.axes))
                impulse = original.consequence.ne(0).any(1)
                for rows in (impulse, ~impulse):
                    observed = mask[rows & (original.change[:, 0] >= 0)]
                    self.assertEqual(set(observed.sum(1).tolist()), {1, 3})
                state = env.start()
                queued, issued = env.commands[:2]
                state = (*state[:3], queued, *state[4:])
                for t in (0, 25, cfg.steps - 1):
                    # Reference flips every wire. Compensate only wires unaffected
                    # by this event, leaving the original impulse untouched.
                    active = (original.change >= 0) & (original.change <= t)
                    ref = copy(env)
                    ref.reversal_mask = None
                    ref.axes = torch.where((active & ~mask)[:, None, :], -env.axes, env.axes)
                    self.same(env.step(state, issued, t), ref.step(state, issued, t))
                prior = env

    def test_one_motor_has_identical_dynamics(self):
        from lab.continual.loop.rigs import Windows

        cfg = recipe(sensors=5, motors=1)
        base = Windows(None, cfg, SPEC)
        mixed = Windows(None, cfg, coverage.setting("both_long_one"))
        for j in range(4, 8):
            old, _ = base.draw(j)
            new, _ = mixed.draw(j)
            self.assertTrue(new.reversal_mask.all())
            self.same(new.axes, old.axes)
            self.same(new.step(new.start(), new.commands[0], 63), old.step(old.start(), old.commands[0], 63))

    def test_packed_matches_independent_controllers(self):
        for case in ("both_one", "both_long_one"):
            self.check_replay("cpu", case)


@skipUnless(TORCH, "Training environment required")
class OrdinaryLives(_Fixture):
    def test_real_draws_keep_physics_and_fresh_interior_events(self):
        import torch

        from lab.continual.loop.rigs import Windows

        cfg = recipe(batch=128, sensors=5, motors=1)
        long = Windows(None, cfg, SPEC)
        short = Windows(None, cfg, coverage.setting("both_changes"))
        changes = []
        prior = None
        for j in range(4, 8):
            baseline, _ = short.draw(j)
            price = torch.rand_like(baseline.elapsed)
            draws = torch.rand(cfg.steps // 2, cfg.batch, 2)
            host = torch.get_rng_state()
            env, _ = long.draw(j)
            self.same(torch.get_rng_state(), host)
            self.same(env.draws, draws)
            for name in ("noise", "commands", "change", "consequence", "occlusion", "length", "target"):
                self.same(getattr(env, name), getattr(baseline, name))
            if prior is None:
                self.same(env.price, price)
                for name, value in vars(baseline).items():
                    if torch.is_tensor(value) and name != "price":
                        self.same(getattr(env, name), value)
            else:
                for name in ("sign", "view", "gain", "turn", "response", "delay", "price", "near", "eligible"):
                    self.same(getattr(env, name), getattr(prior, name))
                self.same(env.axes, torch.where((prior.change >= 0)[:, :, None], -prior.axes, prior.axes))
                self.assertTrue((prior.change >= 0).any())
                self.same(env.utility[0], prior.utility[-1])
                self.assertTrue(((env.switched < 0) | ~env.near).all())
                self.assertFalse(env.drift[env.near[:, 0]].any())
            mask = (env.utility[1:] != env.utility[:-1]).any(2)
            self.same(mask.sum(0), env.eligible[:, 0].long())
            self.assertFalse(env.utility[:, ~env.eligible[:, 0]].any())
            times = mask.nonzero()[:, 0] + 1
            self.assertTrue(((16 <= times) & (times <= 43)).all())
            self.assertGreater(len(times.unique()), 10)
            changes.append(times)
            prior = env
        self.assertFalse(torch.equal(changes[0], changes[1]))
        new, _ = long.draw(12)
        self.assertFalse(torch.equal(new.price, prior.price))
        self.assertFalse(torch.equal(new.eligible, prior.eligible))
        self.assertFalse(torch.equal(new.axes, prior.axes))

    def test_sign_survives_the_boundary_and_acts_on_the_queued_command(self):
        import torch

        from lab.continual.loop.rigs import Windows

        cfg = recipe(sensors=5, motors=1)
        sampler = Windows(None, cfg, SPEC)
        first, _ = sampler.draw(4)
        first.delay.fill_(0.5)  # One full 40 ms interval.
        first.change.fill_(cfg.steps - 1)
        second, _ = sampler.draw(5)
        reference = copy(second)
        reference.axes = first.axes
        state = second.start()
        queued, command = first.commands[-1], second.commands[0]
        carried = (*state[:3], queued, *state[4:])
        opposite = (*state[:3], -queued, *state[4:])
        actual = second.step(carried, command, 0)
        self.same(actual, reference.step(opposite, command, 0))
        self.same(actual[0][3], command)
        self.assertFalse(torch.equal(actual[0][2], reference.step(carried, command, 0)[0][2]))

    def test_drift_uses_carried_target_and_does_not_mutate_tape(self):
        import torch

        from lab.continual.loop import online
        from lab.continual.loop.cell import Loop
        from lab.continual.loop.rigs import Windows

        cfg = recipe(batch=2, sensors=5, motors=1)
        net = Loop(cfg.width, attention=True)
        env, _ = Windows(net, cfg, SPEC).draw(4)
        env.drift.fill_(0.01)
        entry = online.begin(net, env)
        goal = torch.tensor([[1.5, 0.0], [-1.5, 1.4]])
        entry = entry._replace(world=(*entry.world[:4], goal, entry.world[5]))
        current = env.following(entry)
        self.same(current.goal, goal)
        self.same(current.drift, torch.tensor([[-0.01, 0.01], [0.01, -0.01]]))
        self.same(env.drift, torch.full_like(env.drift, 0.01))

    def test_detached_history_and_first_new_sensor_packet_match_eager_training(self):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.cuda_windows import CudaWindows
        from lab.continual.loop.rigs import Windows

        for availability in (0.0, 1.0):
            cfg = recipe(sensors=5, motors=1, availability=availability)
            net = Loop(cfg.width, attention=True, change=cfg.change)
            with torch.no_grad():
                net.read.bias[4] = 50  # Force requests. Delivery remains controlled by the sensor tape.
            eager = CudaWindows(deepcopy(net), cfg, SPEC, graph=False)
            reference = Windows(net, cfg, SPEC)
            packets = []

            def first(_module, args, packets=packets):
                if not packets:
                    packets.append(tuple(x.detach() for x in args))

            with net.register_forward_pre_hook(first):
                for j in range(4, 8):
                    packets.clear()
                    entry = reference.entry
                    stats = reference(j)
                    env = reference.ordinary
                    if entry is not None:
                        x = env.observe(entry.world, 0)
                        self.same(entry.world[3], entry.u)
                        self.same(entry.dt, torch.full_like(entry.dt, 1.0 - 0.5 * availability))
                        expected = (
                            entry.h,
                            x,
                            x - entry.previous,
                            entry.r,
                            entry.r - entry.last,
                            entry.u,
                            env.noise[0],
                            entry.dt,
                            env.price,
                        )
                        self.same(packets[0], expected)
                        self.assertFalse(any(t.requires_grad for t in (*entry.world, *entry[1:])))
                    self.same(eager(j), stats)
                    self.same(eager.entries[0], reference.entry)
                    for a, b in zip(eager.net.parameters(), net.parameters(), strict=True):
                        self.same(a.grad, b.grad)
            self.assertIsNone(reference.entry)

    def test_reject_ordinary_layout_switch_or_missing_window(self):
        from lab.continual.loop.rigs import Windows

        with self.assertRaises(ValueError):
            Windows(None, coverage.schedule("both_changes", 1240), SPEC)
        sampler = Windows(None, recipe(sensors=5, motors=1), SPEC)
        with self.assertRaises(ValueError):
            sampler.draw(5)
        sampler.draw(4)
        with self.assertRaises(ValueError):
            sampler.draw(6)

    def test_packed_matches_independent_controllers_across_report_boundary(self):
        self.check_replay("cpu")

    def test_partial_checkpoint_resumes_identically_with_independent_optimizers(self):
        for case in ("both_long", "both_long_one"):
            self.check_restart(case)

    def check_restart(self, case):
        import torch

        from lab.continual.loop import coverage_parallel, independent, train
        from lab.continual.loop.cell import Loop

        root = Path(self.enterContext(TemporaryDirectory()))
        opts = {"device": "cpu", "graph": False, "report": 8}
        members = []
        with redirect_stdout(StringIO()):
            for i in (1240, 1241):
                cfg = recipe(i, steps=8, updates=16, layouts=",".join(["8x2"] * 4 + ["4x2"] * 4))
                initial = root / f"{i}.npz"
                train.save(initial, Loop(cfg.width, attention=True, change=cfg.change), cfg, 0, [])
                member = independent.Member(case, i, root / str(i), cfg, initial, physical=True)
                args = {**opts, **member.options(), "initial": initial, "resume": True, "record_clipping": True}
                train.fit(cfg, member.folder / "reference", **args)
                if not members:
                    train.fit(cfg, member.folder, stop=8, **args)
                members.append(member)
            coverage_parallel.together(members, stop=16, **opts)
        for member in members:
            ref = member.folder / "reference"
            for step in (8, 16):
                file = f"step-{step}.npz"
                self.assertEqual((member.folder / file).read_bytes(), (ref / file).read_bytes())
            expected = torch.load(ref / "progress.pt", weights_only=True)["optimizer"]
            actual = torch.load(member.folder / "progress.pt", weights_only=True)["optimizer"]
            self.same(actual["state"], expected["state"])
            self.assertEqual(actual["param_groups"], expected["param_groups"])


@skipUnless(TORCH and CUDA, "Opt in with LAB_CUDA_WINDOWS_TESTS=1 on a CUDA host")
class DeviceReplay(_Fixture):
    def setUp(self):
        super().setUp()
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.enterContext(torch.random.fork_rng(devices=[torch.cuda.current_device()]))

    def test_captured_matches_independent_controllers_across_report_boundary(self):
        self.check_replay("cuda")

    def test_mixed_reversals(self):
        for case in ("both_one", "both_long_one"):
            self.check_replay("cuda", case)
