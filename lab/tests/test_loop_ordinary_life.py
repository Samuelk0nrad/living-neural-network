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
        self.assertNotIn("both_long", (*coverage.ALL, *coverage.GPU))
        for key, value in coverage.setting("both_changes").items():
            if key not in ("case", "version"):
                self.assertEqual(value, SPEC[key])
        self.assertEqual(SPEC["ordinary_windows"], 4)
        with self.assertRaises(ValueError):
            coverage.path("both_long", 1240)


class _Fixture(TestCase):
    def setUp(self):
        import torch

        self.enterContext(torch.random.fork_rng(devices=[]))
        torch.random.default_generator.manual_seed(20261225)

    def same(self, a, b):
        import torch

        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def check_replay(self, device):
        import torch

        from lab.continual.loop.cell import Loop
        from lab.continual.loop.coverage_group import GroupWindows
        from lab.continual.loop.cuda_windows import CudaWindows

        configs = [recipe(i, steps=8) for i in (1240, 1241)]
        models = [Loop(c.width, attention=True, change=c.change).to(device) for c in configs]
        serial = [CudaWindows(deepcopy(m), c, SPEC, graph=False) for m, c in zip(models, configs, strict=True)]
        for start in (120, 128):
            # Resume on a real reporting boundary with no sampler history.
            packed = GroupWindows(models, configs, SPEC, graph=device == "cuda")
            for j in range(start, start + 8):
                references = torch.stack([runner(j) for runner in serial])
                self.same(packed(j), references)
                state = packed.entries[0]
                self.assertEqual(state is None, j % 4 == 3)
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
        import torch

        from lab.continual.loop import coverage_parallel, independent, train
        from lab.continual.loop.cell import Loop

        root = Path(self.enterContext(TemporaryDirectory()))
        opts = {"device": "cpu", "graph": False, "report": 8}
        members = []
        with redirect_stdout(StringIO()):
            for i in (1240, 1241):
                cfg = recipe(i, steps=8, updates=16)
                initial = root / f"{i}.npz"
                train.save(initial, Loop(cfg.width, attention=True, change=cfg.change), cfg, 0, [])
                member = independent.Member("both_long", i, root / str(i), cfg, initial, physical=True)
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
    def test_captured_matches_independent_controllers_across_report_boundary(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            self.check_replay("cuda")
