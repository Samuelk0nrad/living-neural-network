"""Audit the planner's two models without changing the controls.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.3.1-experiments/planner_diag.py \
        <seed> <minutes> [course] [layer options, e.g. reach_max=0.3]

Only the instrument knows which wires belong to which port. Every 25 ticks,
freeze the models as they were at the decision. Replay the requests actually
sent by the planner, including its probes and replanning, through those models.
Compare each forecast with the observation *after* the corresponding action.
Reject windows that cross a crash, a release of the loop or a change of ball.
Plan-score spreads and the approach speed use all held, airborne ticks.
"""
import sys
from ast import literal_eval

import numpy as np

from lab.brains.planner import LIMIT
from lab.brains.reflex2 import Reflex2
from lab.life import Life, Phase, Wiring, live
from lab.worlds.quad import Quad


def skill(prediction, actual):
    """Fraction of squared error saved relative to predicting no change."""
    error = np.sum((prediction - actual) ** 2)
    return 1 - error / max(np.sum(actual ** 2), 1e-12)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cosine(a, b):
    return np.sum(a * b, axis=-1) / np.maximum(norm(a) * norm(b), 1e-12)


def true_valence(distance):
    return -0.4 + 0.6 * max(0.0, 1 - distance / 12) + 0.8 * np.exp(-((distance / 0.7) ** 2))


class PlanAudit:
    """For the default planner, a single, fixed quad wiring and no cable events."""

    def __init__(self, layer, seed, course):
        self.layer, self.p = layer, layer.inner
        self.wiring = Wiring(seed, "#0")
        self.alias = {port.name: self.wiring.plug(port)[0]
                      for port in Quad(seed=seed * 1000, course=course).ports()}
        self.samples, self.spread, self.toward = [], [], []
        self.pending = self.previous = None
        self.original = self.p._imagine
        self.p._imagine = self.imagine
        assert self.p.H == 25 and self.p.value_weight == 0.0

    def close(self):
        self.p._imagine = self.original

    def imagine(self, z, d, plans, mask):
        # The planner uses these local arrays without mutating them after this call.
        self.plans = plans
        self.scores = self.original(z, d, plans, mask)
        return self.scores

    def slots(self, name):
        board = self.p.board
        return np.arange(board.sensor_size)[board.slots[self.alias[name]]]

    def plan_spreads(self, z, d, mask, beacon):
        """How much of the score spread among *candidate* plans comes from target wires?"""
        p = self.p
        select = np.array([len(n) > 1 and n[1] in beacon for n in p.val_layout.order])
        z, d = (np.repeat(x[None], p.K, axis=0) for x in (z, d))
        total, part = np.zeros(p.K), np.zeros(p.K)
        for k in range(p.H):
            d = (p._fwd(z, d, self.plans[:, k]) @ p.fwd.W.T) * mask
            z = np.clip(z + d, -LIMIT, LIMIT)
            features = p._val(z)
            total += p.gamma**k * (features @ p.val.W[0])
            part += p.gamma**k * (features @ (p.val.W[0] * select))
        if not np.allclose(total, self.scores, atol=1e-10, rtol=1e-10):
            raise AssertionError("candidate scores do not match the planner")
        return np.std(part), np.std(total - part), np.std(total)

    def start(self):
        p = self.p
        mask = p.board.mask("sensor")
        z, d, _, _ = p._recent(mask)
        beacon = self.slots("beacon")
        distance = 4 * norm(z[beacon])
        rank = None
        # Both hypothetical readings must be inside the 8 m sensor range.
        if 0.5 <= distance <= 7.5:
            near, far = z.copy(), z.copy()
            near[beacon] *= 1 - 0.5 / distance
            far[beacon] *= 1 + 0.5 / distance
            rank = ((p._val(near) - p._val(far)) @ p.val.W[0],
                    true_valence(distance - 0.5) - true_valence(distance + 0.5))
        self.pending = dict(k=0, z0=z, z=z, d=d, mask=mask, v0=self.previous[1],
                            forward=p.fwd.W.T.copy(), valence=p.val.W[0].copy(),
                            plan_spreads=self.plan_spreads(z, d, mask, beacon), rank=rank)

    def watch(self, t, w, senses, actions, v):
        p = self.p
        if self.layer.engaged and not w.down:
            ticks = (1 - p.gamma**p.H) / (1 - p.gamma)
            unit = p.temperature * ticks * np.sqrt(p.vstat[1] + 1e-2)
            self.spread.append((self.scores.std() / unit,
                                (self.scores.max() - np.median(self.scores)) / unit))
            off = w.target - w.pos
            self.toward.append(w.vel @ off / max(norm(off), 1e-9))
            if self.previous and self.previous[0] == w.target_at:
                if t % p.H == 0:
                    self.start()
                if self.pending is not None:
                    self.advance(senses, v)
            else:
                self.pending = None
            self.previous = w.target_at, v
        else:
            self.pending = self.previous = None

    def advance(self, senses, v):
        p, s = self.p, self.pending
        k = s["k"] = s["k"] + 1
        d = (p._fwd(s["z"], s["d"], p.last_u) @ s["forward"]) * s["mask"]
        if k == 1:
            # The public forecast uses the raw starting observation, with no clipping.
            if not np.allclose(p.history[-1] + d, p.board.read(p.prediction)):
                raise AssertionError("first step differs from the planner's forecast")
        s["z"], s["d"] = np.clip(s["z"] + d, -LIMIT, LIMIT), d
        if k in (1, 5, p.H):
            actual = p.board.read(self.wiring.to_brain(senses))
            actual = np.clip(actual, -LIMIT, LIMIT) * s["mask"]
            s[k] = (s["z"] - s["z0"], actual - s["z0"])
        if k == p.H:
            base = p._val(s["z0"])
            s["values"] = ((p._val(s["z"]) - base) @ s["valence"],
                           (p._val(actual) - base) @ s["valence"], v - s["v0"])
            for key in ("forward", "valence", "z", "mask", "d"):
                del s[key]
            self.samples.append(s)
            self.pending = None

    def report(self):
        data = self.samples
        print(f"  plan audit: {len(data)} complete held windows, {len(self.spread)} held airborne ticks")
        if not data:
            return
        spread, best = np.median(self.spread, axis=0)
        print(f"  plan scores: median std / temperature unit {spread:.3f}, best minus median {best:.3f}")
        print(f"  speed toward the target while held: {np.mean(self.toward):+.4f} m/s")
        parts = np.array([s["plan_spreads"] for s in data])
        print("  candidate score standard deviations, medians (beacon / other / all):",
              np.round(np.median(parts, axis=0), 5),
              f"median beacon / other ratio {np.median(parts[:,0] / np.maximum(parts[:,1], 1e-12)):.4f}")
        for k in (1, 5, self.p.H):
            predicted, actual = np.array([s[k] for s in data]).transpose(1, 0, 2)
            for name in ("gyro", "level", "flow", "beacon", "updown"):
                idx = self.slots(name)
                a, b = predicted[:, idx], actual[:, idx]
                ratio = np.median(norm(a) / np.maximum(norm(b), 1e-12))
                print(f"    ticks {k:2d} {name:7s} skill {skill(a,b):+.3f}  "
                      f"cosine {np.median(cosine(a,b)):+.3f}  size ratio {ratio:.3f}  "
                      f"actual change rms {np.sqrt(np.mean(b**2)):.6f}")
        imagined, observed, actual = np.array([s["values"] for s in data]).T
        print(f"  valence change skill: imagined senses {skill(imagined,actual):+.3f}, "
              f"observed senses {skill(observed,actual):+.3f}")
        ranks = [s["rank"] for s in data if s["rank"] is not None]
        if ranks:
            model, truth = np.array(ranks).T
            print(f"  closer minus farther, {len(ranks)} in range: model median {np.median(model):+.4f}, "
                  f"positive {100*np.mean(model>0):.2f}%, world median {np.median(truth):+.4f}")
        beacon = self.slots("beacon")
        target = np.array([s["z0"][beacon] for s in data])
        alignment = cosine(predicted[:, beacon], -target)
        print(f"  imagined beacon change after actual requests vs approach: "
              f"cosine {np.median(alignment):+.3f}, positive {100*np.mean(alignment>0):.2f}%")


if __name__ == "__main__":
    seed, minutes = int(sys.argv[1]), float(sys.argv[2])
    course = sys.argv[3] if len(sys.argv) > 3 else "open"
    opts = sys.argv[4] if len(sys.argv) > 4 else ""
    layer = Reflex2(seed, **{k: literal_eval(v) for k, _, v in
                             (o.partition("=") for o in filter(None, opts.split(",")))})
    audit = PlanAudit(layer, seed, course)
    rec = live(Life("audit", (Phase("quad", minutes, {"course": course}),)), seed, layer, watch=audit.watch)
    audit.close()
    if rec.error or rec.faults:
        raise RuntimeError(rec.error or f"{rec.faults} command faults")
    print(f"seed {seed} {course} {minutes} min")
    audit.report()
