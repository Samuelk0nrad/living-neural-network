import numpy as np
from lab.brains.planner import Planner, RLS
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

class RidgeRLS(RLS):
    """RLS with exact rank-1 stochastic ridge prior (Bayesian forgetting toward N(0, p0 I))."""
    def __init__(self, lam, p0, prior_rate=None):
        super().__init__(lam, p0)
        self.prior_rate = prior_rate  # alpha per feature per sweep; defaults to (1 - lam) / p0 * n
        self.cursor = 0

    def update(self, f, y, cols, outs):
        err = super().update(f, y, cols, outs)
        # Exact rank-1 virtual observation (sqrt(alpha) * e_r, 0) on rotating active column r
        # Wait: to balance Lambda <- lam * Lambda on every tick, over len(cols) ticks Lambda loses
        # (1 - lam) * len(cols) * (1/p0) per coordinate, so alpha = (1 - lam) * len(cols) / p0
        n = len(cols)
        if n > 0:
            r_local = self.cursor % n
            self.cursor += 1
            r = cols[r_local]
            P = self.P[np.ix_(cols, cols)]
            alpha = self.prior_rate if self.prior_rate is not None else (1.0 - self.lam) * n / self.p0
            # Sherman-Morrison update for f_virt = sqrt(alpha) * e_{r_local}, y_virt = 0
            p_col = P[:, r_local]
            denom = 1.0 + alpha * p_col[r_local]
            k = (alpha / denom) * p_col  # note: sqrt(alpha) * (sqrt(alpha)*p_col) / denom
            self.W[np.ix_(outs, cols)] -= np.outer(self.W[outs, r], k)
            P = P - np.outer(k, p_col)
            self.P[np.ix_(cols, cols)] = 0.5 * (P + P.T)
        return err

class RidgePlanner(Planner):
    def __init__(self, seed=0, val_p0=1.0, val_lam=0.9995, fwd_lam=0.999, clip_v=False, **kw):
        super().__init__(seed=seed, lam=fwd_lam, lam_valence=val_lam, **kw)
        self.fwd = RidgeRLS(fwd_lam, self.fwd.p0)
        self.val = RidgeRLS(val_lam, val_p0)
        self.clip_v = clip_v

    def _imagine(self, z, d, plans, zmask):
        K = len(plans)
        z = np.repeat(z[None], K, axis=0)
        d = np.repeat(d[None], K, axis=0)
        Wf, wv = self.fwd.W.T, self.val.W[0]
        score = np.zeros(K)
        for k in range(self.H):
            d = (self._fwd(z, d, plans[:, k]) @ Wf) * zmask
            z = np.clip(z + d, -5.0, 5.0)
            v = self._val(z) @ wv
            if self.clip_v:
                v = np.clip(v, -1.2, 1.2)
            score += self.gamma**k * v
        return score

# Test on arm (scale=0.5 = 10 min, seed 0) and plug_motor (full 20 min, seed 1!)
for name, life, seed in [
    ("arm_10m_s0", LIVES["arm"].scaled(0.5), 0),
    ("plug_motor_s1", LIVES["plug_motor"], 1),
]:
    refs = {pol: segment_means(live(life, seed, policy=pol)) for pol in ("expert", "random", "still")}
    for label, cls, kw in [
        ("base_planner", Planner, dict(seed=seed)),
        ("ridge_rls_clipv", RidgePlanner, dict(seed=seed, val_p0=1.0, val_lam=0.9995, clip_v=True)),
    ]:
        b = cls(**kw)
        rec = live(life, seed, brain=b)
        p = Performance([rec], [refs])
        if name.startswith("arm"):
            c = p.curve()
            bins = [round(float(np.mean(c[i:i+6])), 2) for i in range(0, len(c), 6)]
            print(f"{name:14s} | {label:16s} | learn={p(0):+.2f} final={p(0,last=2.5):+.2f} |Wf|={np.linalg.norm(b.fwd.W):.2f} |Wv|={np.linalg.norm(b.val.W):.2f} 1m={bins}", flush=True)
        else:
            print(f"{name:14s} | {label:16s} | before={p(0,last=3):+.2f} after={p(1):+.2f} after_final={p(1,last=5):+.2f} |Wf|={np.linalg.norm(b.fwd.W):.2f} |Wv|={np.linalg.norm(b.val.W):.2f}", flush=True)
