import numpy as np
from lab.brains.planner import Planner
from lab.life import live
from lab.suite import LIVES, Performance, segment_means

# Test 1: On arm (scale=1.0, seed=0), test what happens if we add ridge leak (regularized forgetting)
# to RLS, vs freezing val.W vs directional forgetting, and inspect which channels in val.W exploded!
class LeakyRLSPlanner(Planner):
    """RLS with proper regularized forgetting: P^{-1} <- lam P^{-1} + (1-lam)/p0 I,
    implemented via weight shrinkage toward 0 on unexcited directions + standard RLS.
    Specifically, exponential forgetting with ridge prior (lam < 1) pulls P^{-1} toward (1/p0) I
    and W toward 0 along forgotten directions: W <- W - (1 - lam) / p0 * W @ P (or leaky RLS).
    Even simpler: test plain ridge leak in valence RLS and forward RLS!"""
    def __init__(self, seed=0, leak_val=0.0, leak_fwd=0.0, lam_val=0.999, **kw):
        super().__init__(seed=seed, lam_valence=lam_val, **kw)
        self.leak_val = leak_val
        self.leak_fwd = leak_fwd
        # Monkey-patch RLS.update on val and fwd
        orig_v = self.val.update
        def v_upd(f, y, cols, outs):
            err = orig_v(f, y, cols, outs)
            if self.leak_val > 0:
                self.val.W[np.ix_(outs, cols)] *= (1.0 - self.leak_val)
            return err
        self.val.update = v_upd

        orig_f = self.fwd.update
        def f_upd(f, y, cols, outs):
            err = orig_f(f, y, cols, outs)
            if self.leak_fwd > 0:
                self.fwd.W[np.ix_(outs, cols)] *= (1.0 - self.leak_fwd)
            return err
        self.fwd.update = f_upd

life = LIVES["arm"]
refs = {pol: segment_means(live(life, 0, policy=pol)) for pol in ("expert", "random", "still")}

for label, kw in [
    ("val_lam=0.9999 + leak_val=1e-4", dict(lam_val=0.9999, leak_val=1e-4, leak_fwd=1e-4)),
    ("leak_val=1e-3 + leak_fwd=1e-4", dict(lam_val=0.999, leak_val=1e-3, leak_fwd=1e-4)),
]:
    brain = LeakyRLSPlanner(seed=0, **kw)
    rec = live(life, 0, brain=brain)
    perf = Performance([rec], [refs])
    c = perf.curve()
    bins2m = [round(float(np.mean(c[i:i+12])), 2) for i in range(0, len(c), 12)]
    print(f"{label:34s}: learn={perf(0):.2f} final={perf(0, last=5):.2f} |Wf|={np.linalg.norm(brain.fwd.W):.2f} |Wv|={np.linalg.norm(brain.val.W):.2f} 2m={bins2m}", flush=True)
