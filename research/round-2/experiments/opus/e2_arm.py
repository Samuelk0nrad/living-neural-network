"""E2: why does the planner's arm get worse with age? One seed, instrumented, plus offline refits of its models."""
import sys, time
import numpy as np
from lab.life import Life, Phase, live, Wiring, Wanderer
from lab.brains import load
from lab.worlds import DT
from lab.worlds.arm import Arm, LIMITS

minutes, seed, out = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
spec = sys.argv[4] if len(sys.argv) > 4 else "planner"
life = Life("arm", (Phase("arm", minutes),))
brain = load(spec)(seed)
wiring = Wiring(seed, "#0")
CHECK = 1500  # ticks between checkpoints (30 s)
H = 25
log = {k: [] for k in ("x", "u", "v", "angles", "speeds", "target", "hand", "stuck", "babble")}
checks = []
tests = {}


def make_test(policy, n, wseed):
    w = Arm(seed=wseed)
    wand = Wanderer(wseed)
    rng = np.random.default_rng(wseed)
    acts = [p for p in w.ports() if p.kind == "actuator"]
    alias, order, sign = wiring.plugs["muscles"]
    Z, U, V, J = [], [], [], []
    for _ in range(n):
        Z.append(brain.board.read(wiring.to_brain(w.sense())))
        if policy == "wander":
            act = wand.act(acts)
        else:
            act = {"muscles": np.clip(w.expert()["muscles"] + 0.3 * rng.standard_normal(2), -1, 1)}
        u = np.zeros(brain.board.motor_size)
        u[brain.board.slots[alias]] = act["muscles"][order] * sign
        before = w.target.copy()
        V.append(w.step(act))
        U.append(u)
        J.append(not np.array_equal(before, w.target))
    Z, U, V, J = map(np.array, (Z, U, V, J))
    starts = np.array([t for t in range(2, n - H - 1, 7) if not J[t - 1 : t + H].any()])
    return dict(Z=Z, U=U, V=V, starts=starts)


def rollout_skill(W, T, horizon=H):
    Z, U, s = T["Z"], T["U"], T["starts"]
    z, d = Z[s].copy(), Z[s] - Z[s - 1]
    for k in range(horizon):
        d = brain._fwd(z, d, U[s + k]) @ W.T
        z = np.clip(z + d, -5, 5)
    truth = Z[s + horizon]
    return 1 - ((z - truth) ** 2).sum() / ((Z[s] - truth) ** 2).sum()


def valence_r2(w, T):
    pred = brain._val(T["Z"][1:]) @ w
    v = T["V"][:-1]
    return 1 - ((pred - v) ** 2).sum() / ((v - v.mean()) ** 2).sum()


def watch(tick, world, senses, actions, valence):
    if tick == 0:
        for p in world.ports():
            wiring.plug(p)
        tests["wander"] = make_test("wander", 6000, 901)
        tests["expert"] = make_test("expert", 6000, 902)
    log["x"].append(brain.history[-1].copy())
    log["u"].append(brain.last_u.copy())
    log["v"].append(valence)
    log["angles"].append(world.angles.copy())
    log["speeds"].append(world.speeds.copy())
    log["target"].append(world.target.copy())
    log["hand"].append(world._reach(world.angles))
    a = np.clip(actions["muscles"], -1, 1)
    hi, lo = world.angles >= LIMITS[:, 1], world.angles <= LIMITS[:, 0]
    log["stuck"].append(((hi & (a > 0.05)) | (lo & (a < -0.05))).astype(float))
    log["babble"].append(brain.log["babble"])
    if tick % CHECK == CHECK - 1:
        W, wv = brain.fwd.W, brain.val.W[0]
        checks.append([tick, rollout_skill(W, tests["wander"]), rollout_skill(W, tests["expert"]),
                       rollout_skill(W, tests["wander"], 1), rollout_skill(W, tests["expert"], 1),
                       valence_r2(wv, tests["wander"]), valence_r2(wv, tests["expert"]),
                       np.linalg.norm(W), np.linalg.norm(wv), np.mean(np.diag(brain.fwd.P)), np.mean(np.diag(brain.val.P)),
                       np.max(np.linalg.eigvalsh(brain.val.P))])


t0 = time.process_time()
rec = live(life, seed, brain=brain, watch=watch)
print("brain cpu seconds", round(time.process_time() - t0, 1), "error", rec.error[-300:])
refs = {p: float(live(life, seed, policy=p).valence.mean()) for p in ("expert", "random", "still")}
L = {k: np.array(v) for k, v in log.items()}
n = len(L["v"])

# ---- offline refits of the two models on the brain's own stream, with other memories ----
X, U, V = L["x"], L["u"], L["v"]
zp, dpv, upv, y = X[1:-1], X[1:-1] - X[:-2], U[1:-1], X[2:] - X[1:-1]  # features at t, target t+1
F = brain._fwd(zp, dpv, upv)
Psi = brain._val(X[1:])  # valence that arrived with x[t+1] is v[t]
Vt = V[:-1]
variants = {"lam0.999": (0.999, False), "lam0.999+prior": (0.999, True), "lam0.9999": (0.9999, False),
            "lam0.9999+prior": (0.9999, True), "lam1": (1.0, True)}
p0 = 10.0
refit = {}
for name, (lam, keep) in variants.items():
    nf, nv = F.shape[1], Psi.shape[1]
    R, B = np.eye(nf) / p0, np.zeros((nf, y.shape[1]))
    Rv, Bv = np.eye(nv) / p0, np.zeros(nv)
    res = []
    for a in range(0, len(F) - CHECK + 1, CHECK):
        b = a + CHECK
        w = lam ** np.arange(CHECK - 1, -1, -1.0)
        decay = lam**CHECK
        R = decay * R + (F[a:b] * w[:, None]).T @ F[a:b] + (np.eye(nf) * (1 - decay) / p0 if keep else 0)
        B = decay * B + (F[a:b] * w[:, None]).T @ y[a:b]
        Rv = decay * Rv + (Psi[a:b] * w[:, None]).T @ Psi[a:b] + (np.eye(nv) * (1 - decay) / p0 if keep else 0)
        Bv = decay * Bv + (Psi[a:b] * w[:, None]).T @ Vt[a:b]
        W = np.linalg.solve(R + 1e-9 * np.eye(nf), B).T
        wv = np.linalg.solve(Rv + 1e-9 * np.eye(nv), Bv)
        res.append([b, rollout_skill(W, tests["wander"]), rollout_skill(W, tests["expert"]),
                    valence_r2(wv, tests["wander"]), valence_r2(wv, tests["expert"]), np.linalg.norm(W), np.linalg.norm(wv)])
    refit[name] = np.array(res)
print("total cpu seconds", round(time.process_time() - t0, 1))
np.savez(out, checks=np.array(checks), refs=np.array([refs["expert"], refs["random"], refs["still"]]),
         **{f"refit_{k}": v for k, v in refit.items()}, **L)
