"""E1: what happens to the planner after the second thruster is plugged in (one seed, instrumented)."""
import sys, time
import numpy as np
from lab.life import Life, Phase, live, Wiring
from lab.brains import load
from lab.worlds import DT

minutes, plug_at, seed, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
options = {"y_motor": False} if plug_at > 0 else {}
events = ((plug_at, "plug:y_motor"),) if plug_at > 0 else ()
life = Life("plug_motor", (Phase("tracker", minutes, options, events),))
import os
brain = load(os.environ.get("SPEC", "planner"))(seed)
wiring = Wiring(seed, "#0")  # the scrambling live() uses for the first unnamed body
win0 = round((float(sys.argv[5]) if len(sys.argv) > 5 else plug_at - 0.1) * 60 / DT)
rows, coarse, acc = [], [], []


def maps(world):
    sens, mot = {}, {}
    for p in world.ports():
        alias, order, sign = wiring.plug(p)
        if alias not in brain.board.slots:
            continue
        sl = brain.board.slots[alias]
        for k in range(p.size):
            (sens if p.kind == "sensor" else mot)[(p.name, int(order[k]))] = (sl.start + k, float(sign[k]))
    return sens, mot


def watch(tick, world, senses, actions, valence):
    acc.append(valence)
    if tick % 500 == 499:
        coarse.append((tick, float(np.mean(acc)), *np.abs(world.pos)))
        acc.clear()
    if tick < win0:
        return
    sens, mot = maps(world)
    zmask = brain.board.mask("sensor")
    z, d, zp, dp = brain._recent(zmask)
    u = brain.last_u
    base = brain._fwd(z, d, u)
    eff = {}
    for (mname, mi), (mslot, msign) in mot.items():
        step = u.copy()
        step[mslot] += 1.0
        dz = (brain._fwd(z, d, step) - base) @ brain.fwd.W.T
        for (sname, si), (sslot, ssign) in sens.items():
            eff[(mname, mi, sname, si)] = dz[sslot] * msign * ssign
    vg = {}
    wv = brain.val.W[0]
    for (sname, si), (sslot, ssign) in sens.items():
        e = np.zeros_like(z)
        e[sslot] = 0.05
        vg[(sname, si)] = float((brain._val(z + e) - brain._val(z - e)) @ wv) / 0.1 * ssign
    thrust = world._thrust(actions)
    mx = eff.get(("thrust_x", 0, "motion", 0), eff.get(("thrust", 0, "motion", 0), np.nan))
    my = eff.get(("thrust_y", 0, "motion", 1), eff.get(("thrust", 1, "motion", 1), np.nan))
    nm = {k: brain.fwd.noise[v[0]] for k, v in sens.items()}
    plan = {k: brain.plan[0, v[0]] * v[1] for k, v in mot.items()}
    py = plan.get(("thrust_y", 0), plan.get(("thrust", 1), np.nan))
    px = plan.get(("thrust_x", 0), plan.get(("thrust", 0), np.nan))
    cam_motion_y = np.nan
    # the model's Δcamera_y per unit of motion_y (truth: -0.04)
    (cslot, csign), (mslot2, msign2) = sens[("camera", 1)], sens[("motion", 1)]
    e = np.zeros_like(z); e[mslot2] = 1.0
    cam_motion_y = float(((brain._fwd(z + e, d, u) - base) @ brain.fwd.W.T)[cslot] * csign * msign2)
    toward = np.sign(world.target - world.pos)
    trial = np.zeros((3, brain.H, len(u)))
    for (mname, mi), (mslot, msign) in mot.items():
        axis = 1 if mname == "thrust_y" else (0 if mname == "thrust_x" else mi)
        trial[1, :, mslot] = toward[axis] * msign
        trial[2, :, mslot] = -toward[axis] * msign
    sc = brain._imagine(z, d, trial, zmask)
    ticks = (1 - brain.gamma**brain.H) / (1 - brain.gamma)
    unit = brain.temperature * ticks * np.sqrt(brain.vstat[1] + 1e-2)
    rows.append([tick, *world.pos, *world.vel, *world.target, thrust[0], thrust[1], valence, px, py, mx, my,
                 nm[("motion", 0)], nm[("motion", 1)], nm[("camera", 0)], nm[("camera", 1)],
                 vg[("camera", 0)], vg[("camera", 1)], vg[("motion", 0)], vg[("motion", 1)],
                 brain.log["babble"], cam_motion_y, float(brain._val(z) @ wv), brain.vstat[1], sc[1] - sc[0], sc[2] - sc[0], unit])


t0 = time.process_time()
rec = live(life, seed, brain=brain, watch=watch)
print("cpu seconds", round(time.process_time() - t0, 1), "error", rec.error[-300:])
np.savez(out, rows=np.array(rows), coarse=np.array(coarse), valence=rec.valence)
