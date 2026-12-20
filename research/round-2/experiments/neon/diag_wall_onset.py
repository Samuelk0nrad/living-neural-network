import numpy as np
from lab.brains.planner import Planner
from lab.life import Life, Phase, live

life = Life("pm_short", (Phase("tracker", 11.5, {"y_motor": False}, ((10, "plug:y_motor"),)),))
brain = Planner(seed=1)

def watch(tick, world, senses, actions, valence):
    if 31000 <= tick <= 34000 and tick % 100 == 0:
        ux = actions["thrust_x"][0]
        uy = actions.get("thrust_y", np.array([np.nan]))[0]
        # evaluate predicted valence at cam=(0,0) vs cam=(1,0) vs cam=(-1,0) vs current z
        z = brain.history[-1]
        v_here = float(brain._val(z) @ brain.val.W[0])
        z0 = z.copy(); z0[2:4] = 0.0
        v_zero = float(brain._val(z0) @ brain.val.W[0])
        z_far = z.copy(); z_far[2:4] = 1.5
        v_far = float(brain._val(z_far) @ brain.val.W[0])
        print(f"t={tick/50:6.1f}s pos=({world.pos[0]:+.2f},{world.pos[1]:+.2f}) tgt=({world.target[0]:+.2f},{world.target[1]:+.2f}) u=({ux:+.2f},{uy:+.2f}) v={valence:+.2f} |Wv|={np.linalg.norm(brain.val.W):5.2f} vhat(here,0,far)=({v_here:+.2f},{v_zero:+.2f},{v_far:+.2f})", flush=True)

live(life, 1, brain=brain, watch=watch)
