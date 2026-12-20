"""What does the inner brain see, compared with what the body sent and with the truth? Any life.

    PYTHONPATH=. OMP_NUM_THREADS=1 uv run python research/branches/1.4-experiments/senses.py <spec> <life> <minutes> <seed>

<spec> is a brain with a `Belief` somewhere inside ("belief", "belief:inner='steady'",
"reflex:inner='belief'", "belief+hand" with a test brain from inners.py).

Per segment and per vector sense port it prints:
  changed  share of ticks on which the inner brain saw something else than the raw reading
  dev      root mean square of (shown - raw)
and, in a rough life (lab/worlds/rough.py), where the clean values are known:
  raw/late   rms of (raw - the clean reading it is a noisy copy of, which is `delay` ticks old)
  shown/late rms of (shown - that clean reading): below raw/late means noise was removed
  shown/now  rms of (shown - the clean reading of this very tick): what a brain would want
The error is the sum over the port's wires, per tick, then the root of its mean.
In a precise life `changed` should be 0: the layer is then invisible.
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import lab.life as life_module  # noqa: E402
from lab.suite import LIVES  # noqa: E402
from track import find_belief, make  # noqa: E402

WIRINGS = []
_init = life_module.Wiring.__init__


def _register(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    WIRINGS.append(self)


life_module.Wiring.__init__ = _register


def main():
    spec, life_name, minutes, seed = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    brain = make(spec, seed)
    belief = find_belief(brain)
    life = LIVES[life_name]
    life = life.scaled(minutes / sum(p.minutes for p in life.phases))
    seen = {}
    step = belief.step

    def hooked(senses, valence, dt):
        out = step(senses, valence, dt)
        seen["raw"] = {k: np.array(v, dtype=float) for k, v in senses.items() if k in belief.tracks}
        seen["shown"] = {k: belief.shown[belief.tracks[k].sl].copy() for k in seen["raw"]}
        return out

    belief.step = hooked
    sums = defaultdict(float)
    count = [0, 0.0]

    def outside(world_values):
        out = {}
        for name, (alias, order, sign) in WIRINGS[-1].plugs.items():
            if name in world_values:
                out[alias] = np.asarray(world_values[name], dtype=float)[order] * sign
        return out

    def watch(t, world, senses, actions, v):
        # the reading the brain got on this tick was made from the nerves as they were after the
        # previous step: compare with what was kept then
        if "raw" in seen:
            count[0] += 1
            count[1] += v
            for alias, raw in seen["raw"].items():
                shown = seen["shown"][alias]
                sums[(alias, "changed")] += float(not np.array_equal(shown, raw))
                sums[(alias, "gain<1")] += float(np.any(belief.tracks[alias].gain < 1))
                sums[(alias, "dev")] += float(np.sum((shown - raw) ** 2))
                late, now = seen.get("late", {}).get(alias), seen.get("now", {}).get(alias)
                if late is not None and late.shape == raw.shape:
                    sums[(alias, "raw/late")] += float(np.sum((raw - late) ** 2))
                    sums[(alias, "shown/late")] += float(np.sum((shown - late) ** 2))
                    sums[(alias, "shown/now")] += float(np.sum((shown - now) ** 2))
        if getattr(world, "name", "") == "rough":
            seen["late"], seen["now"] = outside(world.nerves[0]), outside(world.body.sense())

    record = life_module.live(life, seed, brain=brain, watch=watch)
    if record.error:
        print(record.error)
    n = max(count[0], 1)
    print(f"{spec}  {life_name}  {minutes} min  seed {seed}  valence {count[1] / n:+.3f}")
    for alias in sorted({a for a, _ in sums}):
        size = belief.tracks[alias].port.size
        parts = [f"  {alias}({size})"]
        for what in ("changed", "gain<1", "dev", "raw/late", "shown/late", "shown/now"):
            if (alias, what) in sums:
                v = sums[(alias, what)] / n
                parts.append(f"{what} {v:.3f}" if what in ("changed", "gain<1") else f"{what} {np.sqrt(v):.4f}")
        print("  ".join(parts))
    print("  stats:", {k: round(v, 3) for k, v in record.stats.items() if k.startswith("belief")})
    for alias, tr in belief.tracks.items():
        print(f"  {alias} at the end: gain {np.round(tr.gain, 3).tolist()}  repeats {'carry nothing' if tr.stale_mode else 'are readings'}")


if __name__ == "__main__":
    main()
