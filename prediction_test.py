"""Does the network learn to predict?

Six groups of excitatory neurons (A-F) are stimulated in two sequences,
A -> B -> C and D -> E -> F, in random order while learning is on. Before
and after training, with learning frozen, we measure:

  surprise      the third group's response when it comes in its trained
                context (A B C) versus in the other one (D E C). Every
                element is familiar either way; only the transition differs.
                Predictive coding says the expected input should be
                (partly) cancelled, so unexpected > expected.
  anticipation  play A B and leave the third slot empty. Does C's group
                fire in that gap more than after D E?

Both are measured for C and F (swapping the roles of the sequences) and
averaged.

    uv run prediction_test.py                 # defaults: 60 s of training
    uv run prediction_test.py --train 120 --boost 10
"""

import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # tiny matrices: threads only cost time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from network import Config, Network  # noqa: E402

GROUP_SIZE = 40
ELEMENT_MS = 30.0  # how long each element of a sequence is on
GAP_MS = (100.0, 160.0)  # random quiet time between sequences
AMPLITUDE = 3.0  # default extra input current while an element is on (nA)
SEQUENCES = ["ABC", "DEF"]


class Experiment:
    def __init__(self, net, groups, rng):
        self.net = net
        self.groups = groups  # letter -> neuron indices
        self.rng = rng
        self.dt = net.config.dt
        self.amplitude = AMPLITUDE

    def run(self, ms, stimulus=None, record=None):
        """Advance `ms` with `stimulus` (letter or None) switched on.
        Returns spike counts per step for each group in `record`."""
        steps = round(ms / self.dt)
        current = None
        if stimulus is not None:
            current = np.zeros(self.net.config.N)
            current[self.groups[stimulus]] = self.amplitude
        counts = {g: np.zeros(steps) for g in record or ()}
        for k in range(steps):
            spiked = self.net.step(current)
            for g in counts:
                counts[g][k] = spiked[self.groups[g]].sum()
        return counts

    def gap(self):
        self.run(self.rng.uniform(*GAP_MS))

    def sequence(self, letters, record=()):
        """Play letters in order ("_" = an empty slot). Returns the recorded
        spike counts of the last slot."""
        for letter in letters[:-1]:
            self.run(ELEMENT_MS, None if letter == "_" else letter)
        last = letters[-1]
        return self.run(ELEMENT_MS, None if last == "_" else last, record=record)


def freeze(net, frozen):
    """Switch every kind of learning off (or back on)."""
    c = net.config
    if frozen:
        net._saved = (c.plastic, c.eta, c.eta_s)
        c.plastic, c.eta, c.eta_s = False, 0.0, 0.0
    else:
        c.plastic, c.eta, c.eta_s = net._saved


def rate(counts, n=GROUP_SIZE, dt=0.1):
    """Mean firing rate of a group over a recorded slot (Hz)."""
    return counts.sum() / n / (len(counts) * dt / 1000)


def test(exp, trials):
    """Surprise and anticipation, averaged over the C and F roles."""
    conditions = {
        # name: (letters, group measured)
        "expected C": ("ABC", "C"),
        "unexpected C": ("DEC", "C"),
        "expected F": ("DEF", "F"),
        "unexpected F": ("ABF", "F"),
        "omit after AB (C)": ("AB_", "C"),
        "omit after DE (C)": ("DE_", "C"),
        "omit after DE (F)": ("DE_", "F"),
        "omit after AB (F)": ("AB_", "F"),
    }
    results = {name: [] for name in conditions}
    traces = {name: [] for name in conditions}
    order = [name for name in conditions for _ in range(trials)]
    exp.rng.shuffle(order)
    for name in order:
        letters, group = conditions[name]
        exp.gap()
        counts = exp.sequence(letters, record=[group])[group]
        results[name].append(rate(counts, dt=exp.dt))
        traces[name].append(counts)
    r = {name: np.mean(v) for name, v in results.items()}
    sem = {name: np.std(v) / np.sqrt(len(v)) for name, v in results.items()}
    summary = {
        "expected": (r["expected C"] + r["expected F"]) / 2,
        "unexpected": (r["unexpected C"] + r["unexpected F"]) / 2,
        "anticipated gap": (r["omit after AB (C)"] + r["omit after DE (F)"]) / 2,
        "control gap": (r["omit after DE (C)"] + r["omit after AB (F)"]) / 2,
    }
    summary_sem = {
        "expected": np.hypot(sem["expected C"], sem["expected F"]) / 2,
        "unexpected": np.hypot(sem["unexpected C"], sem["unexpected F"]) / 2,
        "anticipated gap": np.hypot(sem["omit after AB (C)"], sem["omit after DE (F)"]) / 2,
        "control gap": np.hypot(sem["omit after DE (C)"], sem["omit after AB (F)"]) / 2,
    }
    mean_trace = {
        "expected": np.mean(traces["expected C"] + traces["expected F"], axis=0),
        "unexpected": np.mean(traces["unexpected C"] + traces["unexpected F"], axis=0),
        "anticipated gap": np.mean(traces["omit after AB (C)"] + traces["omit after DE (F)"], axis=0),
        "control gap": np.mean(traces["omit after DE (C)"] + traces["omit after AB (F)"], axis=0),
    }
    return summary, summary_sem, mean_trace


def report(label, s, e):
    surprise = s["unexpected"] - s["expected"]
    anticipation = s["anticipated gap"] - s["control gap"]
    print(
        f"{label:>7}: expected {s['expected']:6.1f} ± {e['expected']:.1f} Hz   "
        f"unexpected {s['unexpected']:6.1f} ± {e['unexpected']:.1f} Hz   "
        f"→ surprise {surprise:+6.1f} Hz\n"
        f"         gap after trained context {s['anticipated gap']:5.1f} ± {e['anticipated gap']:.1f} Hz   "
        f"after other context {s['control gap']:5.1f} ± {e['control gap']:.1f} Hz   "
        f"→ anticipation {anticipation:+5.1f} Hz",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=float, default=60.0, help="seconds of training")
    parser.add_argument("--boost", type=float, default=1.0, help="multiply all learning rates")
    parser.add_argument("--trials", type=int, default=30, help="test trials per condition")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--amplitude", type=float, default=AMPLITUDE, help="stimulus current (nA)")
    parser.add_argument(
        "--clustered",
        action="store_true",
        help="make each group a spatial cluster of neighbouring neurons instead of scattered ones",
    )
    parser.add_argument("--plot", default="prediction_test.png")
    args = parser.parse_args()

    config = Config()
    config.A_plus *= args.boost
    config.A_minus *= args.boost
    config.eta_inh *= args.boost
    net = Network(config, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    excitatory = np.flatnonzero(~net.inhibitory)
    if args.clustered:
        # Each group: the excitatory neurons nearest to its own random centre.
        groups, free = {}, set(excitatory)
        for letter in "ABCDEF":
            centre = rng.uniform(0.2, 0.8, size=3)
            candidates = np.array(sorted(free))
            nearest = candidates[np.argsort(np.linalg.norm(net.pos[candidates] - centre, axis=1))]
            groups[letter] = nearest[:GROUP_SIZE]
            free -= set(groups[letter])
    else:
        chosen = rng.choice(excitatory, size=6 * GROUP_SIZE, replace=False)
        groups = {letter: chosen[i * GROUP_SIZE : (i + 1) * GROUP_SIZE] for i, letter in enumerate("ABCDEF")}
    exp = Experiment(net, groups, rng)
    exp.amplitude = args.amplitude

    print("settling for 2 s ...", flush=True)
    exp.run(2000)

    freeze(net, True)
    before, before_sem, before_trace = test(exp, args.trials)
    freeze(net, False)
    report("before", before, before_sem)

    print(f"training for {args.train:.0f} s (learning rates × {args.boost:g}) ...", flush=True)
    trained_ms = 0.0
    while trained_ms < args.train * 1000:
        start = net.step_count
        exp.gap()
        exp.sequence(SEQUENCES[rng.integers(2)])
        trained_ms += (net.step_count - start) * net.config.dt

    freeze(net, True)
    after, after_sem, after_trace = test(exp, args.trials)
    freeze(net, False)
    report("after", after, after_sem)

    # How the learned wiring between consecutive groups changed.
    def mean_weight(pre, post):
        w = net.W_exc[np.ix_(groups[post], groups[pre])]
        m = net.connected[np.ix_(groups[post], groups[pre])]
        return w[m].mean() if m.any() else float("nan")

    trained = np.mean([mean_weight("A", "B"), mean_weight("B", "C"), mean_weight("D", "E"), mean_weight("E", "F")])
    untrained = np.mean([mean_weight("A", "E"), mean_weight("B", "F"), mean_weight("D", "B"), mean_weight("E", "C")])
    print(f"mean weight along trained transitions {trained:.3f} mV, across untrained ones {untrained:.3f} mV")

    # Plot: response of the third group over its slot, before and after.
    t = np.arange(len(after_trace["expected"])) * net.config.dt
    smooth = lambda x: np.convolve(x, np.ones(20) / 20, mode="same") / GROUP_SIZE / (net.config.dt / 1000)  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, trace, title in ((axes[0], before_trace, "before training"), (axes[1], after_trace, "after training")):
        ax.plot(t, smooth(trace["expected"]), label="expected (trained context)", color="tab:blue")
        ax.plot(t, smooth(trace["unexpected"]), label="unexpected (other context)", color="tab:red")
        ax.plot(t, smooth(trace["anticipated gap"]), "--", label="omitted, after trained context", color="tab:blue")
        ax.plot(t, smooth(trace["control gap"]), "--", label="omitted, after other context", color="tab:red")
        ax.set_title(title)
        ax.set_xlabel("time in the third slot (ms)")
    axes[0].set_ylabel("third group's rate (Hz)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Prediction test: response of C / F to the third element")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"plot saved to {args.plot}")


if __name__ == "__main__":
    main()
