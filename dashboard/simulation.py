"""Drives a `network.Network` for the live dashboard.

The network itself stays untouched: this module only steps it in batches,
applies setting changes between batches and packs what the browser draws.
"""

import struct
from dataclasses import asdict, dataclass, replace

import numpy as np

from network import Config, Network

FRAME, TOPOLOGY, WEIGHTS = 1, 2, 3  # binary message types, see the pack_* methods


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    group: str
    min: float
    max: float
    step: float
    unit: str = ""
    # "live":      Network.step reads it from the config on every step
    # "weights":   baked into the network at construction, wiring stays the same
    # "structure": changes which neurons exist or how they are wired
    kind: str = "live"
    toggle: bool = False  # on/off switch instead of a slider


# Ranges keep v_rest above E_inh: Network.step divides by (v_rest - E_inh).
PARAMS = [
    Param("dt", "Time step", "Simulation", 0.05, 0.5, 0.05, "ms"),
    Param("mu", "Mean input current", "Input drive", 0.0, 4.0, 0.05, "nA"),
    Param("sigma", "Input noise", "Input drive", 0.0, 3.0, 0.05, "nA"),
    Param("J", "Synaptic weight J", "Synapses", 0.0, 2.0, 0.02, "mV", "weights"),
    Param("g", "Inhibition strength g", "Synapses", 0.0, 12.0, 0.1, "× J", "weights"),
    Param("delay_steps", "Synaptic delay", "Synapses", 1, 100, 1, "steps", "weights"),
    Param("tau", "Membrane time constant", "Membrane", 2.0, 50.0, 0.5, "ms"),
    Param("R", "Membrane resistance", "Membrane", 1.0, 30.0, 0.5, "MΩ"),
    # Homeostasis gives every neuron its own threshold; this is where they
    # start, so it only shows after Restart.
    Param("v_threshold", "Starting spike threshold", "Membrane", -60.0, -30.0, 0.5, "mV"),
    Param("v_rest", "Resting potential", "Membrane", -70.0, -55.0, 0.5, "mV"),
    Param("v_reset", "Reset potential", "Membrane", -80.0, -55.0, 0.5, "mV"),
    Param("E_inh", "Inhibitory reversal", "Membrane", -100.0, -72.0, 0.5, "mV"),
    Param("refractory_period", "Refractory period", "Membrane", 0.0, 10.0, 0.1, "ms"),
    Param("plastic", "Learning (STDP)", "Plasticity", 0, 1, 1, toggle=True),
    Param("A_plus", "Strengthen step A+", "Plasticity", 0.0, 0.05, 0.0005, "mV"),
    Param("A_minus", "Weaken step A−", "Plasticity", 0.0, 0.05, 0.0005, "mV"),
    Param("tau_stdp", "STDP time window", "Plasticity", 2.0, 100.0, 1.0, "ms"),
    Param("w_max", "Strongest synapse", "Plasticity", 0.05, 4.0, 0.05, "mV"),
    Param("eta_inh", "Inhibitory learning rate", "Plasticity", 0.0, 0.05, 0.001, "mV"),
    Param("w_inh_max", "Strongest inhibitory synapse", "Plasticity", 0.5, 12.0, 0.1, "mV"),
    Param("rate_target", "Target firing rate", "Homeostasis", 1.0, 50.0, 0.5, "Hz"),
    Param("tau_homeo", "Rate averaging time", "Homeostasis", 100.0, 10000.0, 100.0, "ms"),
    Param("eta", "Threshold adaptation", "Homeostasis", 0.0, 0.001, 0.00001),
    Param("eta_s", "Synaptic scaling", "Homeostasis", 0.0, 0.001, 0.00001),
    Param("min_theta", "Lowest threshold", "Homeostasis", -60.0, -45.0, 0.5, "mV"),
    Param("max_theta", "Highest threshold", "Homeostasis", -50.0, -30.0, 0.5, "mV"),
    Param("N", "Neurons", "Structure", 100, 2000, 50, "", "structure"),
    Param("ip", "Inhibitory fraction", "Structure", 0.0, 0.5, 0.01, "", "structure"),
    Param("p_max", "Max connection probability", "Structure", 0.0, 1.0, 0.01, "", "structure"),
    Param("lam", "Connection length scale", "Structure", 0.02, 1.0, 0.01, "× edge", "structure"),
    Param("seed", "Random seed", "Structure", 0, 999, 1, "", "structure"),
]
PARAMS_BY_NAME = {p.name: p for p in PARAMS}
DEFAULT_SEED = 42


@dataclass
class Batch:
    """What happened during one `Simulation.advance` call."""

    t: float  # simulated time after the last step (ms)
    dt: float
    n_steps: int
    v: np.ndarray  # membrane potentials after the last step
    spike_steps: np.ndarray  # step within the batch (0-based) of every spike
    spike_ids: np.ndarray  # neuron that fired it
    traces: dict[int, np.ndarray]  # probed neuron -> its potential after every step


class Simulation:
    def __init__(self):
        self.config = Config()
        self.seed = DEFAULT_SEED
        self.net = Network(self.config, seed=self.seed)
        self.t = 0.0
        self.topology_version = 0
        self.stimuli = []  # running current injections: [neuron ids, nA, steps left]
        self.weights_changed = False  # learning ran since the last pack_weights

    # ---- settings ----

    def values(self):
        values = {p.name: getattr(self.config, p.name) for p in PARAMS if p.name != "seed"}
        values["seed"] = self.seed
        return values

    def schema(self):
        defaults = Config()
        schema = []
        for p in PARAMS:
            default = DEFAULT_SEED if p.name == "seed" else getattr(defaults, p.name)
            schema.append({**asdict(p), "default": default})
        return schema

    def set(self, name, value):
        """Apply one setting. Returns True if the wiring changed."""
        p = PARAMS_BY_NAME[name]
        value = min(max(float(value), p.min), p.max)
        if p.toggle:
            value = bool(value)
        elif float(p.step).is_integer():
            value = int(round(value))
        if p.kind == "live":
            setattr(self.config, name, value)
            return False
        if name == "seed":
            return self._rebuild(self.config, value)
        config = self._copy_config()
        setattr(config, name, value)
        return self._rebuild(config, self.seed)

    def restart(self):
        """Same wiring, fresh initial state and weights, clock back to zero."""
        self.net = Network(self.config, seed=self.seed)
        self.t = 0.0
        self.stimuli = []
        self.weights_changed = True

    def defaults(self):
        self.t = 0.0
        return self._rebuild(Config(), DEFAULT_SEED, keep_state=False)

    def _copy_config(self):
        return replace(self.config)

    def _rebuild(self, config, seed, keep_state=True):
        old = self.net
        net = Network(config, seed=seed)
        same_cells = seed == self.seed and config.N == self.config.N
        if keep_state and same_cells:
            # Same neurons at the same places: carry the dynamic state over so
            # the activity continues instead of restarting.
            net.v = old.v
            net.refractory = old.refractory
            m = min(len(net.buffer), len(old.buffer))
            net.buffer[-m:] = old.buffer[-m:]  # newest spikes sit at the end
            if np.array_equal(net.connected, old.connected) and np.array_equal(
                net.inhibitory, old.inhibitory
            ):
                # Keep what STDP learned. A new J rescales it, so the learned
                # pattern survives and only the overall level follows the slider.
                ratio = config.J / self.config.J if self.config.J else 1.0
                net.W_exc = old.W_exc * ratio
                old_inh = self.config.g * self.config.J
                net.W_inh = old.W_inh * (config.g * config.J / old_inh if old_inh else 1.0)
                # Other learning state carried over: add new per-neuron arrays
                # (homeostasis, ...) to this list.
                for name in ("x_pre", "x_post", "theta", "rate_est", "step_count"):
                    if hasattr(old, name) and hasattr(net, name):
                        setattr(net, name, getattr(old, name))
        else:
            self.stimuli = []
        changed = not (
            same_cells
            and np.array_equal(net.connected, old.connected)
            and np.array_equal(net.inhibitory, old.inhibitory)
        )
        self.config, self.seed, self.net = config, seed, net
        self.weights_changed = True
        if changed:
            self.topology_version += 1
        return changed

    # ---- running ----

    def stimulate(self, neuron, amplitude, radius, duration):
        """Inject `amplitude` nA for `duration` ms into every neuron within
        `radius` of `neuron` (positions live in the unit cube)."""
        if not 0 <= neuron < self.config.N:
            return
        distance = np.linalg.norm(self.net.pos - self.net.pos[neuron], axis=1)
        ids = np.flatnonzero(distance <= radius)
        steps = max(1, round(duration / self.config.dt))
        self.stimuli.append([ids, amplitude, steps])

    def _stimulus_current(self):
        if not self.stimuli:
            return None
        current = np.zeros(self.config.N)
        for stimulus in self.stimuli:
            ids, amplitude, _ = stimulus
            current[ids] += amplitude
            stimulus[2] -= 1
        self.stimuli = [s for s in self.stimuli if s[2] > 0]
        return current

    def advance(self, n_steps, probes=()):
        net = self.net
        probes = [p for p in probes if p < self.config.N]
        traces = np.empty((len(probes), n_steps), dtype=np.float32)
        spike_steps, spike_ids = [], []
        for k in range(n_steps):
            spiked = net.step(self._stimulus_current())
            ids = np.flatnonzero(spiked)
            if ids.size:
                spike_ids.append(ids)
                spike_steps.append(np.full(ids.size, k))
            if probes:
                traces[:, k] = net.v[probes]
        self.t += n_steps * self.config.dt
        if n_steps and self.config.plastic:
            self.weights_changed = True
        empty = np.empty(0, dtype=np.int64)
        return Batch(
            t=self.t,
            dt=self.config.dt,
            n_steps=n_steps,
            v=net.v.astype(np.float32),
            spike_steps=np.concatenate(spike_steps) if spike_steps else empty,
            spike_ids=np.concatenate(spike_ids) if spike_ids else empty,
            traces=dict(zip(probes, traces)),
        )

    # ---- wire format (little-endian, decoded in static/protocol.js) ----

    def pack_topology(self):
        net = self.net
        header = struct.pack("<III", TOPOLOGY, self.topology_version, self.config.N)
        return b"".join(
            [
                header,
                net.pos.astype("<f4").tobytes(),
                net.inhibitory.astype(np.uint8).tobytes(),
                # bit (i * N + j) is set when neuron j projects onto neuron i
                np.packbits(net.connected, axis=None, bitorder="little").tobytes(),
            ]
        )

    def pack_frame(self, batch, probe=None):
        trace = batch.traces.get(probe)
        if trace is None:
            trace = np.empty(0, dtype=np.float32)
        # Spike times as offsets from batch.t, which keeps them exact in float32.
        offsets = (batch.spike_steps - (batch.n_steps - 1)) * batch.dt
        header = struct.pack(
            "<IIdfIII",
            FRAME,
            self.topology_version,
            batch.t,
            batch.dt,
            batch.n_steps,
            len(batch.spike_ids),
            len(trace),
        )
        return b"".join(
            [
                header,
                batch.v.astype("<f4").tobytes(),
                offsets.astype("<f4").tobytes(),
                trace.astype("<f4").tobytes(),
                batch.spike_ids.astype("<u2").tobytes(),
            ]
        )

    def pack_weights(self):
        """Every synapse's strength relative to where it started (1 = unchanged),
        in the order of the bits in pack_topology, then every neuron's current
        spike threshold. The header carries mean E→E, E→I and I→E weights."""
        net, c = self.net, self.config
        inh = net.inhibitory[None, :]
        weight = np.where(inh, net.W_inh, net.W_exc)[net.connected]
        # column of every synapse in bit order = its source neuron
        source_inhibitory = net.inhibitory[np.nonzero(net.connected)[1]]
        start = np.where(source_inhibitory, c.g * c.J, c.J)
        strength = np.divide(weight, start, out=np.ones_like(weight), where=start > 0)
        exc = ~net.inhibitory
        means = []
        for matrix, post, pre in (
            (net.W_exc, exc, exc),  # E→E
            (net.W_exc, ~exc, exc),  # E→I
            (net.W_inh, exc, ~exc),  # I→E
        ):
            values = matrix[net.connected & post[:, None] & pre[None, :]]
            means.append(float(values.mean()) if values.size else 0.0)
        theta = getattr(net, "theta", np.full(c.N, c.v_threshold))
        header = struct.pack(
            "<IIIIfff", WEIGHTS, self.topology_version, c.N, len(strength), *means
        )
        return b"".join(
            [header, strength.astype("<f4").tobytes(), theta.astype("<f4").tobytes()]
        )
