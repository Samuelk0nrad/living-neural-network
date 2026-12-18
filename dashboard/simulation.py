"""Drives a `network.Network` for the live dashboard.

The network itself stays untouched: this module only steps it in batches,
applies setting changes between batches and packs what the browser draws.
"""

import struct
from dataclasses import asdict, dataclass

import numpy as np

from network import Config, Network

FRAME, TOPOLOGY = 1, 2  # binary message types, see pack_frame / pack_topology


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
    Param("v_threshold", "Spike threshold", "Membrane", -60.0, -30.0, 0.5, "mV"),
    Param("v_rest", "Resting potential", "Membrane", -70.0, -55.0, 0.5, "mV"),
    Param("v_reset", "Reset potential", "Membrane", -80.0, -55.0, 0.5, "mV"),
    Param("E_inh", "Inhibitory reversal", "Membrane", -100.0, -72.0, 0.5, "mV"),
    Param("refractory_period", "Refractory period", "Membrane", 0.0, 10.0, 0.1, "ms"),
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
        if float(p.step).is_integer():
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
        """Same network, fresh initial state, clock back to zero."""
        self.net = Network(self.config, seed=self.seed)
        self.t = 0.0
        self.stimuli = []

    def defaults(self):
        self.t = 0.0
        return self._rebuild(Config(), DEFAULT_SEED, keep_state=False)

    def _copy_config(self):
        # setattr instead of dataclasses.replace: mu and sigma are plain class
        # attributes on Config, not dataclass fields.
        config = Config()
        for p in PARAMS:
            if p.name != "seed":
                setattr(config, p.name, getattr(self.config, p.name))
        return config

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
        else:
            self.stimuli = []
        changed = not (
            same_cells
            and np.array_equal(net.connected, old.connected)
            and np.array_equal(net.inhibitory, old.inhibitory)
        )
        self.config, self.seed, self.net = config, seed, net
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
