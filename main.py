from enum import pickle_by_enum_name

import numpy as np
import numpy.random as rng
import matplotlib.pyplot as plt

N = 1000


v_rest = -65.0  # Resting potential (mV)
v_threshold = -50.0  # Spike threshold (mV)
v_reset = -70.0  # Reset potential after spike (mV)
R = 10.0  # Membrane resistance (MΩ)
tau = 10.0  # Membrane time constant (ms)

v = np.full(N, v_reset)
w = np.full((N, N), 0.0)

p_max = 0.95  # maximum connection probability
lam = 0.25  # length scale of the connection probability

pos = rng.uniform(0, 1, size=(N, 3))
d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
p = p_max * np.exp(-d / lam)
connected = rng.random((N, N)) < p
np.fill_diagonal(connected, False)

print("synapses:", connected.sum())
print("avg inputs per neuron:", connected.sum(axis=1).mean())


def step(spiked, dt):
    global v
    I = w @ spiked
    dvdt = (-(v - v_rest) + R * I) / tau
    v = v + dvdt * dt
    spiked = v > v_threshold
    v[spiked] = v_reset
    return spiked


dt = 0.1  # time step (ms)
steps = 1000  # 1000 × 0.1 ms = 100 ms
spiked = np.zeros(N, dtype=bool)  # no spikes at the beginning

times = []
voltages = []
spike_times = []  # time of every spike
spike_neurons = []  # index of the neuron that fired it

for i in range(steps):
    t = i * dt
    spiked = step(spiked, dt)

    times.append(t)
    voltages.append(v.copy())
    fired = np.nonzero(spiked)[0]  # indices of neurons that spiked this step
    spike_times.extend([t] * len(fired))
    spike_neurons.extend(fired)

print(f"Number of spikes: {len(spike_times)}")

voltages = np.array(voltages)  # shape (steps, N)

fig, (ax_raster, ax_v) = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)

# Raster: one dot per spike at (time, neuron index)
ax_raster.scatter(spike_times, spike_neurons, s=2, color="black")
ax_raster.set_ylabel("neuron index")
ax_raster.set_ylim(-1, N)
ax_raster.set_title(f"Raster plot: {N} LIF neurons")

# Voltage traces for a few neurons only
for n in range(3):
    ax_v.plot(times, voltages[:, n], label=f"neuron {n}")
ax_v.axhline(v_threshold, color="red", linestyle="--", label="threshold")
ax_v.axhline(v_rest, color="gray", linestyle=":", label="rest")
ax_v.set_xlabel("time (ms)")
ax_v.set_ylabel("voltage (mV)")
ax_v.legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.show()
