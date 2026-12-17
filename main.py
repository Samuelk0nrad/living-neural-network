import numpy as np
import numpy.random as rng
import matplotlib.pyplot as plt
from network import Network, Config

nc = Config()
network = Network(nc)

steps = 5000  # 5000 × 0.1 ms = 500 ms
spiked = np.zeros(nc.N, dtype=bool)  # no spikes at the beginning

times = []
voltages = []
spike_times = []  # time of every spike
spike_neurons = []  # index of the neuron that fired it

for i in range(steps):
    t = i * nc.dt

    mu, sigma = 1.0, 2.5  # nA
    I = mu + sigma * rng.standard_normal(nc.N) / np.sqrt(
        nc.dt
    )  # noise scaled with dt (the sqrt(dt) fix)

    spiked = network.step(I)

    times.append(t)
    voltages.append(network.v.copy())
    fired = np.nonzero(spiked)[0]  # indices of neurons that spiked this step
    spike_times.extend([t] * len(fired))
    spike_neurons.extend(fired)

print(f"Number of spikes: {len(spike_times)}")

# Raster: one dot per spike at (time, neuron index)
voltages = np.array(voltages)
spike_times = np.array(spike_times)
spike_neurons = np.array(spike_neurons)

# 1. sort by x position: rank[i] = where neuron i appears on the y-axis
order = np.argsort(network.pos[:, 0])
rank = np.empty(nc.N, dtype=int)
rank[order] = np.arange(nc.N)

# 2. color by type
is_inh = network.inhibitory[spike_neurons]

# 3. population rate in 1 ms bins
T = steps * nc.dt
bins = np.arange(0, T + 1, 1.0)
counts, _ = np.histogram(spike_times, bins=bins)
rate = counts / nc.N / 0.001  # spikes per neuron per second (Hz)

fig, (ax_raster, ax_rate, ax_v) = plt.subplots(
    3, 1, figsize=(10, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]}
)

ax_raster.scatter(
    spike_times[~is_inh],
    rank[spike_neurons[~is_inh]],
    s=1,
    color="black",
    label="excitatory",
)
ax_raster.scatter(
    spike_times[is_inh],
    rank[spike_neurons[is_inh]],
    s=1,
    color="red",
    label="inhibitory",
)
ax_raster.set_ylabel("neuron (sorted by x position)")
ax_raster.set_ylim(-1, nc.N)
ax_raster.legend(loc="upper right", markerscale=5)
ax_raster.set_title(f"{nc.N} LIF neurons, J={nc.J}, g={nc.g}")

ax_rate.plot(bins[:-1], rate)
ax_rate.set_ylabel("rate (Hz)")

for n in range(3):
    ax_v.plot(times, voltages[:, n], label=f"neuron {n}")
ax_v.axhline(nc.v_threshold, color="red", linestyle="--")
ax_v.set_xlabel("time (ms)")
ax_v.set_ylabel("voltage (mV)")

plt.tight_layout()
plt.show()
