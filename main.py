import numpy as np
import matplotlib.pyplot as plt


class Neuron:
    def __init__(self):
        self.v_rest = -65.0  # Resting potential (mV)
        self.v_threshold = -50.0  # Spike threshold (mV)
        self.v_reset = -70.0  # Reset potential after spike (mV)
        self.R = 10.0  # Membrane resistance (MΩ)
        self.tau = 10.0  # Membrane time constant (ms)
        self.v = self.v_rest  # Start at rest

    def step(self, I, dt):
        dvdt = (-(self.v - self.v_rest) + self.R * I) / self.tau
        self.v = self.v + dvdt * dt

        if self.v > self.v_threshold:
            self.v = self.v_reset
            return True  # spiked
        return False  # didn't spike


n1 = Neuron()

dt = 0.1  # time step (ms)
steps = 1000  # 1000 × 0.1 ms = 100 ms
I = 2.0  # input current

times = []
voltages = []
spike_times = []

for i in range(steps):
    t = i * dt
    I = np.random.normal(2.0, 2.0)  # Add some noise to the input current
    spiked = n1.step(I, dt)

    times.append(t)
    voltages.append(n1.v)
    if spiked:
        spike_times.append(t)

print(f"Number of spikes: {len(spike_times)}")

plt.figure(figsize=(10, 4))
plt.plot(times, voltages, label="membrane voltage")
plt.axhline(n1.v_threshold, color="red", linestyle="--", label="threshold")
plt.axhline(n1.v_rest, color="gray", linestyle=":", label="rest")
plt.xlabel("time (ms)")
plt.ylabel("voltage (mV)")
plt.title("Leaky Integrate-and-Fire neuron")
plt.legend()
plt.show()
