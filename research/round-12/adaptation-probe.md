# When the body changes during a visit

**Flight Long and Persistent retain useful information about which rotor weakened. Neither consistently restores the unchanged drone’s reward.** This is a development check of frozen Long Changing, Flight Long and the Persistent pilot, all fit 1240. The eight initial starts (2211000–07) suggested recovery for Persistent on the raw drone. Its last-second reward gap was +0.028 after an initial −0.127. That pattern reversed on the next 32 starts (2211008–39), reported separately below. These starts test variation in visits, with only one training seed.

## Paired visits

At 2 s one twin loses 25% of **left rotor maximum thrust** on the raw drone, 50% of **left wheel maximum speed** on the rover, or gains viscous damping **from 2 to 6 per second** on the tracker. Each change persists through 6 s. The rotor law scales force including its offset, so neutral commands still produce thrust. The tracker adds acceleration proportional to velocity at each 20 ms tick. These changes apply only to individual test bodies. No sign, target, scoring rule or sensor changes. The tracker target continues moving as usual. The visits end before any target jump.

Every pair has identical 40 ms readings, commands and rewards through the prefix, identical state at the event and the same first command after it. Both calls per 80 ms cycle are enabled, with zero motor delay. **Live − replay** compares live control against the unchanged twin's commands played on the altered body from the same 2 s state. It measures the value of reacting to new evidence. Ordinary feedback alone could produce that gain.

At 4 s the probe copies **each** twin's physical state and tests both future physical laws with each twin's recurrent state. Only the recurrent tensor is transplanted. The last packet, reward, action, clock and future noise remain the recipient's. **Match** is the 4–6 s reward advantage of memory from the corresponding physical law over memory from the other law, averaging equally over both poses and laws. Wins count starts with positive match. Every unchanged fork reproduces its live continuation exactly. The memories also encode different motion histories, so the intervention cannot establish explicit parameter estimation.

## Fresh 32-start check

Nominal and shifted are mean rewards over 2–6 s. Each gap is shifted minus nominal. First covers 2–3 s and last covers 5–6 s.

| Controller | Body | Nominal | Shifted | Gap | First gap | Last gap | Live − replay | Match | Wins / 32 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Long Changing | Drone | −0.7890 | −0.8257 | −0.0366 | −0.0211 | −0.0288 | +0.0335 | +0.0173 | 19 |
| Flight Long | Drone | +0.4096 | +0.1764 | −0.2332 | −0.1001 | −0.3281 | +0.9678 | +0.0627 | 24 |
| Persistent | Drone | +0.4633 | −0.0003 | −0.4635 | −0.1732 | −0.6735 | +0.7851 | +0.0896 | 22 |
| Long Changing | Rover | +0.3674 | +0.3121 | −0.0553 | −0.0296 | −0.0941 | +0.1880 | −0.0269 | 11 |
| Flight Long | Rover | +0.2705 | +0.2102 | −0.0602 | −0.0530 | +0.0092 | +0.1804 | +0.0317 | 20 |
| Persistent | Rover | −0.0250 | −0.1184 | −0.0934 | −0.0078 | −0.1707 | +0.1453 | −0.0193 | 14 |
| Long Changing | Tracker | +0.9841 | +0.9808 | −0.0033 | −0.0023 | −0.0057 | +0.5361 | +0.0008 | 26 |
| Flight Long | Tracker | +0.9815 | +0.9787 | −0.0028 | −0.0057 | −0.0019 | +0.5372 | +0.0009 | 21 |
| Persistent | Tracker | +0.9800 | +0.9775 | −0.0025 | −0.0024 | −0.0030 | +0.5366 | +0.0011 | 26 |

Flight Long and Persistent both beat drone replay on 32/32 starts. Their shifted rewards rose from −0.026 to +0.303 and −0.053 to +0.024 respectively, while their unchanged twins improved faster. Post-event crashes for nominal, shifted and replay were 6, 16 and 94 for Flight Long and 5, 22 and 95 for Persistent. Long Changing was already near the reward floor with 66 nominal crashes.

At 2 s, 11 Flight Long and 4 Persistent drones were already down. On the 20 starts where both were flying, Flight Long partly closed its deficit (−0.137 first to −0.093 last, 1 to 3 crashes). Persistent fell further behind (−0.222 to −0.747, 1 to 12 crashes). This sensitivity check selects on pre-event behavior. The full panel above retains every start.

## Does the correction switch sides?

In an exploratory repeat on these same 32 starts, only the right rotor weakened. At the unchanged twin’s 4 s pose, swap in the recurrent state from each weakened twin. Before any new physical response, compare the next **left minus right** motor command with the original. A compensating change raises this difference after left weakness and lowers it after right weakness. The commands below are decoded after inference, before the physical loss.

| Controller | Change after left weakness | Change after right weakness | Both directions correct | Right-side memory match |
|---|---:|---:|---:|---:|
| Long Changing | −0.042 | +0.305 | 3/32 | +0.003 |
| Flight Long | +0.752 | −0.540 | 25/32 | +0.040 |
| Persistent | +0.484 | −0.656 | 25/32 | +0.124 |

This supports a side-specific response carried by memory. Rover results vary by checkpoint. All trackers stayed close to the moving target, with a large live advantage and very small memory effects. These results leave general adaptation across bodies unresolved.

## Reproduce

The [pilot, follow-up and mirrored results](probes/adaptation/) retain the paired measurements for every start. Run from the repository root. The [probe](../../lab/continual/loop/adaptation_probe.py) prints one JSON record per checkpoint and body. For another set of frozen weights, call `measure(net, name, seeds)` and then `summary(result)`. The mirror calculation uses `rotor_change[:, 0, 0] - rotor_change[:, 0, 1]` on the unchanged pose for each side. Count the paired starts with a positive left condition and a negative right condition.

```bash
run_probe() {
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python -m "$@"
}
run_probe lab.continual.loop.adaptation_probe
run_probe lab.continual.loop.adaptation_probe --follow-up
run_probe lab.continual.loop.adaptation_probe --follow-up --mirror
run_probe unittest lab.tests.test_loop_adaptation_probe
```
