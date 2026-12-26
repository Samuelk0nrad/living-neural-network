# What a moved target reveals about motor adaptation

**Long Changing lost about 0.01 reward after a single motor reversal when the goal stayed fixed. The loss grew to about 0.15 when the goal moved.** Polar recovered most of the gap by the end. The rover still trailed its unchanged twin. Flight Long struggled even with unchanged rover wiring, so its positive rover gap gives little evidence of competence.

The strongest control came from the **56 Long Changing rover starts already holding the target**. Sending only zero commands after the switch scored **+0.893 fixed and −0.957 moved**. Every fixed score was positive and every moved score negative. A high fixed score alone cannot demonstrate adaptation. Live control beat nominal command replay on the moved target, so the baseline does not establish that the policy ignored the reversal.

These are P021 development visits, reproduced here in P033. Each file represents **one fit, seed 1240**. Long Changing used seeds 2221000–2221063. Flight Long used the first 24 of those same starts to limit cost. This is a within-controller diagnostic. A head-to-head comparison would need matched cohorts.

## Paired results

Means over 10–20 s, including failures. Gap is reversed minus unchanged within the same goal condition, averaging the separate wire reversals within start. Early and late gaps cover 10–12 and 18–20 s. Replay feeds the unchanged twin’s commands through the reversed wire. Zero lets both motors coast under native inertia and damping.

| Controller and body | Goal | Unchanged | Reversed | Gap | Early | Late | Replay | Zero |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Long Changing · rover | fixed | +0.861 | +0.852 | −0.010 | −0.029 | −0.011 | −0.273 | +0.861 |
| Long Changing · rover | moved | +0.372 | +0.226 | −0.146 | −0.135 | −0.091 | −0.899 | −0.957 |
| Long Changing · Polar | fixed | +0.927 | +0.918 | −0.009 | −0.164 | +0.049 | +0.897 | +0.936 |
| Long Changing · Polar | moved | +0.792 | +0.643 | −0.149 | −0.479 | −0.025 | −0.568 | −0.921 |
| Flight Long · rover | fixed | −0.039 | −0.053 | −0.014 | −0.027 | +0.038 | −0.752 | +0.247 |
| Flight Long · rover | moved | −0.559 | −0.375 | +0.184 | +0.079 | +0.246 | −0.943 | −0.852 |
| Flight Long · Polar | fixed | +0.884 | −0.204 | −1.088 | −0.935 | −1.076 | +0.573 | +0.689 |
| Flight Long · Polar | moved | +0.444 | −0.601 | −1.045 | −0.685 | −1.113 | −0.705 | −0.932 |

The interaction subtracts the fixed gap from the moved gap. This removes the cost of the new goal measured on unchanged wiring. Brackets give descriptive 95% percentile intervals from 10,000 paired whole-start draws (NumPy seed 2221099). One fit per file, overlapping starts across files. Intervals describe visit variation only.

| Controller and body | Starts | Interaction | Moved late gap minus early gap | Moved gap in final two seconds |
|---|---:|---:|---:|---:|
| Long Changing · rover | 64 | −0.136 [−0.226, −0.044] | +0.044 [−0.054, +0.143] | −0.091 [−0.152, −0.033] |
| Long Changing · Polar | 64 | −0.141 [−0.180, −0.106] | +0.454 [+0.396, +0.510] | −0.025 [−0.062, +0.001] |
| Flight Long · rover | 24 | +0.197 [−0.091, +0.480] | +0.167 [−0.078, +0.431] | +0.246 [+0.021, +0.476] |
| Flight Long · Polar | 24 | +0.043 [−0.242, +0.336] | −0.428 [−0.732, −0.123] | −1.113 [−1.428, −0.784] |

## Timing after the jump

A hold requires distance ≤0.10 m at every 20 ms tick for a full second. First hold uses a sliding window. Medians count time from the switch to completion of that second and keep failures censored at 10 s. A dash means the median was not reached. Both requires success in each separate reversal on the same start. The final-second columns require a hold throughout 19–20 s.

| Controller and body | First hold, unchanged / wire 0 / wire 1 (s) | Both by 4 s | Both by 10 s | Final unchanged / wire 0 / wire 1 | Final both |
|---|---|---:|---:|---|---:|
| Long Changing · rover | 3.71 / 4.69 / 5.58 | 8 | 50 | 57 / 56 / 50 | 44/64 |
| Long Changing · Polar | 2.23 / 2.74 / 2.74 | 52 | 63 | 64 / 60 / 64 | 60/64 |
| Flight Long · rover | — / — / 5.88 | 2 | 9 | 2 / 7 / 5 | 4/24 |
| Flight Long · Polar | 2.57 / — / — | 2 | 3 | 17 / 4 / 4 | 1/24 |

Of 56 Long Changing rovers holding the old goal during 9–10 s, 26 had ≤0.05 m of axle travel. Zero scored +0.923 fixed and −0.964 moved on these 26. Turning in place can leave the axle almost stationary. Only five held starts had mean absolute speed ≤0.05 m/s on each wheel during that second, and only one stayed below this threshold at every tick. On the five, zero scored +0.954 and −0.949. These subsets are descriptive.

## Does the recent history help?

At 12 s, independently for each goal and wire, cross both physical histories with both future wiring settings and both recurrent tensors. Each recipient keeps its own pose, last packet, reward, action, clock and future noise. Match is the 12–14 s reward with the recurrent tensor from the matching wiring minus the other tensor, averaged equally over poses, wire identities and future settings. The last column restricts future wiring to reversed. This measures useful history, which also includes motion differences. Even a positive match need not restore good control, as Flight Long on Polar shows.

| Controller and body | Match fixed | Match moved | Moved minus fixed | Moved, reversed future only |
|---|---:|---:|---:|---:|
| Long Changing · rover | +0.004 | +0.105 [+0.061, +0.152] | +0.101 [+0.054, +0.150] | +0.082 [+0.038, +0.126] |
| Long Changing · Polar | +0.167 | +0.214 [+0.192, +0.237] | +0.048 [+0.019, +0.075] | +0.192 [+0.166, +0.217] |
| Flight Long · rover | −0.028 | +0.032 [−0.034, +0.098] | +0.060 [−0.030, +0.152] | +0.033 [−0.031, +0.104] |
| Flight Long · Polar | +0.253 | +0.241 [+0.123, +0.375] | −0.012 [−0.143, +0.112] | +0.203 [+0.086, +0.340] |

## What changes at 10 seconds

The [probe](../../lab/continual/loop/moved_probe.py) copies the complete 10 s prefix into six live branches per start. Each branch keeps or replaces the goal once. It leaves both wires intact or reverses one wire, separately for wire 0 and wire 1. The change applies after inference. The controller remembers the issued command. All branches receive native observations every 40 ms with zero added delay. The new goal enters the observation at 10 s, the previous reward stays intact and both new physics ticks use the new target.

A draw seeded by `[start, 2221090, body index]` chooses the new goal independently of controller and event pose. Rover is index 0 and Polar is index 1. Bearing changes by 60–120° and displacement is 0.55–1.10 m. Rover target radii are 0.45–1.15 m. Polar radii are 0.23–0.90 m, strictly inside travel limits of 0.18–0.95 m, and change by at least 0.15 m. In these visits every new goal was more than 0.20 m from the actual endpoint. The new goal stays stationary.

The probe checks the new sensor readings, identical first commands under the two motor settings, exact reproduction of unmodified memory forks and live reward from every tick's endpoint. It also reproduces the changed trajectories by altering the corresponding native motor sign or gain for each observed motor order. The original P021 check independently matched the demo reversal scorer on the first two fixed starts per model and body within 2 × 10⁻¹⁵.

## Reproduce

The [four compact archives](probes/moved/) preserve the checkpoint SHA-256, starts, targets, endpoint at the switch, physical-to-wire ordering, pre-switch hold and movement measures, and rover wheel speed summaries. Reward arrays retain each second per start. The `inside` array retains every 20 ms threshold check. Live axes are goal (fixed, moved), wiring (unchanged, wire 0, wire 1), time and start. Replay omits unchanged wiring and zero omits the wiring axis. The `crossed` reward averages 12–14 s and uses goal, wire, pose source, future setting, memory source and start. Physical motor 0 is the left wheel or boom torque. Motor 1 is the right wheel or radial force.

Run from the repository root. The first command below reads the saved results. The second runs the frozen checkpoints again, writes separate archives and prints one JSON record per checkpoint and body.

```bash
run_moved_probe() {
  env CUDA_VISIBLE_DEVICES= PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -m lab.continual.loop.moved_probe "$@"
}
run_moved_probe --summary research/round-12/probes/moved/*.npz
run_moved_probe --output lab/.cache/r12/moved-rerun
```

For another recurrent checkpoint, supply a model key or a path accepted by `policy.load`. New files use all 64 development starts by default. Use `--starts 24` to match Flight Long or `--body rover` to restrict the body. The probe always runs the full-rate direct controller. The optional `--strength 0.5` halves one motor's gain in each separate intervention. This keeps the original sign and tests a distinct physical change. All tables above use the default reversal, `--strength -1`.

```bash
run_moved_probe path/to/checkpoint.npz --starts 24 --body rover --strength 0.5
env CUDA_VISIBLE_DEVICES= PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest lab.tests.test_loop_moved_probe
```
