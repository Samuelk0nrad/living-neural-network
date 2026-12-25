# When should the network keep what it has learned?

Recorded on 23 December 2026 after the [changing-goal pilots](preference-design.md) and before training either schedule below or running their simulator visits. The earlier [independent goal study](utility-design.md) has its own criteria. This experiment reuses its twelve parent models and asks a separate question.

## What suggested this test?

An exploratory probe used the fixed-goal pilot BD and the changing-goal pilot BE, both descended from the same seed. On five generated families with sixteen starts each, we removed the recurrent state just before the first feedback showing a hidden reversal at ten seconds. BD's mean reward over the next ten seconds rose from +0.541 to +0.656. BE's fell from +0.633 to +0.608. When the goal stayed fixed, both benefited from keeping their history in the next two seconds. A repeat on fresh starts after a twenty-second stable period also found that keeping the history helped BE and hurt BD in the first two seconds after reversal. These were exploratory checks at zero lag with one training seed, using separate batches beginning at 6901700 and 6902700. They motivated the formal test below.

The [existing simulator](../../lab/continual/loop/practice.py) gives an eligible changing-goal life exactly one hidden redraw between event indices 20 and 54 out of 80. The model might learn when a change is likely or that a second change is impossible. Wang and colleagues found that a recurrent agent with frozen weights at test adapted its effective learning rate to changes in the volatility of bandit payoffs ([Fig. 3](https://gwern.net/doc/reinforcement-learning/meta-learning/2018-wang.pdf#page=4), [published study](https://doi.org/10.1038/s41593-018-0147-8)). That result motivates varying the training experience. It does not establish that the same idea improves movement under unfamiliar mechanics.

## One change to practice

Start from the physics-pretrained online parents 201260–201271. Train all weights for another 3,072 updates on 64 lives of 80 events, each lasting 40 ms. Keep the same learning rate, optimizer, wire layouts and loss as the Changing treatment in the [goal study](utility-design.md). Use stream 810000 + the initialization seed, matched within each block. No model changes, reset signal, new input or separate estimator.

For both treatments draw an unobserved two-coordinate offset uniformly in [−0.8, 0.8] on 60% of lives. Other lives have zero offset throughout. For eligible lives, the first event always uses the initial offset. Match the sequence of possible replacement offsets by redraw number, the body, commands drawn for training probes and all unused random draws. A policy can still choose different actions and reach different states.

| Treatment | Hidden changes during an eligible life |
| --- | --- |
| Single | One redraw at a uniformly selected event from 1 to 79. |
| Hazard | An independent chance of 1/79 at each event from 1 to 79. |

Both have one expected redraw per eligible life and the same marginal probability of a change at each event. Only Hazard includes eligible lives with zero changes or more than one. The conditional probability of another change given the history differs by design. The archived Parent, Fixed and Changing checkpoints provide context. Their training streams, experience or duration differ. The matched comparison is Hazard versus Single.

## Two kinds of visit

All five models issue a continuous command every 40 ms. They receive the same complete stream of readings, their own prior motor values and scalar feedback. Each visit uses either immediate motors or a 40 ms delay with zero initial command. Record both lags separately.

1. **Ordinary control.** Run each of the eleven native bodies for 20 seconds on eight starts per fit, beginning at 620000 + 8 × block, where block starts at zero. Report reward on the seven main and four additional bodies, as well as falls and crashes for each lag.
2. **Hidden goals.** Use eight independently drawn bodies per family and fit in slide, lattice, rotors, contact and cable. Each has five sensors and three motors. Use [the existing generator](../../lab/continual/worlds.py) with two physical ticks per reading. Family index j in block i uses batch seed 621000 + 5i + j. Its eight motor noise seeds begin at 622000 + 8 × (5i + j). The score uses the first two unlabelled readings in the generator's coordinate system and the [existing reward function](../../lab/continual/goals.py). The network receives neither the target nor a marker when it changes. These visits score endpoints every 40 ms. Their averages need not equal the historical reversal score measured every 20 ms.

Draw A by choosing each coordinate independently from −0.45 and +0.45. Draw B and C independently and uniformly on [−0.72, 0.72] per coordinate. Reuse these values across treatments and timings.

| Scenario | Before assessment | At assessment |
| --- | --- | --- |
| Early | A | Switch to −A at 1.6 s |
| Stable | A | Keep A at 10 s |
| Reversal | A | Switch to −A at 10 s |
| Redraw | A | Switch to B at 10 s |
| Settled | C, then A at 5 s | Keep A at 10 s |
| Repeated | C, then A at 5 s | Switch to B at 10 s |

Stable, Reversal and Redraw fork the same physical and neural history. Settled and Repeated share their own history. Redraw and Repeated have identical final targets and final changes but can reach different states. A difference between those two histories cannot isolate a mechanism for detecting changes.

## Which part of the history matters?

At assessment the model first issues a command unaware of any change. Clone the physical state, queued command and controller after that command has acted for one interval. In one copy erase **only** the recurrent tensor immediately before the first new feedback reaches the model. Keep the previous reading and reward, last issued command, elapsed time, motor noise, random stream and the next real packet unchanged. This intervention discards information about mechanics and control as well as any remembered goal. It is an oracle diagnostic and is never part of the controller.

Measure mean reward in the first two seconds, the next two seconds and the full four seconds from the assessment boundary. Include the first physical outcome in both copies. Verify the first 40 ms score agrees exactly between the copies, and the first 80 ms with delayed motors. The changed command can first affect the body only after those intervals. Report intact minus erased reward. A benefit of intact history is evidence that retaining state helped in that scenario. It does not tell us what the state represented.

## Decision and replay

The two primary tests compare **Hazard minus Single** on intact four-second reward for Repeated and Stable. Weight the five families, two motor timings and eight starts equally within each training block. Apply the [paired criteria](confirmation.md) to these two tests together. Resample twelve training blocks 20,000 times with seed 12009. Require positive mean and lower 95% limit, at least ten paired improvements and a Holm-adjusted one-sided sign test below 0.05. A non-significant difference cannot establish that stable control was preserved. Other contrasts, the memory interventions, the shorter windows and native control are descriptive. No result here changes the installed controller.

Use the [Round 12 environment](reproduce.md). On a fresh checkout with the goal study parents and context checkpoints, train and evaluate with the following commands. Training keeps recovery state below `lab/.cache/r12/fits`. Only the two new endpoints per fit and the five trial archives per fit belong in `research/round-12/volatility`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
python -u -m lab.continual.loop.volatility --train --resume --cases single hazard
python -u -m lab.continual.loop.volatility --evaluate --resume --jobs 8
```

For existing files, the following commands check provenance, repeat the visits and compare all stored measurements to absolute tolerance 10⁻⁸. Replay never writes trial files. Restrict any command to one block with `--fits 201260` or to particular treatments with `--cases`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.volatility --replay --jobs 8
.venv/bin/python -c 'from lab.continual.loop import volatility as v; print(len(v.validate()), v.summary()["tests"])'
```

### Recheck the exploratory memory finding

The following Python code reconstructs the two pilot reversals in memory with the same simulator function. The first pair of numbers per model covers ten seconds starting at ten seconds. The second covers two seconds starting at twenty seconds. Each pair lists intact state followed by erased state. These samples stay out of the twelve-block comparisons.

```python
from pathlib import Path
import numpy as np
from lab.continual.loop import volatility as v
from lab.continual.loop.policy import load

for pilot in ("bd", "be"):
    net = load(Path("research/round-12/development") / f"pilot-{pilot}" / "step-3072.npz")[0]
    for base, late, window, field in ((6901700, 250, 125, "mean"), (6902700, 500, 50, "first")):
        visits = []
        for j, family in enumerate(v.FAMILIES):
            seed = base + j
            starts = range(seed * 100, seed * 100 + 16)
            visits.append(v.hidden(net, family, seed, starts, 0, events=(40, 125, late), window=window))
        values = np.stack(visits)[..., v.FIELDS.index(field)].mean((0, 3))
        print(pilot, base, field, values[v.SCENARIOS.index("reversal")].round(4))
```
