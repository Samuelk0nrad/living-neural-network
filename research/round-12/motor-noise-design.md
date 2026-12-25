# Does each motor need a fresh random input?

Recorded 23 December 2026 before running the [paired comparison](motor-noise.md). This is an exploratory test of an earlier interface choice. It changes no learned weights and introduces no new policy.

## What suggested the test?

In one exploratory cart-and-pole visit, the Changing model trained from seed 201260 scored +0.338894 using the ordinary clock. On start 460000, calling `Stream.receive` independently every 40 ms instead gave +0.500819. The two versions sent commands at the same times. The independent calls also drew new motor inputs twice as often. A different sequence can divert an unstable system onto a very different trajectory. A single visit cannot establish that the higher rate is better.

The [shared cell](architecture.md) starts all motor columns in the same state and processes them with identical weights. If they always receive identical inputs, they will keep issuing identical commands in exact arithmetic. Each column receives feedback about its own previous issued command, but that cannot create an initial distinction. Different random inputs give the columns a way to distinguish themselves while keeping their ordering arbitrary. These inputs are internal to the controller. They do not add noise to the physical motor commands.

There are at least two reasons to keep randomness. A **single persistent draw** per wire could suffice to break symmetry. **Repeated draws** could serve another purpose, such as encouraging movement that reveals the consequences of earlier commands. Changing the draws can also interfere with a learned use of their timing. This intervention alone cannot separate those mechanisms.

## Paired input schedules

[Online training](../../lab/continual/loop/online.py) and the [ordinary evaluation clock](../../lab/continual/loop/rhythm.py) use one draw per motor across both packets in each 80 ms cycle. Draws are independent uniform values between −1 and 1. We keep the actions, measurements and feedback on the full 40 ms clock in all conditions. Only the random input changes. The model still proposes each command from its current recurrent state.

| Input | What the recurrent cell sees |
| --- | --- |
| 80 ms | The ordinary independent draw for each motor at every cycle boundary, repeated at the midpoint. |
| 40 ms | Exactly the same boundary draws and a new independent draw for each midpoint. |
| 160 ms | The ordinary draws at 0, 160, 320 ms and so on. Hold each for four readings. |
| Fixed by wire | Keep the very first 80 ms vector for the entire visit. Each new life has a fresh vector. |
| Zero | Replace every random input by zero. |
| Shared at 80 ms | Repeat the ordinary first wire's value on every motor. All wires retain the correct marginal distribution and refresh rate. |

For each life, reserve the first 250 vectors in its [ordinary random stream](../../lab/continual/loop/policy.py) for cycle boundaries and the next 250 for midpoints. Reserve the full sequence even where a schedule discards most of it. This keeps every coincident refresh paired by physical time. The 40 ms intervention has the same draw distribution as the exploratory version, but it does not interleave new draws into the boundary sequence. It still changes both temporal correlation and the actual sequence seen by the model.

## What stays fixed?

* Use the twelve Direct and Physics online fits 1240–1251 from the [online comparison](online-design.md). Include the twelve [Mixed goal continuations](utility-design.md) 201260–201271 in that order. The latter have separately trained parents. All comparisons are within a checkpoint.
* Use eight starts per block beginning at 730000 plus eight times the zero-based block index. Keep starts, physical conditions and random draws paired across treatments. Use all seven main and four additional bodies, each with ordinary actuation and with 40 ms motor lag.
* Each 20 s visit has 500 actual observations and commands. The first call uses normalized elapsed time 1 and subsequent calls use 0.5. The price is always 0.25. With motor lag, begin with a pending zero command and apply each issued command on the following 40 ms interval.

## What counts as evidence?

Contrast the mean reward in each condition with the 80 ms reference for the same trained file. Average starts, bodies and both timings within a training block. Use the [existing paired block procedure](confirmation.md) for descriptive 95% intervals and the number of positive differences across twelve blocks. Report the seven main bodies, four additional bodies and a separate split of all eleven by motor count. The two partitions overlap. No acceptance criterion or live default changes follow from this exploratory study.

Also report early and late reward, failures, squared command magnitude, the size of the within-cycle change in command and the simultaneous spread across wires. Spread is the maximum minus minimum command on one reading. Plotting or averaging it across time must retain the individual life as the unit of measurement. A low spread can be appropriate for a particular action. Zero spread on every reading would preclude differential control. We report the peak to detect departures from symmetry including numerical effects. On a single-motor body, Shared must reproduce the complete 80 ms reference exactly.

The [runner](../../lab/continual/loop/motor_noise.py) saves each model's identity, schedule definitions, starts, clock, per-life measurements and a digest of every command and 40 ms reward in each group of eight visits. The replay compares all measurements and digests exactly. It also checks the reference against the independent full-rate [streaming evaluator](../../lab/continual/loop/streaming.py), including its call counts and all eight recorded fields. The request output is logged for that check. It never gates a reading in this study.

## Reproduce

Use the [NumPy environment](reproduce.md) from the repository root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m unittest lab.tests.test_loop_motor_noise
.venv/bin/python -W error -m lab.continual.loop.motor_noise --replay --jobs 6
```

In a checkout with the trained files and no recorded visits, use `--evaluate --resume` in place of `--replay`. Select one block with `--fits 1240` or one controller with `--cases physics`. The output is stored in `research/round-12/motor-noise/trials`.
