# Does the controller change what it does when only the purpose changes?

Recorded on 23 December before collecting these visits. The [goal study](utility-design.md) changed the location that earns reward. The [external study](external-design.md) also changed the simulator, body, sensor conventions and tasks. Here we hold the mechanics fixed and change the shape of the reward. All [measurements](purposes.md) are descriptive. No model selection, training or deployment decision uses them.

## What stays fixed

Use the twelve existing goal-study blocks 201260–201271. Each block contains Parent, Visible, Fixed, Changing and Mixed. Each file acts with frozen weights throughout every visit. All five controllers receive five anonymous sensor readings and the preceding scalar feedback, starting from zero feedback. Each sends three motor values every 40 ms. The command reaches the motors immediately or after one packet. Run 200 packets per visit, eight seconds in total.

Use slide, lattice, rotors, contact and the held-out cable, in that order. For zero-based block index *b* and family index *f*, let *j* = 5 × *b* + *f*. Draw a batch of eight independent lives with world seed 861000 + *j*. Draw any motor randomness with eight consecutive seeds from 862000 + 8 × *j*. The target stream uses 863000 + *j*. Every model, motor delay and purpose starts with the same bodies, wiring, observations and target for those lives. Both motor delays use the same draws. The model's own random input renews every two packets.

Each condition begins from a fresh copy. The first command must be identical across purposes and delays for given weights. Body measurements must agree across purposes through the first packet, and also the second packet with delayed motors. After that point the physical trajectories can diverge because actions respond to feedback. Record fingerprints for the initial conditions, commands, early observations and full traces. The controller never receives a goal, signal label, delay, physical state or score for an alternative purpose.

## What changes

Draw each target coordinate independently from −0.45 and +0.45. Let *x* be the first two observed readings and *t* this fixed target. The original [score](../../lab/continual/goals.py) at distance *d* is 2 / (1 + (*d* / 0.6)²) − 1. Compute all five scores after each movement. Send exactly one back as feedback, or send zero throughout the muted condition.

| Purpose | Feedback | Comparison signal |
| --- | --- | --- |
| Seek | Score the distance from *x* to *t*. | Reflect |
| Reflect | Seek the opposite point, −*t*, using the same rule. | Seek |
| Avoid | Negate the Seek score at the original point. | Seek |
| Ring | Score the absolute difference between the distance to *t* and 0.75. | Seek |
| Combined | Half the difference between Seek and Reflect. Approach *t* and stay away from −*t*. | Seek |

The last three formulas were absent in the goal-study training. Reflect controls for a different point with a familiar formula. Changing the formula also changes feedback gradients, scale and difficulty. A successful response could come from following local reward changes without recognizing a task or building a physical model.

The idle reference sends zero commands. The random reference sends independent uniform commands in [−1, 1] on each packet using a separate stream per life. Both use the same worlds, targets and delays. Neither reads feedback. We run each once per delay and reuse the resulting scores across feedback rows.

## Interpretation

Score every trajectory under **all** five objectives. For one column at a time compare the return when the model receives that objective with the return when it receives the comparison signal above. On the same objective also compare with muted feedback, idle commands and random commands. A gain over a conflicting signal may merely show that the conflict was harmful. Look for an advantage over muted feedback and the movement baselines too. Compare Changing and Mixed with Visible on how much the appropriate feedback helps relative to muting it.

Report the first four seconds, last four seconds, full visit and breakdowns by family and motor lag. Weight each start, family and lag equally within a training block. Compare paired block means, including the number of positive changes among twelve runs and descriptive 95% percentile intervals over 20,000 paired resamples with seed 12009. The objectives and baselines reuse trajectories. Neither visits nor time steps are independent training runs. No new significance threshold applies.

Check distances to both points and absolute ring error. For Combined, compare its trajectory with Seek feedback on the same pair of points. Count time within 0.6 of the intended point, time at least 1.2 from the reflected point and time satisfying both criteria together. These correspond to an approach score of at least zero and a reflected-point score of at most −0.6. We chose the larger clearance before any formal visits because the two points lie about 1.27 apart. A clearance of 0.6 would follow automatically from reaching the first point's 0.6 neighborhood. A good Seek trajectory may still satisfy both constraints already. For Avoid, inspect time on a simulated boundary. Reaching a wall can pay well without demonstrating foresight. A score of the same size on another objective need not represent the same skill.

## Reproduction

Use the lightweight [NumPy environment](reproduce.md). Starting from the archived goal-study models, collect only in a checkout without previous purpose visits or use the resume flag to validate and reuse completed blocks. Replay reads the archive and checks every array and trace fingerprint without writing to it.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
.venv/bin/python -W error -m lab.continual.loop.purposes --evaluate --resume --jobs 6
.venv/bin/python -W error -m lab.continual.loop.purposes --replay --jobs 6
```

Add `--fits 201260` to either command for one complete training block. Files live in `research/round-12/purposes/`.
