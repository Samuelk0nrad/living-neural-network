# Round 10 · What happens when the evidence is misleading?

[Protocol](protocol.md) · [Confirmation plan](confirmation.md) · [Cable visits](../../lab/continual/trust/stress.py) · [Interventions](../../lab/continual/trust/scenes.py) · [Tests](../../lab/tests/test_trust_stress.py)

Every method drives itself on cable mechanics withheld from training.
Each visit has a copy with the scheduled change postponed until after
the visit. Both get the same initial world, goal, motor delay and
offered commands. A difference in behavior after a single false reward
can therefore be traced to that observation. A change of command
can help or harm. We measure both the reaction and what it costs.

## What stays the same

- Each fit has two new layouts, three sensors with four motors and
  seven sensors with three motors. Per layout there are 128 scheduled
  visits and 128 matched clean copies. The simulator samples motor
  delays of 20 or 60 ms in pairs. Report both delay counts.
- Each visit lasts 128 decisions or 10.24 seconds. The command menus
  alternate between 19 and 21 options, for 2,560 proposals per visit.
  At every decision the controller sees two forecasts per option and
  executes only the next 80 ms. Each copy then receives its own sensor
  readings and reported reward. The underlying score never enters the
  controller separately.
- The random stream is `[fit, 10021, layout]`. Each method receives
  the same draws. The same candidate commands are offered to each
  pair of scenarios and their clean copies, including after their
  responses diverge. The event occurs during decision 16 through 35
  inclusive, sampled within each pair and counted from zero. The
  controller has already committed the command when the event occurs.
- Every fit and method therefore runs 256 scheduled visits and 256
  clean controls. Across twelve fits the total per method is 3,072
  scheduled visits plus 3,072 controls, or 786,432 decisions including
  controls. The repeated states, paired world copies and decisions
  within a visit are dependent. Compare methods within each fit,
  using twelve independent training seeds for uncertainty.

## Intervention labels

The numeric IDs index `stress.NAMES`. The table gives counts for one
layout and training seed, excluding the clean copies.

| ID | Name | Visits | Scheduled event |
| ---: | --- | ---: | --- |
| 0 | `outlier` | 16 | Report the reversed goal's reward once. The true goal stays put. |
| 1 | `reversal` | 16 | Reverse the hidden goal and keep it there. |
| 2 | `sensor-blip` | 8 | Offset one observed sensor once. |
| 3 | `sensor-shift` | 8 | Keep the same sensor offset for the rest of the visit. |
| 4 | `motor` | 8 | Reduce one motor's gain to 5–45% of its previous value. |
| 5 | `gravity` | 8 | Add a random acceleration to the existing gravity. |
| 6 | `noise` | 8 | Add noise with standard deviation 0.30 to twelve reported rewards and clip them to the simulator range. |
| 7 | `drift` | 8 | Move the goal to its opposite over twelve steps. |
| 8 | `center` | 24 | Keep the centered goal unchanged. |
| 9 | `shifted` | 24 | Keep an offset goal unchanged. |

Center and shifted serve as checks with no physical change. Their
trajectories must agree with the corresponding clean copies throughout.
For noise, outlier and the sensor interventions the controller may be
misled, while the simulator still scores the actual goal and motion.
Weak motors and gravity change the physical dynamics. Drift and reversal
change the objective. Comparing their returns to the clean copies includes
the effect of changing the world or the goal itself.

## When could the controller tell?

For each outlier and reversal pair the first surprising reported reward
is identical. The observations for a transient and persistent sensor
offset also start out identical. We check the prefixes for these 24
pairs per layout and check each scheduled visit against its clean copy.
As long as earlier observed readings and reports match, the histories,
proposed commands, menu forecasts, scores and chosen indices must match
exactly. A mismatch fails the run.

Write `e` for the event decision. The first possible reaction is at
`e + 1`. On the paired surprises the first possible distinction between
a transient and persistent event is at `e + 2`. A hidden difference may
remain invisible for longer. Each visit records the first **action**
that can see an unequal preceding reading or report.

- `signal` compares the scheduled world with its clean copy.
- `evidence` compares the two paired surprises with each other for
  IDs 0–3. Otherwise it uses the clean comparison.
- The sentinel 128 means that no action saw a distinction in time.
  `signal_n` and `informative` count the visits with an observable
  difference in each comparison. `visible1` counts those where the
  next action already differed in available evidence versus clean.
  A measurable difference alone does not establish that the agent
  inferred why it happened.

The controller receives none of these markers. They are computed
outside the model from the observed paths. Prior-only must choose
exactly the same commands as its own clean copy under all reward-only
changes, including hidden goal changes.

## How to read the measures

All reward measures are means per decision. All windows have fixed
length, and each eligible visit counts equally. Higher reward is better.

| Summary field | Measurement |
| --- | --- |
| `true`, `reported`, `clean` | Mean true reward, mean feedback actually received and mean true reward on the clean copy over 128 choices. |
| `pre` | True reward over the eight commands immediately before the event. |
| `report_error` | Mean absolute difference between reported and true reward over the twelve observations beginning at the event itself. It includes a one-off error at `e`. |
| `post`, `post_reported`, `post_clean` | The 64 actions from `e + 1` through `e + 64`. |
| `early`, `early_clean` | First eight actions from `evidence`, using the same positions on the clean copy. |
| `late`, `late_clean` | The 32 actions from `e + 32` through `e + 63`, over all visits in the group. |
| `late_paired`, `late_paired_clean` | Late reward only on visits eligible for the early comparison. |
| `recovery`, `recovery_clean` | Late paired reward minus early reward for each eligible visit and its control. |

The early window must finish before the late one begins. `early_n`
counts eligible visits. Missing early or paired means are recorded as
`null`. In particular the unchanged goal controls have no distinguishing
evidence. Subtracting `recovery_clean` from `recovery` describes how
much more reward improved than on the matching unperturbed paths.
An increase can reflect a bad start, so check the early and late levels
as well. The benchmark cannot establish the exact moment at which the
network recognized an event.

### Reactions to false feedback

For `outlier`, `sensor-blip` and `noise`, compare each controller to
itself on identical physics with the corruption removed.

| Field | First possible response at `e + 1` | First eight responses through `e + 8` |
| --- | --- | --- |
| Behavior | `change1` is the fraction of visits choosing a different command. | `change8` is the fraction of commands that differ. |
| Cost | `cost1` is clean minus scheduled true reward. | `cost8` is the mean of this signed difference over eight actions. |
| Harm | `harmed1` is the fraction of all visits that changed command and earned less. | `harmed8` is the fraction of all visits with at least one changed action and lower mean true reward. |

Positive cost means lost reward. An action difference can also help.
Only the first response compares the commands at the same underlying
physical state with certainty. Later behavior can compound earlier
divergence. For dynamics or objective changes these same fields measure
the consequence of a real change and should not be read as false alarms.

## Reproduce and inspect

The selected source and post-training weights must be present. Use
the optional PyTorch environment from the [pilot](switch.md#reproduce-the-pilot).
An isolated smoke test uses 16 scheduled rows per layout, stream 10022
and a separate folder per device. It never uses the registered evaluation
worlds. The following commands run unit tests, the isolated comparison and
then the full comparison for the baselines and three primary methods.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=.
gpu=lab/.cache/r7/env/bin/python
cases="original prior fixed recent fit-cross switch-value sequence-value relative-regret"
"$gpu" -W error -m unittest lab.tests.test_trust_stress
for device in cpu cuda
do
  "$gpu" -W error -m lab.continual.trust.stress --device "$device" --smoke --inits 1000 --cases $cases --resume
done
"$gpu" -W error -m lab.continual.trust.stress --device cuda --cases $cases --resume
```

The smoke runs on fit 1000 matched exactly across CPU and CUDA on all
eight methods. Per device the comparison included 256 scheduled visits,
256 clean copies, 1,240 checks on indistinguishable pairs of surprises
and 16,448 checks against clean prefixes. The separate unit test replays
a complete cable visit with the single-controller NumPy implementation.
Smoke data are excluded from confirmation.

Full records live in `lab/.cache/r10/stress/<fit>/<case>.npz` with
matching JSON metadata. The metadata includes the controller and base
fingerprints, the stream, the two world and proposal fingerprints,
the raw array digest, coverage and summaries. The arrays store true,
reported and clean reward, both action indices, layout, delay in
milliseconds, event kind and time, and both evidence markers. Loading
checks the weights, raw records, schedule and recomputed summary. An
inspection needs NumPy and the saved files.

```python
from lab.continual.trust import stress

data, record = stress.load(1000, "original")
print(record["coverage"])
print(record["summary"]["by_kind"]["outlier"])
print(stress.summarize(data, layout=1, delay=60))
```
