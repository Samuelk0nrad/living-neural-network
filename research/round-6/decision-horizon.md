# Does a better two-step choice solve flight and balance?

The quadcopter provides almost no immediate feedback on command quality. On states in which it was flying, a perfect judge of the next 200 ms would improve the old controller's mean reward by only **0.00042**. Over a second the best command from the very same menu can improve the old choice by **0.16195** when both get the same eight following commands. The cart has both a short-term ranking problem and a delayed control problem.

This is a diagnostic on development cases. It changes no training labels, model weights, candidate policy, or decision schedule. A perfect judge here gets to see the simulator outcomes of the 25 offered commands. Its advantage measures local opportunity for this action set, not a bound on complete visits.

## Method

- Compare centered motion against `reached_branches.fit(init, "future", zero=True, strength=60)` with `full-slope` calibration. Each fit uses four different simulation seeds. Fits 330, 331 and 332 correspond to seeds 43000–43003, 43004–43007 and 43008–43011. All 48 visits use the original centered controller for 200 decisions, with eight initial random commands and 15% exploration thereafter.
- Before inspecting rewards, evenly space 12 samples by rank among the planned decisions that have ten commands left including the decision itself. At each sample record both frozen controllers' choices from identical anonymous sensor and reward histories. The menu contains zero, 12 random commands and their negatives. Both controllers normally score each command as if repeated twice but execute only the first step before reconsidering.
- Finish the visit before simulating any alternatives. Clone the paused body and its random state for every command. Compare mean reward over 2, 5 and 10 decisions, equivalent to 200 ms, 500 ms and one second. In the main comparison hold the proposed command for two decisions and append **the same eight recorded commands** to all 25 branches.
- In one control change only the first command and append the remaining nine. The old command must reproduce every one of the ten measured rewards exactly. In another control hold the proposal twice and let a private copy of the old controller replan from its branch's readings, using the same random exploration draws and menus for decisions 3–10. Every branch must reproduce the first two rewards of the main comparison.
- A start is called active if the body was outside its recovery countdown just before the proposal. This flag is used solely to group results afterwards. A countdown can expire inside a branch. No simulator state, future command or alternative outcome reaches the live controller. Development workers use 576 matched starts and 14,400 alternative sequences for each continuation.
- All differences use reward per decision. **Short loss** is the longer-horizon best score minus the best longer-horizon score available among the two-step winners. Ties within `1e-12` favor the short horizon. A costly miss loses at least 0.05 on the longer horizon. This threshold was specified before examining outcomes. Samples within a visit are dependent and only three independently trained model pairs were used.

## The remaining two-step opportunity

Each entry is the best offered two-step reward minus the reward for the indicated model's choice. Lower is better. Both commands are held for two steps.

| Body | Active / all | Centered, all | Combined, all | Centered, active | Combined, active |
|---|---:|---:|---:|---:|---:|
| Quadcopter | 72 / 144 | 0.00022 | 0.00021 | 0.00042 | 0.00041 |
| Cart and pole | 38 / 144 | 0.06276 | 0.02117 | 0.23418 | 0.07669 |
| Planar drone | 61 / 144 | 0.02659 | 0.01472 | 0.06235 | 0.03382 |
| Tracker | 144 / 144 | 0.07678 | 0.02806 | 0.07678 | 0.02806 |

The combined model improves two-step reward on cart, planar flight and tracking in all three fit groups. Changes on the quadcopter are tiny and mixed. This matches the [quad simulator](../../lab/worlds/quad.py), where rotor lag and inertia delay large changes in position and the main reward discontinuity occurs at collision. The two-step objective can rank immediate distance changes perfectly and still miss an impending collision.

## How long does it take to see the difference?

These are active starts with the same recorded continuation, so only the first two commands differ. The two middle columns count cases with no shared winner and cases with a costly miss at one second.

| Body | Short loss at 0.5 s | Short loss at 1 s | Different winners | Costly misses | Best minus centered at 1 s | Best minus combined at 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Quadcopter | 0.03413 | 0.10617 | 40 / 72 | 29 / 72 | 0.16195 | 0.13275 |
| Cart and pole | 0.09085 | 0.33131 | 18 / 38 | 17 / 38 | 0.70658 | 0.44899 |
| Planar drone | 0.05602 | 0.06098 | 27 / 61 | 18 / 61 | 0.10426 | 0.09526 |
| Tracker | 0.09197 | 0.26107 | 116 / 144 | 105 / 144 | 0.26116 | 0.25814 |

On all starts, the one-second loss is 0.05899, 0.14555, 0.04005 and 0.26107 in the same order. Relative to the older controller, the combined model's ordinary two-step choice gains 0.03037, 0.00909 and 0.01741 at one second on the quadcopter for fits 330, 331 and 332 respectively. This local effect does not establish that the revised controller keeps itself in better states during a complete flight.

The reverse comparison asks how much immediate reward one would have to sacrifice to pick a one-second winner. Taking the best immediate score among one-second ties gives mean costs of **0.00031**, **0.00824**, **0.00505** and **0.06753** respectively on active starts. In these flight and balance cases, commands with very similar short-term scores can lead to very different outcomes.

## Would rolling the current network forward be enough?

Give the frozen combined model the exact recorded suffix offline. Start from the same real history, predict its own sensory changes for ten steps and keep the original reward correction frozen. Its ten-step selection changes measured one-second reward relative to its usual selection by **+0.00526** on active quadcopter starts, **−0.00044** on cart, **+0.00098** on planar drone and **+0.01853** on tracker. Knowing that particular suffix is a diagnostic convenience. A live planner would need to construct its own continuation. None of these measured gains approaches the available one-second advantage.

## Do those delayed consequences survive replanning?

Yes on these cases. The single-command control measures the loss of the best two-step choice when only the first command changes. The remaining columns hold the proposal twice and let the original controller react from the third decision. Results are per active start at one second.

| Body | Single-command short loss | Replanning short loss | Costly misses with replanning | Best minus centered | Best minus combined |
|---|---:|---:|---:|---:|---:|
| Quadcopter | 0.05253 | 0.11989 | 33 / 72 | 0.16290 | 0.13134 |
| Cart and pole | 0.20483 | 0.28520 | 15 / 38 | 0.58182 | 0.38682 |
| Planar drone | 0.03675 | 0.06566 | 20 / 61 | 0.10588 | 0.08591 |
| Tracker | 0.17562 | 0.09655 | 67 / 144 | 0.20388 | 0.11608 |

The combined model's ordinary two-step choice beats the centered choice at one second with replanning in all 12 body-by-fit groups when including recovery starts. This compares one intervention on the old policy's trajectory. It cannot tell us whether better sustained flight or balance follows.

## Which learning signal is worth testing?

As an exploratory check, select the command that actually did best when replaying the old suffix, then measure how it does when the old controller replans instead. Average uniformly over tied replay winners, without using the feedback scores to break ties. Entries are gains versus the combined controller's chosen command under the same replanning rule. A positive value suggests the cheaper replay labels retain useful information. No model was trained on these labels.

| Body, active starts | 500 ms gain | 1 s gain | 1 s gain by fit, 330 / 331 / 332 |
|---|---:|---:|---|
| Quadcopter | +0.03963 | +0.10943 | +0.07150 / +0.13998 / +0.12404 |
| Cart and pole | +0.22708 | +0.19984 | +0.28641 / +0.20294 / +0.09359 |
| Planar drone | +0.08064 | +0.05153 | +0.07404 / +0.02040 / +0.06039 |
| Tracker | +0.05586 | −0.00431 | −0.01058 / +0.00257 / −0.00492 |

At 500 ms the gain is positive for **every body in every fit group**. At one second, old commands can make an otherwise sensible tracker action look bad. This is a material limitation of replaying the same long tail after diverging actions.

**Next experiment.** Extend the existing paired-branch objective on generated worlds. Retain the two-step motion and reward labels. First add the difference in five-step mean returns between two candidate commands followed by the same three generated commands. Train the existing model's short-horizon ranking to predict that relative advantage and measure any loss of immediate reward calibration. Then compare a ten-step target with some branches that let a frozen model choose later actions from each branch's own readings. Keep inference at two steps, compare at equal simulation and update budgets, and check full visits plus fresh generalization cases before selecting an approach. No new body identifier, flight detector, task-specific controller or evaluated trajectory is needed.

## Reproduction

Run from the repository root. Omit `--from-cache` to retrain each development pair. The cached run uses `centered-{init}.npz` and `fork-{init}.npz` and reapplies calibration after loading. The old model's rewards and crash counts matched the independent centered evaluation in all 48 visits.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -W error -m unittest lab.tests.test_decision_horizon lab.tests.test_continual_candidates
.venv/bin/python -W error -m lab.continual.decision_horizon --jobs 2 \
  --output lab/.cache/r6/decision/horizon.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path
from lab.continual.decision_horizon import report

runs = json.loads(Path("lab/.cache/r6/decision/horizon.json").read_text())["runs"]
for active in (False, True):
    for body, continuation, horizon, scores in report(runs, active=active):
        print(active, body, continuation, horizon, {k: round(v, 5) for k, v in scores.items()})
PY
```

The [runner](../../lab/continual/decision_horizon.py) retains every branch score and both selected indices for each prefix. To inspect fit dependence, pass a one-item list containing one run to `report`. The [tests](../../lab/tests/test_decision_horizon.py) reproduce the old visit independently, rebuild a feedback branch from the beginning of a trajectory, check proposal and weight isolation, and verify scoring with ties.
