# Can the same controller coordinate more joints?

Development check on fit 1240. The familiar two-joint arm provides a reference. Splitting each link in half adds two independently driven hinges, taking the controller from eight sensors and two motors to fourteen sensors and four motors. The hand starts in the same place and has the same total reach. Each arm gets the same 96 reachable targets with immediate commands and with a 40 ms motor delay.

**Long Changing held 67 of 96 targets on the four-joint arm. Adding 40 ms of delay cut that to 35.** Every target required at least two joints to move. The longer continuations each held more targets on the two-joint reference and fewer on the four-joint arm than Long Changing, at both delays. These results concern three related checkpoints from one fit and one reaching task. They show some coordination on a changed body, with no evidence here of a general advantage from extending training.

## What counts as coordination?

A reach counts only if the hand stays within 10% of the arm's total length for **every 20 ms tick of the final second** of an eight-second visit. Waiting at the starting pose cannot succeed. Neither can moving just one joint.

To check the latter, freeze all joints except one. Its moving links form a rigid shape, so the hand traces a circle around that joint. For a pivot at distance *d* from the target and a hand orbit of radius *r*, even unlimited rotation leaves at least |*d* − *r*| error. Take the smallest bound across all joints. We require this to exceed 15% of arm length on **both** arms before testing a target. We also count visits in which the final second's mean error beats that optimistic bound. Beating the bound requires multiple joints to move. It allows larger errors than a sustained reach.

Zero commands leave a mean distance of 0.985 and earn −0.811 reward. The optimistic single-joint mean distance is 0.208 on the two-link arm and 0.204 on the four-link arm. All distances use total arm length as the unit. The filter favored extended poses. Of the 96 targets, 17 were closer to the base than the initial hand and 79 were farther away.

## Where delay hurts

Reward covers all eight seconds. Error is the mean distance over the final second. The next three columns count visits out of 96. They test whether the mean error beats the best single-joint bound, whether the mean error is at most 0.1 and whether **every** tick stays within 0.1. The last two columns split the held count by target direction.

| Joints | Delay (ms) | Controller | Reward | Error | Beat bound | Mean ≤ 0.1 | Held | Inward / 17 | Outward / 79 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | Long Changing | +0.312 | 0.203 | 74 | 74 | 73 | 16 | 57 |
| 2 | 0 | Extended | +0.349 | 0.175 | 81 | 79 | 75 | 16 | 59 |
| 2 | 0 | Long run | +0.346 | 0.221 | 77 | 77 | 77 | 16 | 61 |
| 2 | 40 | Long Changing | +0.153 | 0.300 | 67 | 67 | 64 | 17 | 47 |
| 2 | 40 | Extended | +0.324 | 0.181 | 80 | 76 | 69 | 17 | 52 |
| 2 | 40 | Long run | +0.268 | 0.242 | 77 | 74 | 70 | 16 | 54 |
| 4 | 0 | Long Changing | +0.223 | 0.174 | 73 | 71 | 67 | 15 | 52 |
| 4 | 0 | Extended | +0.177 | 0.227 | 71 | 63 | 51 | 17 | 34 |
| 4 | 0 | Long run | +0.184 | 0.218 | 75 | 66 | 61 | 16 | 45 |
| 4 | 40 | Long Changing | +0.078 | 0.213 | 72 | 55 | 35 | 15 | 20 |
| 4 | 40 | Extended | +0.043 | 0.209 | 74 | 48 | 29 | 12 | 17 |
| 4 | 40 | Long run | +0.041 | 0.255 | 78 | 51 | 33 | 14 | 19 |

On the four-link arm, Long Changing lost 35 previously held targets and gained three with delay. **Twenty** delayed visits averaged within the radius but left it at least once, compared with four immediate visits. All three models still beat the single-joint bound in at least 72 delayed visits. The discrepancy shows why getting close and staying close deserve separate measures.

The split by target direction is exploratory. Long Changing held 15 inward targets at both delays while the outward count fell from 52 to 20. The starts share one initial pose, and the geometric filter skews target locations. These data cannot isolate a particular mechanical cause.

## What information matters?

For each feedback control we rerun the same visit from the beginning. Fixed hand holds the two target displacement readings at their initial values. Fixed joints holds the joint angles and speeds at their initial readings. In either case all other inputs, including scalar reward, still reflect the resulting motion. No reward sends zero scalar feedback and leaves every sensor live. All scores use actual distances.

Rotated replay sends the full controller's command sequence to a second identical arm, shifting the physical joint assignment by one place. Every packet has the same command power and timing. The second arm cannot affect the controller, so this tests whether that particular command sequence works when reassigned. It cannot measure adaptation to rewiring.

Each entry counts sustained reaches out of 96.

| Joints | Delay (ms) | Controller | Full | Fixed hand | Fixed joints | No reward | Rotated replay |
|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 0 | Long Changing | 73 | 30 | 82 | 0 | 1 |
| 2 | 0 | Extended | 75 | 33 | 77 | 1 | 1 |
| 2 | 0 | Long run | 77 | 39 | 76 | 1 | 3 |
| 2 | 40 | Long Changing | 64 | 20 | 80 | 2 | 0 |
| 2 | 40 | Extended | 69 | 25 | 78 | 3 | 2 |
| 2 | 40 | Long run | 70 | 24 | 75 | 1 | 1 |
| 4 | 0 | Long Changing | 67 | 18 | 61 | 0 | 0 |
| 4 | 0 | Extended | 51 | 16 | 37 | 2 | 0 |
| 4 | 0 | Long run | 61 | 19 | 42 | 1 | 0 |
| 4 | 40 | Long Changing | 35 | 18 | 42 | 0 | 0 |
| 4 | 40 | Extended | 29 | 14 | 26 | 0 | 0 |
| 4 | 40 | Long run | 33 | 17 | 30 | 0 | 0 |

Removing reward nearly erased sustained reaches despite live hand and joint signals. Freezing hand feedback also hurt in every condition. The effect of joint readings depended on the body and model. Freezing them improved five of six two-link counts but reduced all three immediate four-link counts. These interventions change later actions and sensory histories together. They show which signals help particular controllers here, without identifying how a network encodes the arm.

## How to reproduce it

The [per-start measurements](probes/arm.npz) are archived. To regenerate them, run the [probe](../../lab/continual/loop/arm_probe.py) with the NumPy environment. Omitting `--out` prints the results without writing a file. The optional output path must be new.

```sh
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m lab.continual.loop.arm_probe
python -m unittest lab.tests.test_loop_arm_probe
```

- The [two-link project arm](../../lab/worlds/arm.py) supplies the initial posture, joint limits, 2.5 rad/s speed limit, 0.1 s servo time constant and 20 ms physics tick. The new hinges start straight with ±1.4 rad stops. Like the project arm, the simulation uses joint speed servos without inter-link inertia, gravity or contact. Its coupling comes from the changing lever arms of a serial chain.
- Each start from 2201000 through 2201095 draws legal two-joint poses until the hand target passes the geometric filter. Straight extra hinges can reproduce the pose exactly. The target stays fixed throughout the visit. Each start assigns independent fixed signed permutations to the sensor and motor wires. The sensor values are joint sines, cosines, normalized speeds and the target's displacement from the hand. Reward is 1 − 2 tanh(distance / 0.4).
- The [three archived models](../../lab/continual/loop/batch_scale.py) are Long Changing, Extended and the 16,384-update continuation (`long_run`). Both continuations start from the same parent. The [full-rate driver](../../lab/continual/loop/rhythm.py) runs with a fresh recurrent state on each visit, a command every 40 ms and one noise draw per motor every 80 ms. Each model sees the same noise for a given start and motor count. The delayed cable starts at zero. No weight updates occur.
- The optional NumPy file records the starts, target coordinates, zero-command distances, one-joint bounds, model digests and per-visit results. The axes of `values` are motor count, delay, model, feedback or replay condition, start and measurement. The [tests](../../lab/tests/test_loop_arm_probe.py) check matching project dynamics, reachable targets, the single-joint exclusion, feedback and delay controls, deterministic replay and the final-second scoring window.
