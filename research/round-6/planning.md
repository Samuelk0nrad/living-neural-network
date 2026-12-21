# Should the model plan from the first observation?

**Yes, on balance.** In an independent test, letting the same network
choose every command improved mean reward in 11 of 12 training runs,
reduced all three failure counts and improved reward on an unfamiliar
moving goal. We made **Transfer · plan immediately** the live default.
The cost is about 22% more decisions that require ranking candidates.

[Watch the first rover trial](http://127.0.0.1:8770/live.html?body=rover&model=immediate&reference=scheduled&seed=48000&stop=1)
or [explore all bodies](http://127.0.0.1:8770/dashboard.html#overview?set=planning).
Both copies start from the same observation, wiring, physics, empty
memory and training checkpoint. The ghost receives eight random commands
at the start, then random commands on approximately 15% of later steps.
Both have access to the same 25 proposed commands per decision.

## New paired trials

This question arose after [replaying earlier trials](exploration-cost.md).
We locked the [new test](planning-protocol.md) at commit `5aeafac` before
training 12 fresh networks or testing on seeds 48000–48095. Each network
uses the [same training and calibration](choice.md) as the primary study.
The two studies use different networks and starts. Compare policies
**within** each study. Adding the two gains would mix different trials.

| Measure | Scheduled | Immediate | Gain | 95% interval | Paired wins | Fits ahead |
|---|---:|---:|---:|---:|---:|---:|
| Seven-body mean | -0.0639 | -0.0061 | +0.0579 | [+0.0294, +0.0788] | 463/672 | 11/12 |
| Telescoping arm | +0.3321 | +0.4088 | +0.0768 | [+0.0276, +0.1220] | 70/96 | 9/12 |
| Reaching arm | -0.0225 | +0.0124 | +0.0349 | [-0.0114, +0.0794] | 63/96 | 8/12 |
| Planar drone | -0.8737 | -0.8744 | -0.0007 | [-0.0059, +0.0046] | 46/96 | 5/12 |
| Cart and pole | -0.3138 | -0.1813 | +0.1325 | [+0.1086, +0.1569] | 81/96 | 12/12 |
| Tracker | +0.5261 | +0.6274 | +0.1014 | [+0.0836, +0.1171] | 87/96 | 12/12 |
| Quadcopter | -0.5228 | -0.5177 | +0.0051 | [-0.0092, +0.0166] | 52/96 | 7/12 |
| Rover | +0.4271 | +0.4823 | +0.0552 | [-0.0605, +0.1401] | 64/96 | 10/12 |
| Tilting tray | -0.8322 | -0.8442 | -0.0120 | [-0.0338, +0.0112] | 43/96 | 3/12 |
| Ring | +0.3762 | +0.4110 | +0.0348 | [+0.0143, +0.0536] | 231/384 | 9/12 |
| Ring feedback benefit | +0.5066 | +0.6352 | +0.1286 | [+0.0937, +0.1629] | 280/384 | 12/12 |
| After reversal | +0.1821 | +0.2220 | +0.0399 | [+0.0231, +0.0584] | 239/384 | 11/12 |
| Moving goal | +0.3308 | +0.3870 | +0.0562 | [+0.0258, +0.0877] | 64/96 | 10/12 |
| Moving feedback benefit | +0.1249 | +0.1430 | +0.0181 | [-0.0182, +0.0569] | 56/96 | 6/12 |

Wins count strictly positive differences in reward. Intervals resample
the 12 whole training runs 20,000 times. The main mean includes the first
seven bodies only. The tray lost reward overall and in nine fits, just
below the predeclared ten required to flag a consistent decline. The
planar drone had a small negative mean with an interval spanning zero.
Fit 385 lost 0.070 on the main average. This is a general improvement
with exceptions. See [all visits and scores](./data/planning-check.json).

With 200 decisions per visit the old schedule overrode 36.66 decisions
on average. The policy now ranks proposals at every decision. The
random proposals still vary from one step to the next. Choosing an
action can still teach the model something about the body. Removing
the forced moves changes both the motion and the evidence it receives.

## What zero commands reveal

Both policies were also compared with sending zero on every wire at
every step. The reported gain below is immediate planning minus zero.
Zero commands still produce thrust on both drones.

| Body | Zero | Plan immediately | Gain | Wins | Fits ahead |
|---|---:|---:|---:|---:|---:|
| Seven-body mean | −0.5686 | −0.0061 | +0.5625 | 425/672 | 12/12 |
| Telescoping arm | −0.7430 | +0.4088 | +1.1518 | 96/96 | 12/12 |
| Reaching arm | −0.7601 | +0.0124 | +0.7724 | 96/96 | 12/12 |
| Planar drone | −0.8322 | −0.8744 | −0.0422 | 20/96 | 0/12 |
| Cart and pole | −0.1035 | −0.1813 | −0.0778 | 23/96 | 0/12 |
| Tracker | −0.3786 | +0.6274 | +1.0061 | 96/96 | 12/12 |
| Quadcopter | −0.2703 | −0.5177 | −0.2474 | 0/96 | 0/12 |
| Rover | −0.8927 | +0.4823 | +1.3749 | 94/96 | 12/12 |
| Tray | −0.7632 | −0.8442 | −0.0810 | 15/96 | 0/12 |

| Events across 96 visits | Scheduled | Immediate | Zero |
|---|---:|---:|---:|
| Planar crashes | 1227 | 1217 | 864 |
| Cart falls | 1235 | 1106 | 1026 |
| Quad crashes | 1003 | 989 | 672 |

A visit includes every reset and its downtime. The apparent improvement
on the cart still leaves it behind zero in every fit. Staying at the
starting point of the tray is also competitive because the ball starts
stationary and the target does not move. The model still needs to learn
when motion leads to a worse future.

## What the moving goal tests

The target circles in sensor space on a generated tethered body with
five anonymous readings and three motors. No position, phase or velocity
of the target is supplied. The target appears only through the scalar
reward. The learner sees the same readings at the start in two matched
worlds. One world pays for following this target and one pays for going
to the center. We evaluate both trajectories against the moving target.

Over the final ten seconds, the live policy earned +0.387 with correct
feedback and +0.244 with center feedback. This difference shows that
the model made useful use of the reward signal. The extra benefit of
correct feedback over the scheduled model was +0.018 with only six
positive fit means. Stronger tracking and a stronger response specifically
to feedback are different claims. Only the former met the fit criterion.

## Which alternatives reached this test?

Only the immediate policy was nominated. Here are the earlier
[selection trials](./data/planning-schedule.json) on fits 340–345,
four visits per fit and body. These results guided the decision and
are excluded from the new comparison. The last three columns count
failures. The scheduled trials match the original selection results.

| Setting | Seven | Ring | Feedback benefit | Reversal | Planar | Cart | Quad |
|---|---:|---:|---:|---:|---:|---:|---:|
| scheduled | -0.0403 | +0.3092 | +0.4930 | +0.2035 | 299 | 304 | 249 |
| immediate | -0.0013 | +0.3510 | +0.6472 | +0.2604 | 298 | 283 | 250 |
| opening | -0.0283 | +0.3484 | +0.6337 | +0.2583 | 301 | 316 | 251 |
| first | +0.0229 | +0.3601 | +0.6441 | +0.2385 | 299 | 277 | 246 |
| sparse | -0.0045 | +0.3361 | +0.5842 | +0.2270 | 299 | 280 | 249 |
| ongoing | -0.0220 | +0.3141 | +0.4840 | +0.2083 | 296 | 276 | 245 |
| cold | +0.0125 | +0.3484 | +0.6193 | +0.2600 | 302 | 275 | 236 |
| soft | -0.0056 | +0.3484 | +0.6472 | +0.2285 | 305 | 280 | 225 |
| posterior-small | -0.0173 | +0.3554 | +0.6382 | +0.2359 | 303 | 280 | 249 |
| posterior-medium | -0.0644 | +0.2682 | +0.5561 | +0.2199 | 301 | 292 | 250 |
| posterior | -0.1996 | +0.1345 | +0.3726 | +0.0631 | 301 | 306 | 253 |

- **Opening** keeps the eight forced initial actions. **First** keeps
  one random opening action. Neither uses later overrides. **Sparse**
  overrides each action with probability 0.05. **Ongoing** uses 0.15
  with no special opening. A single random move scored highest here.
  We chose the simpler no-override rule before the independent test.
- **Cold** and **soft** average commands using exponentiated reward
  scores with temperatures 0.00001 and 0.0002. See the
  [development sweep](soft-planning.md).
- **Posterior** draws one temporary reward correction per decision
  from a Gaussian conditional model with the same ridge fit. Each
  proposal sees the same draw. The small and medium versions multiply
  its deviation by 0.1 and 0.3. The strongest setting hurt control.
  All three plan immediately. A separate [ensemble](ensemble-planning.md)
  cost three forecasts for each single-model forecast.

See [planning_schedule.py](../../lab/continual/planning_schedule.py)
and [planning_check.py](../../lab/continual/planning_check.py) for the
two experiments, and the [reproduction guide](reproduce.md) for commands.
