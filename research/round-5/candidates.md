# Did the model overlook a better command?

The [centered model](center-check.md) usually helped on arm and tracking
tasks. Its poor scores on flight and balancing could reflect a lack of
good candidate commands, a failure to recognize them, or the consequences
of earlier actions. Test the first two explanations locally on the very
states this controller actually reaches.

[Watch the first cart trial](http://127.0.0.1:8770/live.html?body=cartpole&model=ranking&seed=41000&stop=1)
with [the first fit](centered-motion-310.npz). Use **Check other commands**
during playback, or pause and select a decision. A fall can leave
every alternative with the same score until the simulator resets.

## Plan before training

Train the same 4,058-weight centered motion network with
[the existing recipe](../../lab/continual/balanced.py). Use six new
initializations 310–315, 4,096 generated episodes per fit, eight passes
and 8,192 updates. Hold the resulting weights fixed. Retain the usual
eight-outcome reward correction. For each fit, take four consecutive
simulation seeds starting at `41000 + 4 × (init − 310)`. Run each seed
on the arm, tracker, planar drone, cart with a pole and quadcopter.
Every visit starts fresh and lasts 200 decisions of 100 ms each.

Keep the [normal schedule](../../lab/continual/lifetime.py), including
eight opening random decisions and 15% exploration thereafter. Out of
the planned decisions, sample **12** with evenly spaced ranks from first
to last inclusive, rounding to the nearest integer with ties to even.
Determine these positions from the exploration flags before running the
body. Never select by performance or reset status. A visit with fewer than
12 plans fails the protocol.

At each sampled decision, first commit the model's normal choice. Take
25 independent copies of the same pre-command simulator, including hidden
state and random generators. On each copy hold one proposal twice, just
as in the two-step forecast. The proposals include zero, twelve uniform
draws and their negatives. For each command take its mean reward over
these 200 ms. The real trajectory executes only the model's original
choice for 100 ms and then resumes its ordinary decisions. The next
command can differ from the one held on a copy. A branch at the last
decision may run 100 ms beyond the measured visit.

## Decision rule

For each body separately, the primary comparison is the realized reward
of the **chosen command minus the mean of the 24 nonzero proposals**.
The latter is the expectation for a uniform draw among those commands.
Average the 12 paired differences within a visit, then the four visits
within a fit. Require a positive overall mean and positive differences
in at least five of the six fits to conclude that ranking helped on that
body. The symmetric negative rule indicates harm. Otherwise the direction
is unresolved. Treat ties as ties. This is a consistency check across
training runs, without a significance claim. The 25 commands and the
12 observations within a visit are dependent cases.

Include all sampled states in that comparison, even while a body is down
after a crash or fall. Also report how many starts are down and summarize
the active starts separately. A reset beginning after the decision still
counts as an outcome of that choice.

## Diagnostic comparisons

- **Best available minus zero** measures the local opportunity among the
  25 proposals. A small gap does not establish that the set is inadequate.
  Zero may already be good or no action may matter over 200 ms.
- **Best available minus chosen** is the local reward lost to ordering
  those proposals. The best realized outcome is available only in hindsight.
- **Measured readings** replace predicted sensor values with the actual
  two endpoint readings on each copy. Score them with the same pre-command
  reward readout and fixed correction. Compare the realized reward of
  the resulting choice against the original choice. An improvement suggests
  sensitivity to motion error. Remaining loss can include reward estimation
  error or information missing from the readings. Neither the branch
  readings nor their rewards reach the learner.
- Record root mean square error across the 25 predicted and realized
  two-command means, how often the chosen proposal is best and how often
  all 25 outcomes coincide. Use tolerance `1e-12` for the two tie counts.
  Include ties in the best count.

Each visit has one model-controlled trajectory. We cannot infer how well
a different controller would perform over a whole visit from isolated
forks of that trajectory. The simulator states, future random draws and
branch outcomes are available only for diagnosis. The live controller
and its training objective are unchanged.

## Reproduce the test

Run from the repository root.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --locked -m lab.continual.candidates --jobs 6 --output lab/.cache/candidates.json
cmp research/round-5/data/candidates.json lab/.cache/candidates.json
```

See the [implementation](../../lab/continual/candidates.py), [tests](../../lab/tests/test_continual_candidates.py)
and [raw measurements](./data/candidates.json).

## What happened

The model chose useful commands on the tracker and arm. **On the cart,
choosing by predicted reward did worse than a uniform draw in every
training run.** Both drones remained unresolved under the decision
rule. All figures below are simulated. The [live viewer](live.md)
can show an individual run, while these results use six new fits.

We tested 24 visits for each body, 288 sampled decisions per body and
36,000 simulator branches across the five bodies. Each value is the
mean reward over the next two decisions if the command were held.
The zero column uses the current model's states. A controller that
sent zero from the start would reach different states.

| Body | Model choice | Uniform nonzero | Difference | Visits won | Fits ahead |
|---|---:|---:|---:|---:|---:|
| Tracker | +0.1674 | +0.0997 | +0.0677 | 24/24 | 6/6 |
| Arm | −0.1937 | −0.2248 | +0.0311 | 19/24 | 6/6 |
| Cart and pole | −0.5234 | −0.4991 | −0.0243 | 2/24 | 0/6 |
| Planar drone | −0.9068 | −0.9052 | −0.0017 | 10/24 | 3/6 |
| Quadcopter | −0.4985 | −0.4989 | +0.0004 | 13/24 | 4/6 |

Differences use unrounded scores. The measured column below is the
actual reward of the proposal selected after replacing the model's
motion forecasts with the corresponding simulator readings. Lost reward
is the gap from the original choice to the best candidate. The last
column averages each visit's root mean square error for the original
forecasts over all sampled proposals.

| Body | Zero | Measured | Best | Lost reward | Forecast error |
|---|---:|---:|---:|---:|---:|
| Tracker | +0.1111 | +0.1777 | +0.2390 | 0.0717 | 0.2551 |
| Arm | −0.2019 | −0.1611 | −0.0533 | 0.1403 | 0.2595 |
| Cart and pole | −0.4980 | −0.4987 | −0.4541 | 0.0693 | 0.8915 |
| Planar drone | −0.9050 | −0.9072 | −0.8888 | 0.0180 | 0.2008 |
| Quadcopter | −0.4985 | −0.4989 | −0.4953 | 0.0031 | 0.3956 |

### Why the resets matter

In 203 of 288 sampled cart decisions the simulator was already waiting
to reset after a pole fall or the cart leaving its track.
The controller tied for best on 191 decisions, but on 177 of those
all 25 proposals earned the same reward. A reset can end partway
through a fork, so starting down sometimes still allows a choice to
matter. Restricting the analysis to starts with an active body gives
the following results. Each visit still has equal weight and all
visits had at least one active start.

| Body | Starts down | All tied | Chose a best proposal | Active choice | Active zero | Active measured | Active best |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tracker | 0 | 0 | 90 | +0.1674 | +0.1111 | +0.1777 | +0.2390 |
| Arm | 0 | 0 | 52 | −0.1937 | −0.2019 | −0.1611 | −0.0533 |
| Cart and pole | 203 | 177 | 191 | +0.2853 | +0.3708 | +0.3752 | +0.5163 |
| Planar drone | 179 | 158 | 165 | −0.7659 | −0.7550 | −0.7630 | −0.7106 |
| Quadcopter | 141 | 111 | 124 | −0.1393 | −0.1405 | −0.1411 | −0.1331 |

On the active cart, a better proposal was already available. Giving
the same reward readout the true endpoint readings recovered about
0.090 of the 0.231 lost reward. Even with perfect readings it performed
about as well as a local zero command. Changing motion prediction alone
may therefore leave substantial errors in how the model values outcomes.

For the quadcopter, picking the best proposal over 200 ms improved
reward by only 0.0032 over zero across all starts. Ordering these same
commands more accurately has limited immediate upside on those states.
The result leaves open whether longer plans or earlier corrective
actions would have prevented the crashes. It does not justify feeding
the controller simulator state or writing a specialized flight rule.

### Repeating the live diagnosis

After measuring the six fits we saved training seed 310 so the
[viewer](live.md) can repeat a trial using exactly those weights.
The [live test](../../lab/tests/test_live_experiment.py) reruns the first
cart visit and compares the chosen index, 25 predictions and 25 realized
two-step means for each of the 12 sampled decisions. Independent
retraining matched the saved weights and raw measurements byte for byte.

```sh
uv run --locked -m lab.continual.reproduce --jobs 6 --only candidates
```

### Reading the raw data

Each training run contains 20 visits. Each visit stores its original
whole-visit scores, summaries for all and active samples, and the 12
sample records. In each record, `step` starts at one, while `chosen`
and `measured` index proposals starting at zero. The first entry in
each array is the zero command. `predicted` and `rescored` are model
scores using predicted or measured future readings. `actual` is the
simulator reward for each held command. The first reward on the chosen
branch was checked against the real next reward at all 1,440 sampled
decisions.
