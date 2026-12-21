# Did the model overlook a better command?

The [centered model](center-check.md) usually helped on arm and tracking
tasks. Its poor scores on flight and balancing could reflect a lack of
good candidate commands, a failure to recognize them, or the consequences
of earlier actions. Test the first two explanations locally on the very
states this controller actually reaches.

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
