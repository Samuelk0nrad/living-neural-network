# First transfer test

Design chosen on 20 December 2026 before running the arm and flight comparisons.
This is a development pilot. The two test families are absent from training.
We already know them from earlier lab work. Use fresh families for any later
confirmation after tuning on these results.

## What would count as progress

The primary outcome is mean native reward in the first five seconds of
closed-loop control, with equal time and matched seeds. Higher is better.
Check the final ten seconds for reversals. The main hypothesis needs the
randomized, still-learning model to outperform **both** scratch and frozen
on both the ordinary arm and raw drone, consistently across training seeds.
A win only on the arm is a lead. More crashes or worse retention must be
reported alongside any gain. The extra delayed arm tests a missing mechanism.
It counts as the same family as the ordinary arm.

We separately ask whether varying coefficients adds anything over pretraining
at the midpoint, and whether good forecasts imply useful choices. Compare
like with like within a body. Never combine native rewards into a lab score.
A claim of real-world adaptation requires physical measurements.

## Run design

- Three initializations, seeds 0–2. Each gets 4,096 independent generated
  episodes of 32 decisions. Six passes, minibatches of 128, Adam at 0.002.
  Fixed and varied runs share initial weights, topology draws, starts, targets,
  wiring, exploration commands and batch order. Only coefficients change.
- Each initialization sees eight distinct evaluation seeds, 1000–1007,
  1008–1015 and 1016–1023 respectively. All conditions share each test seed.
  Arms share the exact wiring and initial world. Never count ticks as replicates.
- For each body and seed, start fresh with random weights and learning on,
  varied pretraining frozen, and varied pretraining with learning on.
  Repeat the frozen and learning conditions after fixed-coefficient training.
  Never carry updates between trials. A frozen network still receives history.
- One decision holds two commands for five 20 ms ticks. Observe only two
  scrambled target-offset channels. The task supplies a goal of zero in these
  channels. No body ID, physical coefficients, expert actions, privileged
  state, or reward enters training. This is a deliberately constrained task
  interface. A general robot must eventually learn what to attend to and value.
- Use two independent copies of each set of weights per trial. Each gets
  200 decisions. For online learning, start a fresh Adam optimizer at 0.001
  and update all weights once after each observation using up to 32 most
  recent transitions. Pretraining and evaluation histories start empty.

## Separate tests

**Prediction and motor discovery.** Replay a common uniform random action
stream. Before revealing the outcome, predict the next change under the actual
command and its negative. From an identical copy of the world, apply the
negative once. Only the actual transition enters history and learning.
Report root mean squared error (RMSE) per channel for the actual prediction
against persistence, and for the difference between the two predictions
against the true difference. A predictor can do well by tracking motion
without knowing what a motor does. The latter test compares with predicting
no motor effect. Record the first non-overlapping two-second block beating
that baseline, or no hit. A single block can be lucky. Report the full-trial
errors too. The delayed arm has zero immediate effect by construction.

**Control.** Start over from the original weights and initial world. Explore
uniformly for eight decisions, then with 15% probability per decision,
using paired random draws. Otherwise choose the command with minimum predicted
squared distance to zero in one step from a common 5 by 5 grid over
[−1, 1]². Report first five seconds, whole trial and last ten seconds, plus
crash count. Also run a neutral command throughout and a uniform random policy.
These controls have no learning phase. The drone has a one-second recovery
after each crash. Low movement while down can flatter persistence and reward
is −1 during recovery. No IMU or stabilizer is provided.

**Retention.** Before control and after its 200 decisions, score the same
untouched set of 32 fresh randomized source episodes per initialization
without learning. Report the change in prediction RMSE. Larger positive
values mean more forgetting. This tests immediate retention of a predictive
skill, not long-term retention of behavior or a multi-body lifetime.

### Reporting clarification after the first run

The implementation pools individual squared errors across both channels and
time within a trial, takes one square root, then averages those RMSEs across
trials. The tables do not break out individual axes. Scrambling can change
which physical axis occupies a channel between seeds.

## Follow-up decided after seeing the pilot

The one-step chooser cannot exploit a command that arrives one decision
later. Even perfect predictions would tie all choices. Test two general
changes independently on fresh seeds 2000–2023. The same families now serve
as development cases. Do not treat this as new evidence on unseen families.

1. With varied training coefficients, either send every command immediately
   or sample one transport delay per episode, uniformly among 0, 40, 80,
   120 and 160 ms. Keep the 100 ms test delay out of the training set.
   Pair every other draw including all generated commands.
2. Either predict one decision or roll the same network forward twice with
   each candidate command held constant. Score the final predicted distance,
   apply only the first command and observe the real result before replanning.
   Online training still sees only actual transitions.

Cross both factors with frozen and online weights. Repeat the three
initializations and eight evaluation seeds each, keep all pilot budgets,
and use the same test interface, paired exploration and retention panel.
The primary comparison is early reward for online two-step control with
varied delays against online two-step control with immediate training.
Check the one-step comparisons, frozen weights, ordinary arm and drone for
regressions. Keep late reward, crashes and retention visible. This follow-up
concerns control. The original prediction probe stays unchanged in the pilot.
