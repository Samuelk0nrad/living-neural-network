# Round 5 experiment design

Written on 20 December 2026 against `34280d0`, before seeing the new comparisons.
The [first transfer pilot](../round-4/README.md) found a strong arm result,
poor drone control and a cost to updating weights. Its test bodies are now
development cases. Keep the private exam and the original benchmark untouched.
Do not restart the paused specialists. These three investigations share data,
models and evaluation. Record failures as well as improvements.

## What counts as evidence

1. **Memory.** Does a single learner adapt to a new body and still control
   an earlier one on return? Compare scratch, frozen pretraining and online
   updates. Report the first five seconds of every visit, whole visits,
   crashes and previous skill. A gain in one body cannot certify generality.
2. **Architecture.** Can a single set of weights work when the number and
   order of wires change, and can it choose actions from learned consequences
   with only reward as the task signal? Test held-out sizes, permutations
   and actual closed-loop behavior. Accepting a tensor of a new size alone
   is insufficient evidence.
3. **Scale.** Which changes help transfer when increasing parameters, the
   number of distinct examples or diversity separately? Report both prediction
   and control. Separate the amount of unique experience from optimizer work.

Use simulated data only. Do not select on the confirmation family, inspect its
measurements before freezing the choices, or train on any test trajectory.
Test time adaptation may learn only from each actual transition after it happens.
Only observations, issued commands and, for the reward experiments, observed
reward enter the learner. No body labels, physics parameters, counterfactual
targets, test schedules or expert commands. Exclude measurements from
`lab.bench` rankings.

## A · An uninterrupted life

The main route is **A → B → A → C → B → A**. A is the ordinary arm,
B is a separately wired arm with an additional 100 ms delay and C is a
raw planar drone. A and B have independent wiring and goals. Each visit
lasts 20 seconds, 200 commands held five ticks each. A life lasts two
simulated minutes. Paused bodies retain pose, goal, time, actuator queue,
wiring and random streams. The same learner keeps all weights, optimizer
state, history, recent experience and any recurrent state. It gets no
switch signal. Each transition starts at the current body's reading. A
jump between bodies is never trained as a consequence of a motor command.
Use random exploration for the first eight decisions of the **entire**
life, then at 15% of decisions, with identical draws across conditions.
Use two-decision planning and the same 25 candidates for the initial
two-motor comparisons. Keep reward outside these controllers.

### Controls and measurements

- Before resuming any paused body, fork a copy of the exact learner it
  last had and the exact paused body. Give that copy the same first five
  seconds of exploration draws the returning learner gets. It experiences
  no intervening bodies. Report actual return reward minus the no-gap copy.
  Never feed a fork back. This measures the cost or benefit of intervening
  experience, including context and weight changes. Report absolute return
  skill too. Forgetting nothing is easy for an incompetent controller.
- Evaluate the same fresh, independent source episodes before and after the
  life. Measure change in per-trial prediction RMSE. The pure prediction
  panel never changes weights or recurrent state. Also record first-visit
  arm and delayed-arm rewards and drone crash counts. Save per-seed outcomes.
- The initial screen uses three training initializations and four distinct
  paired lives each, beginning with test seed 3000. Use the same varied-delay
  round-4 generator with 4,096 episodes of 32 decisions for each pretraining
  run. Keep minibatches at 128 and use six passes. Include the same temporal
  model with eight history positions and 96 hidden units, longer context and
  true recurrence. For update rules compare frozen, original Adam, smaller
  steps, replay, weight anchoring and adaptive steps. Record actual method
  definitions and training budgets. Additional ablations must be labeled.
- Prioritize controls and candidates that improve **absolute first-five-second
  control on returns** while retaining performance on first encounters.
  Check the paired no-gap difference, prediction retention and crashes as
  guardrails. Use separate training and test seeds for confirmation. Report
  each training-seed mean and paired wins. Averages over adjacent ticks
  do not create independent replications.

## B · Shared inputs and learned action choice

Give a single predictor batches with different sensor and motor counts.
All channels of a kind share parameters. Verify gradients, permutation
equivariance, causal indexing, and that planning never changes learned
weights or memories. Train on several sizes and test combinations including
ones absent from pretraining. Compare actual held-out lab sensors with
generated controls. Use the same controller settings across bodies.
Separate the following claims.

- Predict changes at new port counts better than persistence.
- Increase native reward over random or neutral actions. Test the original
  supplied target objective separately from action values learned from
  experience. A reward channel is allowed, an index naming the target
  channels is privileged and must be labeled as a control.
- Select continuous actions for general motor counts with a bounded search
  budget. Evaluate multiple steps ahead using private copies of history.
- Change port counts during one life, retain weights and optimizer, and
  record what temporal information is lost on a disconnect.

## C · More and different experience

Generate data from procedurally varied physical systems. Keep at least one
structurally different family completely out of development. Use matched
initialization, exploration and test seeds across comparisons. For a common
anchor condition vary **one axis at a time**.

- Small, medium and large width with identical examples.
- Several unique episode budgets. Match optimizer steps by resampling smaller
  datasets. Include an equal-pass control so the cost of more training is visible.
- Fixed versus randomized coefficients and narrow versus mixed families with
  equal episode counts. Distinguish channel permutations from physical diversity.

Evaluate on an independent source panel and lab bodies with different
dynamics. Report parameter count, unique transitions and optimizer updates.
Do not infer a scaling law from a small sweep. Preserve complete run
configuration and commands with the measurements.

## Confirmation

Before opening the reserved family, record which setting each comparison
uses, the reason, evaluation measures and new seed ranges. Use the same
training recipe on fresh seeds and report all held-out results, including
failures. A confirmatory run can reject the development choice. Use a new
holdout for any later tuning. Reproduce key outputs from the saved code.

### Scale and variable-port budgets, fixed before running B and C

The scale study uses the shared port predictor, eight recent transitions,
width 48, 4,096 generated two-motor episodes, and a balanced four-family
mixture with varied coefficients as the anchor. Every episode spans 32
decisions. Use three training seeds and four test lives per seed beginning
at 5000. Test frozen weights with two-step planning on the ordinary arm,
the delayed arm and the raw drone, preserving the original offset goal and
grid. Keep the primary outcome as first-five-second reward on each arm.
Report source and held-out prediction errors and drone failures.

- Widths 16, 48, 128 at identical experience and optimizer budgets.
- Nested subsets of 256, 1,024, 4,096 and 16,384 episodes at **8,192** updates
  of 128 transitions. Also test eight passes for each budget. For 4,096
  episodes these are the same condition.
- Cross slide-only versus mixed training with fixed versus varied coefficients.
  Use the same starts, orientations, commands and batch permutation wherever
  the changed physics allows. Fixed leaves motor directions and wiring random.

For the variable-port study train one set of weights on multiple layouts.
Use 1/1, 2/2, 4/3 and 6/2 observed channels/motors plus the reward signal,
and evaluate other counts, including the native public lab interfaces.
Do not declare success from predicting the reward on random actions alone.
Compare closed-loop control to neutral and random commands, and include
frozen, scratch and adaptive versions. Keep an unmodified transfer track
and separate labels for any development follow-up.

### Reward forecast follow-up after the first variable-port study

With identical action proposals and learned dynamics on the generated slide,
slow updates averaged −0.454 using predicted changes in reward versus +0.636
when given the two target channels. The first model receives only changes
in readings. Absolute location can matter even when the movement is identical.
Test predicting reward as a function of predicted **absolute** readings instead.
Use a shared learned scalar readout, invariant to sensor reordering. The
reward objective must also update the dynamics weights. No channel names
or target indices are given. Preserve the same data, number of passes and
base model width. Report any extra parameters. Test both a shared readout
using the current predicted readings and one that also sees recent motion.
Compare with the first reward-channel approach on paired development trials
before choosing settings for fresh confirmation. Keep its failure cases.

### Further learning controls after the first 24 comparisons

Keep the same 12 development lives, pretraining episodes, temporal network and
command schedules. Slow Adam led on return reward in the first screen but
lost some source accuracy. Two additional paired tests ask whether there is a
better way to separate lasting learning and short-lived adaptation.

- Hold the Adam scale at 0.0001. Compare a transient displacement which
  fades with a version which carries some displacement into long-term
  weights according to successive gradient signs.
- Fit one shared learning rate or one per parameter tensor on the generated
  pretraining data. Optimize the loss of later observations after a simulated
  Adam update on earlier ones. This directly trains the rate against an outcome.
  The original online gate used agreement between gradients as a proxy.
  Include the cost of the extra calibration passes. Keep rates fixed in life.

On separately seeded [new arrivals](progression.md), compare carrying a
learner through six arms with starting from its birth state on each one.
Test temporal online, slow and frozen weights, the slow GRU and both new pairs.
Use the paired mean first-five-second reward difference on visits two through
six as the main outcome, with each position and each training seed reported.
A persistent advantage on arrivals would give a reason to test for improving
adaptation on more varied bodies. The old route tests returns to paused bodies.

### Is the objective inferred or memorized?

The absolute reward readout dramatically improves centered targets on slide
and contact. It can do this by learning one prior, since every generated task
rewards small offsets. Keep the physics and commands identical, but move the
most rewarding readings away from zero without telling the network where.
During a second test reverse this shift after ten seconds. The observation
function never changes, and no new goal or boundary flag reaches the learner.

Use the same 4,096 generated episodes and four sizes as B. Compare a fixed
absolute reward function with the same function fitted to a distribution
of shifted tasks. Give a third model a short-lived adjustment to the very
same readout, learned through prediction errors on its last eight real rewards.
Test whether this memory helps with both the original and the varied training
set. Control for slow versus frozen weights. The readout has no access to the
generator's choice of channels, offset or reward formula. Test on generated
slide (2/2), contact (5/4), native arm and tracker, including the original
tasks so any loss of skill remains visible. Use development seeds 0–2,
6,000–6,011. Measure whole-visit control and the first and last five seconds
after a goal reversal. Test static, shifted and reversing rewards on the
generated bodies only. The native tasks keep their original scores.
