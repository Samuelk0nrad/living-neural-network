# Meta-fitting the initial predictor

## Frozen design

This experiment tests whether ordinary prediction training can be improved by
training **all initial predictor weights** to make one recent-data gradient
update useful. The method is a first-order MAML style objective, motivated by
Nagabandi et al.'s dynamics-model prior adapted on recent experience and the
first-order approximation to MAML. It tests predictive adaptation; it does not
claim that prediction loss is equivalent to closed-loop control.

### Data and task episodes

For each of six fresh initialization seeds 110–115, generate the same 4,096
episodes of 32 transitions from the four-family, varied-physics two-sensor,
two-motor generator used by the round-five anchor. Preserve generator RNG,
episode order, commands, boundaries, and all 131,072 transitions across
conditions. Each episode is one meta-task. Its first 16 causal rows are support
and its last 16 are query. Query histories include preceding real support
observations and commands, as they would online, but no future labels. No row
or history window crosses an episode boundary. The eight-position input history
is built causally within each episode.

### Primary meta-fit

Initialize the existing 3,750-weight Temporal predictor from the shared seed.
On each sampled episode, calculate the existing predictor's normalized
pseudo-Huber delta-prediction loss on the 16 support rows and one gradient over every weight and bias. Apply one
SGD-style inner step with fixed alpha=0.001 or 0.01 to a temporary copy of all weights.
Calculate query loss on the 16 later rows using that adapted copy. Update the
real initialization by the query gradient evaluated at adapted weights,
without differentiating through the inner gradient (first-order MAML).
Vectorize each meta-batch over 32 distinct episodes. Train for six passes over
all 4,096 tasks: 768 outer updates and 24,576 inner adaptations. Use the
existing Adam implementation at outer rate 0.002. Predeclare two inner rates,
alpha=0.001 and alpha=0.01; otherwise keep the recipe fixed. Do not fit alpha
or add task labels, reset signals, or extra model components.

### Matched controls

1. **Ordinary pretraining:** same initialization, episodes, support/query
   partition, outer batches, number of passes, and outer Adam updates. For each
   task, compute the prediction gradient at the unadapted initialization on
   its 32 rows and average across the same 32 episodes. This uses all 131,072
   rows once per pass (786,432 row presentations total). Meta-fit also presents
   all 32 rows per task once each per pass (the 16 support plus 16 query rows),
   so row presentations match; it performs two gradient evaluations per task
   rather than one. Report this additional compute explicitly.
2. **No-inner sham:** same task schedule and compute shape as meta-fit, but
   evaluate the query gradient at the unadapted initialization and discard the
   calculated support gradient. This tests whether any apparent gain comes
   from the split/query objective or simply the extra gradient calculation.

The primary comparisons are both meta-fit rates versus ordinary pretraining.
The sham is a secondary control. Do not use any evaluation trajectory for fitting.

### Evaluation and accounting

For each pretraining seed, use four paired independent instances per
condition: progression seeds 18000–18023 and return-life seeds 18100–18123,
paired by seed and schedule. Progression alternates independently wired
ordinary and delayed arms; every continuing and birth-copy learner receives
the same eight opening commands on each body. Report first-five-second and
whole-visit reward for carried and birth-copy learners separately, then their
paired difference. This separates initial control skill from any benefit of
prior adaptation. For return lives report absolute first-five-second reward,
whole-visit reward, and the paused-copy gap where available. Report per-seed
means and paired wins, source prediction RMSE before and after on independent
four-family varied physics data, held-out prediction error after support
adaptation, and crashes.
Use separate deterministic generator seeds for fitting, source RMSE and the
fresh adaptation panel. Fresh-episode query prediction loss is measured before
and after the declared single support update for both rates. In progression
and return trials use the existing slow online rule (rate 0.0001) for every condition. The meta-fit alpha is only the offline
training update; it is not the deployment learning rate.

Count generator episodes/transitions, unique rows, row presentations, support
and query gradient evaluations, inner steps, outer minibatches, outer Adam
updates, and parameter count. Every condition has the same 3,750
parameters, data and outer update count; distinguish additional meta-fit
compute from additional data. Use CPU with OMP_NUM_THREADS=1,
MKL_NUM_THREADS=1, and OPENBLAS_NUM_THREADS=1. The implementation and smoke
pilot must not inspect reserved/private exam data or mutate live sessions.

## Research basis

- Nagabandi et al., [Learning to Adapt in Dynamic, Real-World Environments
  Through Meta-Reinforcement Learning](https://arxiv.org/abs/1803.11347),
  train a dynamics-model prior for good prediction after adapting on recent
  experience.
- Finn, Abbeel, and Levine, [Model-Agnostic Meta-Learning for Fast Adaptation
  of Deep Networks](https://proceedings.mlr.press/v70/finn17a.html), optimize
  initialization parameters for post-update task performance. This experiment
  uses its first-order approximation to keep fitting feasible in NumPy.

The held-out starts are intentionally independently wired. They distinguish
whether the initial model is already better from whether its learning rule
benefits from prior visits. A gain in reward alone will not establish that the
gradient update caused faster adaptation; the paired birth-copy comparison and
post-support prediction measurements are required.
