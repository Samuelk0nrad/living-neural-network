# Choosing the next experiments

20 December 2026. These are candidates. The three current builds keep their
places until each is measured or parked. The first combined run simply wires
together the existing layers. It has no new learned policy. See the [tree](../TREE.md)
for active status and for the earlier independent proposals.

## How to decide

The goal is one continuously learning controller across bodies. Prefer a
failure that occurs in several bodies, a short experiment that could disprove
the explanation, and a change that can be removed to measure its contribution.
Give extra weight to learning to fly with imperfect sensors. A result in a
single favorable seed is a pilot. Keep the tests with seeds 3–5 away from
builders. The common benchmark uses seeds 0–2. A life already seen by a builder
cannot become a blind test by renaming it.

| Candidate | Why it could help | What could go wrong | What to test first |
|---|---|---|---|
| Remember tools and bodies, L1, L2, L33, L62 | The core learns quickly, yet it can erase old wiring and damage a remembered arm | A context per connector set could look good on a body switch while missing a cable change with no plug event | Separate the unchanged-port motor reversal from the body return. Compare fast and slow models, a bounded collection, and the original core |
| Hold a noisy body, L50 | With noisy sensors the exact detector misses the rescue, and the model has trouble learning from a noisy difference | A detector may claim to see a fall at a wall. Averaging may delay the control loop until it cannot stabilize the vehicle | Measure event precision and recall without changing any action. Then compare predictions of the same held pushes at several delays |
| Steering from actions that last, L68 | The initial forecast audit found useful one-step information and poor predictions over half a second. A brief command reversal can look useless to a slow body | Good average forecasts can still rank opposite requests incorrectly. A constant command can drive into a wall | Predict action differences and the sign of the improvement at several horizons in copied states, while the brain still sees only its wires. Compare navigation to random persistent runs |
| A program for a sparse reward, L4, L5, L75 | The forager can lose the very evidence for food when it eats it | Chasing novelty can pay for collisions, or reward repeating a mistake | Fit reward on the transition into contact. Compare against identical trials with shuffled rewards and against a straight-run baseline |
| Repair the spiking or reinforcement core, 2.1 / 3.1 | A competing learner would reveal which assumptions about planning matter. A spiking module could supply adaptive temporal features | A full rewrite is costly and may still lose to a simple trace | Keep the short gates in the original briefs. Compare spiking features with two leaky traces and matched random features |
| More camera representations | The frozen image network may recognize a texture that the previous encoder cannot distinguish | Recognition and learning what is good are separate problems. A larger encoder can make the control loop worse | Await the paired pretrained, random and pooled controls. Then locate a loss in representation, valuation or steering before replacing anything |

## Evidence behind the choices

### Fast correction and retained memories

[Smith, Ghazizadeh and Shadmehr](https://doi.org/10.1371/journal.pbio.0040179)
found that two processes with different rates of adaptation and retention
explain features of short motor-learning experiments. [Wolpert and Kawato](https://pubmed.ncbi.nlm.nih.gov/12662752/)
proposed using predictions to assign responsibility among paired motor
models. [Heald, Lengyel and Wolpert](https://www.nature.com/articles/s41586-021-04129-3)
modeled the creation, use and updating of motor memories through inference
about context. These papers motivate two separable tests.

1. Can an older mapping predict a return before relearning could explain the
   result? Compare forecasts on the incoming observation before it updates
   either model. Log which model was selected and when it changes.
2. Is an arm remembered immediately and then damaged? Track the first update
   sizes and errors in the first 5, 5–10, 10–30 and 30–60 seconds. A diagnostic
   can withhold an update on a copied brain to isolate the cause. The proposed
   controller itself must continue to learn.

A deliberately unusual control is a temporary vote of known bodies on a
single weak test action. Choose a safe bounded action where two models predict
different readings. The next measurement can settle the disagreement more
quickly than another second of ordinary movement. An important negative
control reverses the action without consulting the vote (L76).

### How to learn a balance loop from bad readings

[Ristroph and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC2841947/)
perturbed flying fruit flies and measured the course correction. This is a
reason to measure response time and residual error after a disturbance.
It does not specify the sensors or the gains of a quadcopter.

[Gilson and Van den Hof](https://www.sciencedirect.com/science/article/abs/pii/S0005109804002845)
studied instrumental variables in identification under feedback. [Zhang and
colleagues](https://arxiv.org/abs/2504.09057) analyze estimation of linear
systems from noisy observations. Here, sensor noise contaminates both the
observation used as a predictor and the difference being predicted. Test
whether earlier, independently varied commands provide a better signal for
the motor response. Check whether there is enough independent variation
before trusting a fit. The lab has nonlinear contact, biased actions and
rescues, so none of the paper guarantees carries over directly.

One control should separate event detection, pose selection, model quality
and recovery. In an observer-only diagnostic allow the true event times to
label the measurements. The candidate brain never gets the labels. If even
a correctly marked dataset produces the wrong response, the detector alone
cannot be the explanation.

### Predict a choice, then take it

[Dosovitskiy and Koltun](https://vladlen.info/papers/learning-to-act.pdf)
used the prediction of future measurements for action choice. [Asadi and
colleagues](https://arxiv.org/abs/1905.13320) studied how errors compound when
a model predicts many steps by repeated application. [Hansen, Su and Wang](https://arxiv.org/abs/2203.04955)
combined planning with a learned estimate beyond the rollout. These lead
to three different tests in this lab.

- Use the actual average command over an interval to predict the change in
  each reading and in valence. Score a forecast before learning its outcome.
- Measure whether the model ranks opposing sustained actions correctly on
  states it did not learn from. Check against randomized command labels
  and a model that ignores commands.
- Compare direct forecasts with a short model plus a delayed value estimate
  (L36). Count reached targets, time airborne and crashes separately. A rising
  average can come from simply staying alive.

[Demir, Kadakia and colleagues](https://elifesciences.org/articles/57524)
measured walking flies using the timing of intermittent odor encounters to
bias stochastic movement. A control worth trying here is to let the time
since a positive event set the duration of a random run. It needs no model
of a sensor's meaning. Compare against the same run lengths in shuffled order
to isolate whether timing matters (L75).

## What would change the ranking

The [flight recording study](flight-evidence.md) narrows the next decision.
Approach remains the priority for steering. On the obstacle course, compare
the cost of an independent collision warning to what the steering learner can
avoid by planning alone. Keep avoidance pending until a warning shows useful
lead time on fresh trials and a change of command can actually alter the outcome.

Prefer correcting a demonstrated bottleneck in the combined brain over
building a more elaborate version of a layer that already works. If a
simple run-and-tumble policy reaches more targets than the planner, keep it
as an explicit control. If filtering and action history interfere, measure
both orders and each alone on public lives before adopting either in a
combined controller. A new component should keep ordinary plug events,
working bodies and motor adaptation intact, with regressions listed per
seed. A branch without a repeatable gain leaves its code, failure and next
ideas in the tree.

### Which test can select a maneuver?

The intervention study asks two different questions. A four-second copy
can show whether a change of command affected a particular impact. The
next ten minutes show whether that command leaves the pilot in a better
position for the next turn. After the first different action, the two
flights can face different obstacles and even spend different amounts
of time recovering. The length of a rescue sequence matters, too.

[Ross, Gordon and Bagnell](https://proceedings.mlr.press/v15/ross11a.html)
analyze the learning problem that arises when earlier decisions determine
later examples. They study imitation. This lab has no demonstrator, but
the dependence of later observations on earlier actions still applies.
[Waymo's Waymax](https://waymo.com/research/waymax/) separates replayed
traffic from simulated reactions to a changed situation. Here the obstacles
stay fixed. The position, momentum and next warning change with the pilot.
Use copies to diagnose action effects, then require a complete free-running
trial before accepting an intervention.

A second question is whether a movement cue should always have the same
effect. In [Reiser and Dickinson's tethered fly study](https://pubmed.ncbi.nlm.nih.gov/23197097/)
slow visual expansion could attract a fly while rapid expansion elicited
avoidance. Our range readings are a different signal from the optical flow
in that study. The transferable question is whether a change should be
judged relative to motion the animal itself caused. Test the interaction
of movement and the unexpected part of a reading, with matches for speed,
starting distance and warning count. The learner would need to discover
that relation from the stream. A sensor label or known obstacle position
is allowed only in the diagnostic.

For the next steering trial, record progress, crashes, targets and average
feeling on the **whole route**. A short local advantage alone cannot
justify shipping a maneuver. On clean public tests, an improvement that
vanishes on a new set of layouts is a reason to stop or simplify.

### Which parts of a motor memory should survive a fall?

A failed prediction has at least three explanations here. The motors
changed, the controller took the body far outside its experience, or
an unusual incoming reading confused the learner. The observations
available at impact can make these hard to distinguish. The [paired
relaunch test](flight-evidence.md#can-the-last-controller-still-hold-the-body)
isolates the first two explanations in copies of the same situation.

Three studies suggest different experiments for a future branch.

- [Muijres and colleagues](https://pmc.ncbi.nlm.nih.gov/articles/PMC5206612/)
  measured how fruit flies adjusted their wing strokes and body orientation
  after losing part of one wing. The causes of unequal turning force and
  inadequate lift could be separated. L91 asks if a learned predictor can
  retain motor responses that remain reliable while it re-estimates a
  single changed response. Commands normally vary together. Compare with
  a deliberately incorrect choice of motor, and measure error on later,
  unused commands. A good fit to the original crash is insufficient.
- [Mueller and D’Andrea](https://hiperlab.berkeley.edu/wp-content/uploads/2018/05/2014_StabilityAndControlOfAQuadrocopterDespiteTheCompleteLossOfOneTwoOrThreePropellers.pdf)
  gave up holding a fixed heading and controlled the direction of a
  spinning vehicle. They tested losses of one and two opposing propellers
  experimentally and a three-propeller loss in simulation. Their
  controller used a known machine. L92 asks whether this lab could
  discover a controllable subset of motion from its own experience. Keep
  target approach and hits in the evaluation. A learner might appear
  stable by abandoning every direction needed to reach a target.
- [Cully and colleagues](https://arxiv.org/abs/1407.3501) used a map of
  behaviours built before deployment to guide trials after robot damage.
  The lab starts each life with no saved motor skill. L93 instead keeps
  a few *different* successful corrections from earlier in the same life.
  Compare retaining the most recent, the longest-lasting, and the most
  different correction under the same storage budget. Measure how long
  each takes to select and how often the first choice causes a new failure.

The quickest test is still L86. Determine whether the lost controller
was usable, and whether a learned change detector can reject a bad one
quickly enough. Compare with continued learning after the first few
seconds. Only pursue L91–L93 if that fails to resolve the problem or if
the tests reveal a separate cause of failures. No algorithm here can
read which part of the simulator changed.
