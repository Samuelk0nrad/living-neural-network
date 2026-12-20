# A brain that can learn what its wires do

## Part 1 — Ten ideas

**Shared assumptions.** One tick is 20 ms. At tick t, the brain receives observation xₜ and valence rₜ attributable to the preceding command uₜ₋₁, then emits uₜ. Confirm this timing with the simulator. Treat larger valence as better. Each idea can use the same port handling described in Part 3. Learning uses only past and present data. Score each forecast **before** updating it. A useful baseline predicts no change.

A module's fit describes its contribution inside a controller. None guarantees permanent retention. All prototype estimates are guesses for 10,000 ticks on one CPU core with single-threaded NumPy, small inputs (roughly 16 features and two motors), excluding simulation and frozen encoders. Line counts are incremental. A 200-second run would keep pace with the body on average. The two [WILD] combinations are unfamiliar to me in this exact form. That is a novelty hypothesis.

### 1. Self-tuning predictive controller

**Pitch**

Learn two things separately. What will moving do to my senses, and how good will that feel? Imagine several short movements, take the first step of the best one, then look again.

**Mechanism**

Maintain two recursive least squares (RLS) regressions. Predict Δxₜ₊₁ from z = [1, xₜ, Δxₜ, uₜ, uₜ₋₁]. Predict rₜ₊₁ from constant, linear and pairwise products of [xₜ₊₁, uₜ]. Cross terms can recover squared distance between unidentified channels. For either feature vector f and target y use

- k = Pf / (λ + fᵀPf), W ← W + (y − Wf)kᵀ
- P ← (P − kfᵀP)/λ, initially 10I, λ = 0.999.

Roll 64 bounded command sequences forward 15 ticks in three constant blocks. Include the shifted last winner, zero and random alternatives. Maximize discounted predicted valence (γ = .99) minus 0.1 times predicted reward standard error from fᵀPf and residual variance. Clip forecasts to recent plausible ranges. Add small independent motor probes. Model form and horizon are innate. Coefficients are learned.

**Fit**

- Live — state differences and plans persist.
- Always learning — both regressions update each tick. Alone they forget.
- Pluggable sensors — grow predictors and their targets.
- Pluggable actuators — append control columns and sample new commands.
- General — assumes smooth local physics and reward.

**Evidence**

[Åström and Wittenmark, 1973, Automatica](https://www.sciencedirect.com/science/article/abs/pii/0005109873900733) analyzed least-squares self-tuning regulation under convergence assumptions. [Nagabandi et al., 2018, ICRA](https://people.eecs.berkeley.edu/~ronf/PAPERS/anagabandi-icra18.pdf) demonstrated learned dynamics and sampled planning in simulated locomotion with specified costs. Learning the cost here is an additional challenge.

**Risks**

Sparse food rewards give almost no gradient. The planner can exploit forecast errors. An unstable pole may fall before probes yield useful data.

**Minimal prototype**

About 220 lines, 15–80 s. First beat constant-velocity prediction at five ticks, then beat random tracking on paired seeds.

**Combines with / conflicts with**

Use 2 and 3. A rapidly changing encoder invalidates the regressions.

### 2. Motor fingerprints from tiny twitches

**Pitch**

Give each motor a faint, independent twitch. Listen for its echo across all senses to recognize when two motor wires have traded places.

**Mechanism**

Keep an internal motor order. Add independent random ±0.06 probes p to physical commands every four ticks with headroom for both signs. Record effects after 1, 4 and 8 ticks. For each delay d, average (xₜ₊d − predicted no-probe xₜ₊d)pₜᵀ/0.06² at probe onsets, using an exponential average over 64 onsets. A baseline learned from pre-probe history reduces variance. Stack delays per motor. Store a reference once two half-samples agree.

Match current columns to references by maximizing summed absolute cosine similarity over one-to-one assignments on healthy shared channels. Dot-product sign gives polarity. After persistent prediction failure, test the proposed signed permutation against identity on 32 subsequent transitions using frozen old dynamics. Switch only for ≥25% lower error, then ramp commands. Delays, probing and matching are innate. Effects and mappings are learned.

**Fit**

- Live — probes ride on ongoing control.
- Always learning — compare recent effects to protected references.
- Pluggable sensors — append echo rows as they mature.
- Pluggable actuators — start unmatched columns at low amplitude.
- General — needs identifiable motor consequences.

**Evidence**

[Pierce and Kuipers, 1997, Artificial Intelligence](https://www.sciencedirect.com/science/article/pii/S0004370296000513) learned sensory features and context-dependent control effects from uninterpreted interfaces. [Bongard, Zykov and Lipson, 2006, Science](https://pubmed.ncbi.nlm.nih.gov/17110570/) demonstrated physical recovery after damage through active self-modeling. Neither establishes this matching rule.

**Risks**

Posture changes can reverse an echo. Feedback contaminates longer lags. Symmetric motors and sensor permutations can make matches ambiguous. Abstain on ties.

**Minimal prototype**

Two motors, 140 lines, 1–5 s. Measure time to correct remapping and false switches per unchanged hour, against an evaluator-only true mapping.

**Combines with / conflicts with**

Protects 1 and 4. Suspend competing rhythmic exploration from 7 during diagnosis.

### 3. Separate memories for bodies and preferences

**Pitch**

When something goes wrong, ask whether the body moved unexpectedly or the outcome merely felt different. Save the old skill while testing an alternative explanation.

**Mechanism**

Keep a library of dynamics models Dᵢ, reward predictors Rⱼ and optional policy snapshots keyed by (i,j). Score each compatible model on actual transitions before updating. Maintain an exponential average of variance-normalized squared errors over 32 ticks, with a variance floor and a log-variance penalty. Compare reward models on **observed** outcomes so bad physics forecasts cannot impersonate a preference change.

If the incumbent exceeds its stable 99th-percentile window loss for 16 ticks, protect its last stable checkpoint. Fit a challenger on the recent 64 transitions. Score on subsequent ticks. Switch after 16 ticks of ≥20% advantage, preferring old models on ties. A reward-only alarm forks only R. Keep learning in the active working copy. Thresholds are innate. Context identities emerge from prediction.

**Fit**

- Live — competing predictions run continuously.
- Always learning — archived copies shield old skills.
- Pluggable sensors — compare only overlapping valid outputs.
- Pluggable actuators — try 2 before creating new dynamics.
- General — context selection uses consequences, never world labels.

**Evidence**

[Wolpert and Kawato, 1998, Neural Networks](https://pubmed.ncbi.nlm.nih.gov/12662752/) proposed gating paired controllers by forward predictions. [Barreto et al., 2017, NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) demonstrated transfer across changed rewards with shared dynamics. Independent online change detection is the experiment here.

**Risks**

Delayed feedback conceals switches. Unexpected targets can trigger needless forks. Arbitrary rewiring may prevent recognizing an old body. An unlimited archive is unsustainable.

**Minimal prototype**

Eight checkpoints per library, 180 lines, 3–15 s overhead. On A→B→A, compare first 100 return ticks to a single adaptive model. Report incorrect forks too.

**Combines with / conflicts with**

Wraps 1 or 4. Shared mutable normalization would corrupt every snapshot.

### 4. Fly mushroom body with a reward-driven motor readout

**Pitch**

Give each situation a small set of active memory cells. If a slight variation in movement helps, make that movement more likely when those cells light up again.

**Mechanism**

Feed standardized observations, differences, previous commands and 0.1/1 s exponential traces to 1,024 fixed random cells with six inputs each. Keep the top 32 responses as binary features. Append normalized linear features and a bias, then normalize the resulting vector h. Draw ξ from a standard normal, emit u = tanh(Wh + 0.2ξ). Learn value vᵀh and actor W.

For the previous sample, set δ = rₜ + .99vᵀhₜ − vᵀhₜ₋₁. Accumulate traces eᵥ ← .95eᵥ + hₜ₋₁ and E ← .95E + ξₜ₋₁hₜ₋₁ᵀ/0.2. With δ clipped to ±2, update v by .02δeᵥ and W by .0005δE. Expansion and sparsity are innate. Action preferences and values are learned.

**Fit**

- Live — sensory and credit traces bridge ticks.
- Always learning — sparse writes reduce interference, with no guarantee.
- Pluggable sensors — append separate winner pools to preserve old winners.
- Pluggable actuators — add zero actor rows and independent noise.
- General — learns directly from scalar feedback.

**Evidence**

[Shen, Dasgupta and Navlakha, 2023, Neural Computation](https://pubmed.ncbi.nlm.nih.gov/37725710/) showed reduced forgetting on associative learning tasks with a fly-inspired circuit. [Degris, Pilarski and Sutton, 2012, ACC](https://sites.ualberta.ca/~pilarski/docs/papers/Degris_2012_ACC.pdf) evaluated continuous actor–critics with eligibility traces, including on a robot.

**Risks**

Tick-wise noise may barely move an inertial plant. Sparse rewards, jittering winners and saturated outputs can stall learning.

**Minimal prototype**

150 lines, 2–8 s. Compare return and retention against linear-only and dense-feature actors with matched exploration.

**Combines with / conflicts with**

Use 3 or 6. Overriding sampled actions with 1 invalidates the actor update.

### 5. Worm-inspired persistence and reorientation

**Pitch**

A worm can climb a chemical gradient by changing direction more often when conditions worsen. Try that rule on motor commands before assuming a large network is needed.

**Mechanism**

Keep a persistent command b, fast and slow valence averages (0.12 and 1.2 s), and 16 fixed random unit motor directions including opposite pairs. Set a switch probability per tick to .005 + .25 sigmoid(−4g − 2), where g is fast minus slow valence divided by running valence deviation plus a floor. Force a choice after 50 ticks. At a switch, sample direction j by softmax of Qⱼ = wⱼᵀh, with 10% uniform choices. Ramp b toward it over three ticks.

Store the start features h from 4. After n ticks update wⱼ by .02h times the error between Qⱼ and the discounted sum of intervening rewards plus .99ⁿ times the new policy’s expected Q. The switching reflex is innate. Which direction to try is learned.

**Fit**

- Live — averages persist across choices.
- Always learning — each movement updates one preference.
- Pluggable sensors — extend h.
- Pluggable actuators — retain old directions and add new ones.
- General — useful when persistence produces coherent motion.

**Evidence**

[Pierce-Shimomura, Morse and Lockery, 1999, Journal of Neuroscience](https://pubmed.ncbi.nlm.nih.gov/10531458/) linked worm reorientation rates to concentration changes and modeled chemotaxis. Scalar reward as the attractant is my assumption.

**Risks**

Falling can require immediate correction. A delayed reward can reinforce the turn that ended a good run. Zero valence removes directional information.

**Minimal prototype**

100 lines, 1–4 s. Compare first reward time and coverage to random switching matched for average hold duration.

**Combines with / conflicts with**

Useful exploration for 9 and 10. Long holds compete with 1 on unstable bodies.

### 6. A fly compass for hidden cycles

**Pitch**

Some sensors describe a repeating motion, like a wheel turning or a joint swinging around. Build a little compass for any cycle the brain discovers, so it can keep estimating phase during a blackout.

**Mechanism**

Every 250 ticks, scan pairs among 16 standardized channels over the last 500 observations. Center and whiten each pair. Retain candidates with small radius variation (coefficient of variation below .15), smooth angular increments and visits to at least 12 of 16 sectors. Fit angular increment by RLS on [1, previous increment, commands, remaining sensors], excluding both candidate channels. Rank by subsequent wrapped error during artificial 10-tick masking.

For the best two candidates maintain 32-bin probability rings. Shift mass by predicted increment using fractional interpolation, blur one bin according to prediction error, then multiply by exp(κ cos(bin angle − observed angle)) when observed and renormalize. Pass circular means and concentration to the controller. Ring geometry is innate. Coordinates and rotation laws are learned.

**Fit**

- Live — phase advances without observations.
- Always learning — update rotation laws and confidence.
- Pluggable sensors — test new pairs alongside incumbents.
- Pluggable actuators — append rotation coefficients.
- General — conditional memory for cyclic structure only.

**Evidence**

[Green et al., 2017, Nature](https://www.nature.com/articles/nature22343) identified fly central-complex circuitry consistent with shifting a heading estimate during turns. Learning the compass coordinates from scrambled channels is an engineering proposal.

**Risks**

No world may expose a sine/cosine pair. Narrow excursions and chance correlations can generate false rings. Disable if masking tests fail.

**Minimal prototype**

120 pairs, two rings, 150 lines, 2–10 s. On held-out blackouts beat linear extrapolation in circular error. Count abstentions.

**Combines with / conflicts with**

Feeds 4. With 1, propagate ring state consistently during imagination or omit it.

### 7. A spinal oscillator bank with learned reflexes

**Pitch**

Give the body a small library of rhythms it can blend with immediate reactions. Let it discover whether a rhythm, steady pressure or a sensory reflex makes movement easier.

**Mechanism**

Keep four phases advancing at 0.4, 0.9, 1.7 and 3 Hz by θ ← θ + 2πf dt modulo 2π. Form q from a bias, standardized channels, differences and all sine/cosine pairs, normalized to unit length. Emit tanh((W + .08D)q), with W initially zero and D a random sign matrix held for 25 ticks.

At block end compute advantage A as discounted block valence plus .99²⁵V(end) − V(start). Update W ← .9999W + .0003 clip(A,−2,2)D/.08. Fit linear V on the start features by a .02Aq update. Resample D while phases run uninterrupted. The rhythm library is innate. Output amplitudes, relative phases, offsets and reflex gains are learned through perturbation.

**Fit**

- Live — phases never restart.
- Always learning — perturbations evaluate changes throughout life.
- Pluggable sensors — add reflex weights.
- Pluggable actuators — grow output rows sharing phases.
- General — a low-dimensional policy family for smooth motor tasks.

**Evidence**

[Ijspeert et al., 2007, Science](https://pubmed.ncbi.nlm.nih.gov/17347441/) demonstrated swimming and walking on a salamander robot driven by a spinal circuit model. [Tumer and Brainard, 2007, Nature](https://www.nature.com/articles/nature06390) showed adult birds could adjust song pitch under selective feedback on natural variation. The update above is heuristic.

**Risks**

Fixed rhythms may impede hovering. Randomly perturbing many reflex gains gives noisy credit and can destabilize balance.

**Minimal prototype**

Four phases, 95 lines, 1–3 s. Compare against the identical learner with oscillators removed on return and command jerk.

**Combines with / conflicts with**

Supply candidate plans to 1. Keep perturbation tests separate from 2.

### 8. [WILD] Teach a missing sensor to request a movement

**Pitch**

While a sensor still works, ask which tiny movement would reveal its reading through the other senses. If it dies, the robot might briefly rock itself to recover a missing measurement.

**Mechanism**

For one channel y at a time, randomly inject a small two-tick pulse and its two-tick opposite on one motor, or do nothing. Stratify by coarse starting state. For each probe j train two ridge predictors of **pre-pulse** yₜ, one using remaining history only and one adding the next four ticks of surviving sensors and executed actions. Exclude y from both inputs. Record the out-of-sample squared-error reduction relative to the first predictor. Subtract the corresponding no-pulse gain and a measured valence cost, in standardized units. Keep lower confidence bounds per state and probe.

After failure, request the best positive-bound pulse only when the passive estimate is uncertain. Feed the recovered lagged estimate through four stored dynamics steps to the present, with an uncertainty flag. Pulse shapes are innate. The diagnostic movement and decoder are learned.

**Fit**

- Live — reconstruct while controlling.
- Always learning — rotate masked targets while present.
- Pluggable sensors — each gets a chance to teach a substitute.
- Pluggable actuators — add pulse choices.
- General — requires movement-dependent observability.

**Evidence**

Closest work, [Fishel and Loeb, 2012, Frontiers in Neurorobotics](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2012.00004/full), selected exploratory movements to distinguish textures. Here a live sensor supervises its own future replacement.

**Risks**

Feedback commands can leak y. During calibration generate all four base commands from masked history. Motion may make control worse. No unique information can be recovered without redundancy.

**Minimal prototype**

Five probe choices, 16 state clusters, 180 lines, 3–12 s. Beat passive imputation and random pulses on hidden-channel error **and** post-failure return.

**Combines with / conflicts with**

Reuses 1 and 2. Avoid simultaneous identification probes.

### 9. [WILD] Learn the value of things that disappear

**Pitch**

What if a useful clue to eating is that something suddenly vanishes? Learn whether making specific sensory patterns disappear tends to feel good, then seek or avoid those endings.

**Mechanism**

Keep 32 online prototypes of active sensory patterns from local image patches when shape is available, or groups of co-active channels otherwise. Track each prototype’s maximum similarity across locations. Register an ending when similarity drops below .3 for three ticks after exceeding .8 for five. Suppress events from invalid ports. Save a 20-tick history.

Fit valence by ridge regression on ending indicators at lags 0–5 and a bias, retrospectively aligning confirmed endings to their first missing tick. Learn a second model predicting each ending within ten ticks from starting features and a held motor direction using logistic updates w ← w + .02(target − probability)h for that direction. Score directions by predicted ending probabilities dotted with learned values summed over lags. Explore 10% of choices. Boundary detection is innate. Patterns, consequences and desirability are learned.

**Fit**

- Live — a rolling history supports delayed credit.
- Always learning — rapidly refit values after a reversal.
- Pluggable sensors — add a prototype pool per port.
- Pluggable actuators — extend the movement choices.
- General — biased toward intermittent contact and consumption.

**Evidence**

Closest work, [van Seijen et al., 2017, NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/1264a061d82a2edae1574b07249800d6-Abstract.html), showed benefits of decomposing reward on Ms. Pac-Man. The speculative step is discovering components from disappearances alone.

**Risks**

Looking away could masquerade as eating. Prototype drift can erase old meanings. Freeze established prototypes and test on deliberately induced view changes.

**Minimal prototype**

Eight directions, 160 lines, 4–20 s. Compare prediction of future reward spikes against using pattern presence alone, then measure actual food intake.

**Combines with / conflicts with**

Supplies events to 10. A dense quadratic reward model in 1 misses sharp endings.

### 10. Successor features for changing appetites

**Pitch**

Remember which experiences usually follow a movement separately from how desirable each experience is. If the same food turns poisonous, change the score assigned to that experience and reuse the forecasts.

**Mechanism**

Define 24 transition features φ, including a bias, sensory changes, selected squares and sparse events from 9. Fit r ≈ wᵀφ by RLS. At each five-tick decision boundary compute Φ, the discounted sum of the five observed feature vectors. Keep a vector forecast ψ(s,a) = Mₐh(s) for each of 12 bounded motor directions including zero and opposite pairs. Select the next action b by 10% random exploration, otherwise maximize wᵀψ(s′,b). Update the previous action’s matrix by

Mₐ ← Mₐ + .03[Φ + .99⁵ψ(s′,b) − ψ(s,a)]h(s)ᵀ.

Use normalized h from 4. The action library and discount are innate. Learn the future occupancy of features under the evolving policy. After a reward alarm, increase adaptation of w while keeping M. Continue correcting M as behavior changes.

**Fit**

- Live — forecasts extend across every boundary.
- Always learning — separate forecast and reward updates.
- Pluggable sensors — add rows to M and entries to w.
- Pluggable actuators — add directions and forecast heads.
- General — best when preferences change faster than physics.

**Evidence**

[Barreto et al., 2017, NeurIPS](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) demonstrated transfer in navigation and simulated arm control. This cheaper single-policy version lacks their library of reusable policies.

**Risks**

Old forecasts reflect old choices. Avoided outcomes may be unknown. High-dimensional motors need too many directions.

**Minimal prototype**

128 state features, 140 lines, 2–8 s. Beat scalar action-value learning with identical features and choices on cumulative regret over 500 ticks after reversal.

**Combines with / conflicts with**

Use 3 for changed physics. Replace 9’s short-horizon direction scorer when testing longer credit.

## Part 2 — My top three

1. **Self-tuning predictive controller (1).** Best first build for tracking, reaching and possibly hovering. Every transition teaches physics even when reward is flat. In days we can separately measure action-conditioned prediction, reward prediction and planning quality. If both forecasts are good and control is poor, inspect the planning horizon and action coverage. Its weakest properties are retention and generality under sparse feedback.
2. **Separate memories for bodies and preferences (3).** Highest marginal benefit for lifelong learning once 1 can control anything. It addresses a harder question than initial learning. Can the brain tell which prior skill still applies? Compare against 1 alone and an evaluator-selected archive entry. The gap separates recognition failure from a poor stored skill. This is a wrapper, so the second runnable brain would be 1 + 3.
3. **Fly mushroom body with a reward-driven motor readout (4).** Best independent neural baseline. It handles ongoing control and growing ports with little machinery, and it can exploit cues whose future appearance is hard to simulate. I rank it third because noisy exploration and delayed credit could consume the whole run. Sparse versus dense readouts isolate whether the animal-inspired representation actually helps retention.

Use identical port handling, command bounds and seed schedules across these builds. Add 2 as a controlled intervention after measuring unaided motor recovery. I would leave the spiking circuit out of the first comparison. Later, replace only 4’s random expansion with spike counts at matched feature budget and judge by return and delayed prediction.

## Part 3 — The system I would build

**Start with 1 + 3 + 2, then add 4 as an alternative controller.** Keep a single clock and continuous history. Store enough state to audit each choice.

~~~text
sensors → port buffers → features and validity → model library → planner ─┐
             ↑                 │                    ↑                    ├→ selector → motor adapter → body
             │                 └→ sparse actor ─────┼────────────────────┘                   │
             └──── observed outcomes and valence ───┴──── executed commands and probes ──────┘
~~~

**Every tick.** Resolve outstanding predictions, score compatible memories, then update the active models by RLS. Save the next sensory forecast in original units with its timestamp and validity mask. Feed actual commands through the current motor mapping when modeling movement. Both controllers see the same causal history. Default to the planner. When its rolling 250-tick reward error fails to beat a running-mean predictor, try the actor for 100 ticks at a time, alternating with planner blocks. Track mean valence per controller within each context. Once both have five blocks, favor the better one with 10% trials of the other while forecasts remain weak. This heuristic can confound controller quality with starting conditions. Log block starts. Train 4 only on its own sampled transitions, ending actor credit traces at handoff. During actor blocks use its recorded exploration for control and defer dedicated motor probes.

**Plugging in.** Treat names only as routing handles. Allocate stable per-channel slots, validity, age, running center and scale, and short/long traces. Use raw standardized vectors, small image grids when available, otherwise a fixed projection or a supplied frozen embedding. Never infer image width from a flattened size. Accumulate calibration for 64 valid ticks, then lock scaling per memory. Append zero-initialized coefficients and independent covariance blocks. Run an expanded predictor alongside the original. Admit the new features gradually if they improve subsequent reward or existing-channel predictions over 200 ticks. Give the actor a separate sparse pool and trial its contribution too. A new actuator starts at zero, receives small probes, then gains range as effect estimates stabilize. If no effect appears, cautiously increase probe amplitude in simulation.

**First minute.** During the first two seconds collect varied short commands and update models immediately using provisional scales, refitting buffered samples when scales lock. Begin short plans as soon as they beat persistence, expanding from three to fifteen ticks as forecasts improve. By ten seconds attempt a fingerprint reference. Through sixty seconds keep probing, scoring and comparing controllers. These are opportunities, never scheduled world changes. A body that falls irreversibly before useful feedback needs a recoverable simulator or an independent protective controller.

**Failure and retention.** Mask disconnected or nonfinite channels immediately. For suspiciously constant channels compare expected versus observed variation before reducing trust. Impute briefly from dynamics and expose uncertainty. Never train on imputed targets. On sustained surprise try 2, then 3. Preserve stable checkpoints including scales, feature projections, motor mapping and actor weights. On return, warm old predictors with current history and score before allowing writes. Reuse requires recognizable observations. If an old body returns with a fresh sensor permutation, this design may need to relearn alignment. Report archive occupancy and evictions alongside retention.

## Part 4 — Three changes to the bench

1. **Separate recall from relearning and remove identity leaks.** Randomize dwell times, attachment order, names and event order. Include two bodies with identical port shapes. Run A→B→A with both preserved and freshly permuted wiring as separate conditions. Log the live return curve. In evaluator-only copies at return, compare the returning controller with weight updates disabled against a fresh controller and the saved pre-departure skill under matched disturbances. Keep recurrent state advancing. The main life continues untouched.
2. **Require memory and useful motor predictions.** Briefly hide a moving target behind an occluder. Construct paired histories with identical current observations but opposite hidden velocities. Compare live performance against an evaluator copy deprived of recent history. On sampled simulator copies, branch from the same state under two different commands and score predicted differences at 1, 5 and 15 ticks against persistence and constant velocity. This exposes predictors that ignore commands and controllers that ignore history.
3. **Make adaptation necessary and measurable.** Insert an unpredictable change to a hidden motor gain. Later add either a noisy measurement of that gain or a shuffled copy with identical marginal statistics, on matched seeds. Include a silent stuck sensor and sham events. Compare return and recovery with an evaluator copy whose learned parameters stopped changing just before the intervention. Report paired uncertainty, false alarms and failures to recover. Ensure random exploration can occasionally reach reward and that every world permits recovery without a brain reset.
