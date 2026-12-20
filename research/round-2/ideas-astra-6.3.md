# Round 2 · What the body can teach before reward arrives

**Build a learned stabilizer and keep the planner above it.** I could get the scrambled quad to stay aloft on twelve fresh seeds from about 25 simulated seconds of experience. With small continuing probes and a bias correction it also stayed airborne for the rest of 20-minute lives on the original three seeds. It still had no way to pursue the target. That separates two experiments we can run and debug independently.

## Part 1 · Diagnosis

Numbers below use the supplied JSON files, including their negative, unclipped life scores. Five-minute means average consecutive groups of 30 ten-second bins. The new suite adds a senses property, changes the retention gates and uses a fixed sonar yardstick. Compare paired life scores first. Also, `measure("blink")` calls the **all-tick** mean “visible”. Only “hidden” actually selects a subset.

### Planner

**1. The learned definition of success drifts.** Arm performance by quarter is .46, .33, .42, .22. I reran the default planner through `live` on seeds 0–2, recording actual commands, joint stops and model norms. Then I drove each arm with the recorded commands, refitting the same models. Raw valences matched within 3×10⁻⁸ and I checked forward weight norms every second.

Every 50 ticks after birth I tested 25 held commands (all pairs from 0, ±.4, ±.9) for 25 ticks from the current state, holding the target fixed. For diagnosis only, I used the arm equations to score each choice. **Loss** below is the best true discounted mean valence in that grid minus the true score of the command each model chose. Lower is better. The 3,597 samples are correlated.

| Five-minute window | At either stop | Raw valence away from stops | ‖reward weights‖ | Both models learned, loss | Exact physics only, loss | Exact reward only, loss |
|---|---:|---:|---:|---:|---:|---:|
| 0–5 | 26% | −.054 | 8.3 | .112 | .075 | .050 |
| 5–10 | 34% | −.185 | 8.6 | .099 | .085 | .045 |
| 10–15 | 32% | −.073 | 11.4 | .108 | .099 | .035 |
| 15–20 | 39% | −.459 | 16.6 | .146 | .116 | .041 |

The builder's end stops matter. But seed 0's stop fraction **fell** from 27% to 7% while raw valence fell from −.27 to −.54. In the last quarter away from stops, giving the model exact physics reduces loss from .161 to .123. Giving it exact reward reduces loss to .036. Fix reward first. In `valence_values`, separate hinges on every wire let posture and speed substitute for distance within a narrow recent trajectory. The true feeling depends only on the length of one vector. At λ=.999, a minute-old example has weight .05 before covariance capping. A locally accurate fit can misrank unfamiliar reaches. The comparison isolates ranking errors on visited states. It cannot establish how much of the decline comes from changing state difficulty or predict closed-loop gains from replacing MPPI.

**2. Control can destroy the evidence needed to recover.** The second thruster plateau is mostly one bad life. Same live reruns, last five minutes. Wall means either coordinate at its exact limit. Probe is the mean logged noise scale across motors.

| Seed | Raw valence | Wall ticks | Mean absolute new command | Mean absolute new-axis error | Probe |
|---|---:|---:|---:|---:|---:|
| 0 | .864 | .01% | .177 | .027 | .101 |
| 1 | −.998 | 97.0% | .598 | 1.598 | .114 |
| 2 | .719 | 1.72% | .171 | .159 | .096 |

Seed 1 was already at a wall 71% of minutes 10–15. It ends with the **largest** probes and commands on the new axis. This contradicts a general failure to exercise the new motor. Outward pushes zero the velocity, valence saturates and small probes rarely reverse sustained pressure. The failing seed even has the smallest late smoothed reward error (mean square-root of the logged MSE .018 vs .038 and .046). At the opposite extreme, zero planner reward weights make the forager's plan scores identical. Its short random actions rarely create a bite. Within the final `rule_swap` segment the bins vary despite a fixed normalization. Constant zero valence cannot describe that whole life.

**3. Missing signals, rewiring and ordinary motion share one update.** `_recent` treats blanks as measurements. `fail` leaves the port attached. Blink's visibility bit is scrambled but informative, so the builder's “zero means on target” is only a hypothesis. During a blank the model also trains on fictional transitions. Sonar holds nine times then reports accumulated motion plus noise. This does **not** imply one tenth of the true mean displacement. After a motor flip, the same RLS fit clips persistent errors as outliers. After a body switch, old history and the shared reward bias survive. Worse, `RLS.update` touches an active principal covariance block while leaving cross-block entries untouched, so positive definiteness of the full matrix is no longer guaranteed. This is a code risk. I did not observe divergence. `_imagine` also reads full weights even though learning masks columns.

### Reinforcer

**1. Slow feedback for fast motion.** Tracker five-minute means rise from −.29 to .38, .71 and .83. Arm sits at .10 in all four windows, cartpole finishes at −.05. A single scalar surprise trains every motor-feature pair. The actor trace retains `(.99 × .98)^50 ≈ .22` after one second. The body can be demonstrably accelerating the wrong way many ticks before valence reveals this. After reversal the two five-minute means are −.35 and −.36. I agree on weak credit. I wouldn't infer erasure of the original policy from `kept=.34`. The first 30 seconds back score −.04 and the remaining state, input scaling and wall position have changed too. Inspect the motor response separately.

**2. The exploration correction still has bias near the stops.** The innovation finding is worth keeping. But in `step`, subtracting the clipped expected command differs from subtracting the expectation of a clipped command. At a predicted command of +1, every outward surprise is zero and every inward surprise is negative. The update also ignores the slope of tanh. Perturbation size stays .3 even when balancing. The builder's noise sweep already argues against fixing this with one smaller number.

**3. Adding ports changes the old controller.** In `_features`, all linear gains depend on live input count and every pool's gain depends on total winners. Doubling the live inputs already shrinks old linear contributions by 29%. The scaler moves, and the valence pool made with the first body samples that body's wires. Actor rows survive detachment, but the shared critic, its trace and return scale keep changing. The size of this contribution to the .83 → .52 junk gap is unknown. The first tracker return (.68 → .76) remains encouraging.

### Spiker

**1. A failing learner underneath.** With the core removed, tracker moves from −.46 in the first quarter to −.09 in the third and −.17 in the fourth. It credits the whole correlated noise with σ=.6. A correct update sign on one frozen run doesn't establish unbiased credit. Even a useful weight receives only `exp(−600/100) ≈ .0025` of its prior magnitude after ten active minutes without reinforcement. This directly conflicts with retention.

**2. An expensive bottleneck.** The living, frozen (`spiker-plastic.json`) and absent cores finish tracker at −.43, −.41 and −.17. The white-noise feature control is persuasive, with a confound. Adding 484 standardized channels to 16 raises `power` roughly thirtyfold, dividing every useful actor update by the same factor. The critic's denominator grows too. Separate dilution from interference by matching the update on the useful block. A negative median linear decoding score in undriven cells does not prove zero nonlinear mixing.

**3. The information that survives is poorly matched to the job.** A 50 ms trace retains about two billionths of an isolated spike after one second. Slower threshold and rate state exists in `Network.step`, but the readout never sees it directly. Homeostasis trades away sustained position accuracy while limiting overload (forager about 17 vs 75 Hz in seed 0). Freezing all plasticity recovers little control. The ablations also consume different random draws before exploration when the core is removed. Match noise streams in the next test.

## Part 2 · Improvements

Each **Fixes** number is a judgement about a paired change in the named life metric, before clipping, unless units say otherwise. These are hypotheses, never additive promises. New lives lack a comparable baseline. For those I give targets or physical measures. [WILD] marks combinations I haven't seen tried in this form. Novelty is unverified.

Throughout, fit on the last **executed** command. Score predictions before updating. RLS means `k=Pf/(λ+fᵀPf)`, `W←W+(y−Wf)kᵀ`, `P←(P−kfᵀP)/λ`, or its ridge equivalent via stored normal equations. Use separate covariances for different validity masks. Use the brain RNG for every draw.

### Planner

#### P1

**Name and pitch** — **Distance and posture tests.** Learn when only the length of a group of readings matters. Ask whether the same feeling survives changes of pose.

**Fixes** — Arm final +.18, arm_flip after +.12, drone final +.06.

**Mechanism** — Beside `_val`, give every valid port a tiny RLS head on `[1, ‖x‖, tanh(‖x‖/s)]` for fixed log-spaced scales s and a separate additive hinge head. Include the existing joint head. Keep 32 examples per reward octile using reservoir sampling, per preference context. Each tick fit on the new observation and one old example. Score heads on future 2-second blocks, plus paired differences `((rᵢ−rⱼ)−(ŷᵢ−ŷⱼ))²` across separated poses. Mix using `wᵢ∝exp(−EMA(lossᵢ)/.02)` with hysteresis. Bound imagined scores to observed support plus a small margin. Check held-command loss again.

**Evidence** — Untested. Part 1 tests the upper bound from perfect reward on a fixed choice set.

**Risk** — A port can mix distances with unrelated units. Replay can preserve an obsolete preference.

**Collides with** — Unpartitioned replay across rule changes, which trains contradictory labels.

#### P2

**Name and pitch** — **[WILD] Give the losing command a veto.** If pushing harder has stopped working, briefly let the opposite command overrule the planner.

**Fixes** — plug_motor after_final +.28, tracker learn +.03, arm final +.06.

**Mechanism** — After `_plan`, store each motor's signed pressure average and response column `bⱼ` learned by RLS on differences and probes during responsive motion. At poor valence after 15 ticks of sustained drive and <15% of usual response along `bⱼ`, compare a four-tick inward pulse with the preceding push. Measure release by `−sign(ūⱼ)bⱼᵀ(Δx−predicted drift)/‖bⱼ‖²`. If positive beyond twice prediction noise, extend to 12 ticks, retire the stale warm start and record a one-sided constraint. Fit a logistic stall predictor `w←w+.03(stall−σ(wᵀf))f` on state and proposed drive. Penalize predicted repeats in `_imagine`.

**Evidence** — Untested. Seed 1 establishes the failure mode.

**Risk** — Load-bearing pressure can be essential. Abstain on unstable modes or symmetric loss of response.

**Collides with** — Concurrent motor remapping tests. Resolve the wiring first.

#### P3

**Name and pitch** — **Dead reckoning between fresh readings.** Keep moving the internal estimate even while the last reading is held or a sensor disappears.

**Fixes** — blink hidden +.80 (about .33 before clipping), lose_sensor after +.55.

**Mechanism** — Before `_recent`, track inter-change intervals, blank runs and innovation variance per port. Quarantine an abrupt whole-port blank after varied input. Compare persistence and motion forecasts when readings resume. Learn displacement between genuine updates by RLS on `[elapsed, Σother_valid_senses, Σu, Δother_senses]`. Track slow unexplained drift. Predict each tick, `P⁻=P+Q`. On a fresh observation use `K=P⁻/(P⁻+R)`, `x←x⁻+K(y−x⁻)`, `P←(1−K)P⁻`. Otherwise K=0. Tune Q/R by future error on artificial gaps. Keep a high-gain jump hypothesis. Plan on estimates, supervise only with real endpoints. Train a redundant-port decoder while both work.

**Evidence** — [Sinopoli et al. 2004](https://web.eng.ucsd.edu/~massimo/Papers_files/Kalman.pdf) analyzed uncertainty under intermittent observations. Here validity must be inferred.

**Risk** — A true zero can be mistaken for failure. Hidden target jumps remain unpredictable.

**Collides with** — The builder's belief filter would assimilate the same evidence twice.

#### P4

**Name and pitch** — **Test the old wiring first.** A reversed wire can be repaired in software without relearning how to move.

**Fixes** — motor_flip after +.32, back +.50, arm_flip after +.10.

**Mechanism** — Save a stable forward model. On sustained excessive innovation compare identity, single sign changes and candidate swaps just before `fwd.update`. Rescore a 32-tick physical command queue in each candidate's canonical coordinates, including lag histories. Use `Lₘ←.95Lₘ+Σᵢ Huber((Δxᵢ−Fᵢ(x,Mu))/σᵢ)`. Add balanced ±.05 probes with headroom if ambiguous. Require 30% lower loss on 16 fresh informative ticks, plus improved response on the perturbed column. Route commands back through `Mᵀ`. Keep updating a provisional fit during diagnosis. Extend identity for new channels. Abstain on dead motors.

**Evidence** — Untested. The builder's tiny clipped updates are a poor fit for a discrete change.

**Risk** — A blocked joint can mimic a broken wire. General gain changes require refitting.

**Collides with** — Global fast forgetting before diagnosis destroys the reference.

#### P5

**Name and pitch** — **Complete body memories.** Store everything needed to resume control, including the scales, offsets and uncertainty.

**Fixes** — two_bodies a_back +.28, b_back +.12, memory property +.15 conditional on learning the original tasks.

**Mechanism** — Replace shared active covariance slices with full per-context model packages. Use routing aliases for overlap only. Save stable copies with scales, layouts, P, biases and motor map. On disjoint attachment skip the invalid cross-body transition. Initialize new derivatives from fresh pairs. Keep a working fit learning. Compare compatible models on common fresh outputs using `Lᵢ←.95Lᵢ+Σ(e²/σ²+log σ²)` with noise floors. Switch on a 20-tick sustained lead. Attempt P4 before creating a dynamics context. Evaluate reward separately on observed states, forking just reward if only it fails. Use eight active packages, log evictions.

**Evidence** — [Wolpert & Kawato 1998](https://pubmed.ncbi.nlm.nih.gov/12662752/) proposed weighting controllers by forward predictions.

**Risk** — Bad original skills survive perfectly. A bounded archive cannot promise eternal recall.

**Collides with** — Sharing one mutable normalizer across packages silently changes saved predictions.

#### P6

**Name and pitch** — **[WILD] Learn balance from the rescuer.** Treat repeated returns from helplessness as demonstrations of a posture worth holding, even when they still feel terrible.

**Fixes** — Quad longest flight +60 s within two minutes, cartpole final +.12, drone final +.10.

**Mechanism** — Detect a wide sensory freeze after bad outcomes followed by renewed movement. Extract short, aligned windows. Select reproducible resting coordinates as in Part 4. For each channel regress `Δxᵢ′=cᵢ+aᵢΔxᵢ+Dᵢ(x−x*)+B₀ᵢu+B₁ᵢu₋₁`. Solve `min‖c+(B₀+B₁)u*‖²` under actuator bounds using the separate trim fit below. Update ridge statistics on valid motion, test a candidate feedback gain on recent windows and store the incumbent. Offer the stabilizer when losses repeatedly accompany immobility. Reward and survival determine continued use.

**Evidence** — Part 4 tests a simplified version. [Dean et al. 2017, preprint](https://arxiv.org/abs/1710.01688) bound control cost under linear identification assumptions.

**Risk** — A recurrent pose may be arbitrary, unstable or a prison. Exact repetition is simulator-friendly.

**Collides with** — Learning frozen intervals as ordinary free-body physics.

#### P7

**Name and pitch** — **Fast reflex, slow requests.** Let the planner ask for a small change of balance. Let a fast loop decide the motor combination.

**Fixes** — Over P6 alone, target +.15 quad normalized final, +.07 drone final.

**Mechanism** — Every tick use P6's gain `u=clip(u*−K(s−s_ref)+b)`. Track the applied command in s. Every five ticks, fit `Δz₅=W[1,z,ref,ref_prev]` by RLS on compressed observations z and actual held requests. Use `_plan` over requests, simulating the closed loop. Retain a zero-request candidate. Limit changes to those staying inside the measured response envelope. Reduce request size when predicted and measured motion diverge. Suppress integral growth on saturation.

**Evidence** — [Beatus, Guckenheimer & Cohen 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4387536/) measured rapid roll correction in flies. [Smeur, Chu & de Croon 2016](https://research.tudelft.nl/en/publications/adaptive-incremental-nonlinear-dynamic-inversion-for-attitude-con-2/) addressed actuator delays and changing effectiveness in aircraft control. Neither learned anonymous sensors.

**Risk** — Poorly chosen requests fight the reflex or spin the body.

**Collides with** — Independent raw MPPI commands added after feedback invalidate its learned response.

#### P8

**Name and pitch** — **Small sensory maps.** Preserve where changes happen and which sounds get louder. Let experience choose their significance.

**Fixes** — Target see final .65 and hear .35, forager +.03 alone.

**Mechanism** — Insert the adapters in Part 4 before `Plugboard`. Keep a bounded list of named feature groups per port. For each candidate fit tiny ridge residual predictors for reward, future motor-responsive features and adverse events. Score before fitting via `g←.99g+.01(e_base²−e_augmented²)/(ε+EMA(e_base²))`. Promote stable gains after 250 ticks. Reserve exploratory slots for weak signals. Keep active columns fixed, rebuild changed heads from buffered observations and compare in shadow before replacing. Every motor and small vector port retains a direct path.

**Evidence** — Untested.

**Risk** — Multiple objects blend, and both decoys respond to the body's motion. Reward evidence must break ties.

**Collides with** — Appending raw pixels to the same dense covariance defeats the cost limit.

### Reinforcer

#### R1

**Name and pitch** — **Credit a fresh choice.** Give credit to an independent surprise at the instant it is drawn, even if the resulting movement lasts several ticks.

**Fixes** — tracker learn +.08, cartpole final +.05, mainly a cleaner baseline.

**Mechanism** — In `_jitter`, keep previous latent command l. Draw independent Gaussian ξ. Use `l′=ρl+(1−ρ)Wφ+sξ`, `u=tanh(l′)`. Store pre-squash l′. The conditional score is `(1−ρ)ξφᵀ/s`. Replace clipped surprise in `policy_trace` by this score and retain the bounded TD update. Start ρ=.9, s=.13. Compare a variant filtering only exploration, since filtering the entire command slows feedback. In that variant derive the score from the actual conditional mean, retaining its previous-policy term.

**Evidence** — Untested. [Tumer & Brainard 2007](https://pubmed.ncbi.nlm.nih.gov/18097411/) showed selective feedback on small song variations could shift adult birdsong. The estimator here is mathematical.

**Risk** — Correct conditional credit still has high variance and the filtered policy can miss fast corrections.

**Collides with** — Simultaneously applying the old surprise estimator double-counts one draw.

#### R2

**Name and pitch** — **Reward a short run.** In a quiet environment, hold a movement long enough to encounter something.

**Fixes** — forager final +.09, rule_swap after +.08 before R3.

**Mechanism** — If reward innovations remain rare and the body is responsive, replace jitter with choices among 16 paired random motor directions and rest. Choose by softmax on `Qⱼ=wⱼᵀφ`, retaining 10% uniform trials. Ramp toward the chosen vector, reassess after 10–50 ticks, interrupt on unusually bad innovation or fast divergence. Update the chosen weights by `.02φ(Gₙ+.99ⁿΣπₖQₖ′−Qⱼ)/(1+‖φ‖²)`, with discounted reward sum Gₙ. Keep learning the critic each tick. Use the same generator as exploratory planner candidates under sparse valence. Credit only runs actually executed.

**Evidence** — [Pierce-Shimomura, Morse & Lockery 1999](https://pubmed.ncbi.nlm.nih.gov/10531458/) observed runs and reorientation during worm chemotaxis. The motor library is untested.

**Risk** — Rarely encountered food can lose to repeated wall contacts.

**Collides with** — R1's continuous score or raw random holds while P7 controls an unstable mode.

#### R3

**Name and pitch** — **Remember the cue before a bite.** Keep what a movement brings into view separate from whether that outcome is currently welcome.

**Fixes** — forager final +.12, rule_swap after +.17 over R2 alone.

**Mechanism** — Feed per-channel patch strength, bearing, expansion and disappearance to small fixed winner pools. Retain a 20-tick trace of pre-event winners. Estimate reward persistence `r′≈ar+b` by robust RLS. Learn innovation `r′−ar−b≈vᵀe` on transition features e combining traces, endings and contact. Include matched quiet windows. On each R2 run update `Mⱼ←Mⱼ+.02(Eₙ+.99ⁿMₖφ′−Mⱼφ)φᵀ/(1+‖φ‖²)` where Eₙ sums discounted e and k is the next choice. Score by `vᵀMⱼφ`. On repeated sign errors fork v alone.

**Evidence** — [Barreto et al. 2017](https://proceedings.neurips.cc/paper/2017/hash/350db081a661525235354dd3e19b8c05-Abstract.html) demonstrated transfer using successor features. [Shen et al. 2023](https://pubmed.ncbi.nlm.nih.gov/37725710/) studied fly-inspired associative retention.

**Risk** — Looking away also removes a cue. Some bites occur behind the eye.

**Collides with** — Replaces R2's scalar scorer. Keep its action library and timing.

### Spiker

#### S1

**Name and pitch** — **A fair readout.** Give the robot the original senses and ask the spikes only for extra information.

**Fixes** — tracker final +.22 over spiker, expected incremental core gain near zero.

**Mechanism** — In `step` restore the no-core channel path. For each projection row pool only the stimulated cells. Predict each pooled response from current direct features by ridge regression. Append the residual divided by its own RMS. Split actor and critic weights and traces by stream. Apply `ΔW_g=α_g clip(δ,±2)E_g/(ε+EMA(‖φ_g‖²))` separately, with spike rate multiplier .1. Keep matching exploration streams. Compare pooling with synthetic noise at identical energy and gain.

**Evidence** — Untested. The no-core ablation estimates the bypass benefit.

**Risk** — Merely restoring direct control could look like a spiking success.

**Collides with** — The original joint power denominator makes direct learning depend on spike count.

#### S2

**Name and pitch** — **Read the afterimage.** Look for a memory in how difficult a neuron has become to excite.

**Fixes** — blink hidden +.03 over a matched direct controller, low confidence. First require 10% lower delayed prediction error.

**Mechanism** — After `_run_core`, take projection-group means of threshold deviations and firing-rate estimates, subtracting the population mean. Add only these summaries to an online residual predictor. At the first fresh reading after a gap, score the pre-reading prediction then update `W←W+.03(y−ŷ)hᵀ/(1+‖h‖²)` with h the stored pre-return features. Compare to equal-width exponential traces and a frozen core. Feed validated corrections to P3 only.

**Evidence** — [Bellec et al. 2018](https://proceedings.neurips.cc/paper/2018/hash/c203d8a151612acf12457e4d67635a95-Abstract.html) demonstrated temporal memory with trained adaptive spiking networks. This untrained readout source is untested.

**Risk** — The afterimage may be a noisy, delayed version of a cheap average.

**Collides with** — Freezing thresholds on input cells removes the proposed memory.

#### S3

**Name and pitch** — **Use spikes as a change alarm.** Let the network flag unexpected combinations while a simpler controller keeps driving.

**Fixes** — motor_flip after +.04 or lose_sensor after +.04 over the same controller without the alarm. Expect zero if linear residuals suffice.

**Mechanism** — Replace raw ON/OFF input with signed, whitened forecast residuals and previous probe signs. Pool fast spike counts and slow threshold shifts per projection group. At tick t predict sustained error on the next ten ticks, `p=σ(wᵀhₜ)`. When labels mature update `w←w+.02(label−p)hₜ`. Trigger P4's model comparison early, without granting command authority. Compare at fixed false alarms per hour against the identical classifier on raw residual histories.

**Evidence** — Untested.

**Risk** — The alarm learns crashes after they happen or merely repeats its input.

**Collides with** — S2 needs the same cells driven by ordinary senses. Test separately.

## Part 3 · Verdicts

- **Planner — continue.** Preserve online system identification, immutable columns, bounded random features, temperature floor and warm-started search. First repair the observation and reward targets. More search can amplify false predictions.
- **Reinforcer — merge into planner.** Bring the deterministic sparse pools, valence as critic input, conditional innovation credit where the actor truly controls, and block exploration for sparse events. Do not send valence into the contemporaneous reward head or train a policy gradient on MPPI-selected actions. Keep the original as a cheap control.
- **Spiker — close as a motor brain.** Regulating firing rates is demonstrated. Useful extra information for control remains unproven. Drop the core from the default path.

**Cheapest test that could reopen it.** One common two-minute blink stream per seed from a fixed driving policy. Fork the observations to plastic, frozen and matched nonspiking features with identical projections where applicable. Use the same direct history, executed actions, width and online ridge readout. Score before fitting on the first real observation after each gap. Include last value plus velocity and a bank of .05–2 s exponential averages as strong controls. Require ≥10% lower mean squared error than both controls on all three seeds and check the gain persists in a longer run. Only then require ≥.05 extra hidden performance in paired live control. A plastic win over frozen alone could just be gain regulation. If the threshold predictor ties cheap traces, stop. This diagnostic needs no new competition branch.

## Part 4 · Senses and flight

### One sensory interface

A port emits a timestamp, validity, fixed feature IDs, values and uncertainty. The controller knows the declared layout. It learns relevance from later observations and valence. Never branch on a particular shape, number of motors, sensor range or alias.

- **Images.** In one pass per frame, accumulate positive and negative mass, normalized centroid `ΣpI/(ε+ΣI)` on coordinates in [−1,1], spread and peaks per channel. Retain a coarse grid of local maxima and their changes. Mark empty centroids missing. Preserve two strongest separated patches where available to avoid steering between items. For obstacle cues keep sector peaks and growth, including vertical position. Use local shifts between pooled patches as motion features. The two blobs can both move with the robot. Compare their ability to predict reward on later blocks, keeping channels distinct.
- **Audio.** Maintain a short causal ring per microphone. Compute windowed Fourier magnitudes over one and four ticks, grouping adjacent bins around persistent peaks in summed power. Retain total energy and each microphone's amplitude relative to the group mean, plus differences between microphone pairs for a small array. Keep a stable frequency ID across changes of loudness. No hard-coded pitch, channel pairing or target ID. The longer window helps separate sources but adds latency. Timestamp at the window center, update the saved estimate there and propagate through the executed commands. Check decoy rejection by dropping one band at a time in shadow prediction.
- **Pretrained input.** Allow a frozen, versioned perceptual adapter upstream of this same interface. Pool spatial embeddings both globally and in coarse tiles. For a flat embedding use a fixed sparse signed hash projection into 64 coordinates before selection. Keep timestamps and masks across slow frames. Version changes allocate a fresh adapter. This is the owner's proposed extension for external perception. The bench prototype needs no preloaded weights or previous life data.
- **Cost.** Use at most 64 candidate summaries per heavy port after streaming pooling, 12 live coordinates per heavy port and 24 total heavy coordinates in the dense planner. Protect two trial coordinates and rotate unselected groups through them. Reuse the P8 gain test, with separate local storage for dormant groups. A changing slot gets new columns and a rebuilt active covariance. Route small vectors directly. At fixed motor count, pixel work is linear and audio FFT work is O(N log N). The quadratic regression and 64 × 25 rollouts see only the bounded summary. Encoder inference still costs compute. Keep full-frame predictions out of the optional forecast field unless actually decoded.

### How to get off the ground

**A measured starting point.** I used temporary scripts calling `lab.life.live` on two-minute default mixed-course quad lives, and the longer follow-up below, including the standard signed, shuffled wiring. The controller saw only port metadata and the sensor stream. No world tags, expert, hidden poses or rotor geometry entered the fit. I used true pose, velocity and crash count in the watch callback for evaluation. These are diagnostic identification and feedback trials. They use a fixed gain after fitting, so they do not constitute a submitted always-learning brain or a 20-minute suite result.

1. **Find a repeated starting condition.** Drive every motor with independent random ±.12 each tick. Take the first 14 observations of life and the first 14 beginning with a change after ≥8 consecutive exactly repeated full observations. Store commands too. Ten windows give 120 usable increment predictions. The tenth window completed at 24.34, 25.26 and 24.92 seconds on seeds 0–2. This works because the simulator regularly returns the body to rest and level. A goal change during immobility can fake a release. A production detector should require several responsive samples and use noise-relative tolerances.
2. **Find trim, the command that cancels steady drift.** For every coordinate reproducible at window starts (standard deviation below 10⁻⁶), subtract its start value to get x. Set `dₜ=xₜ−xₜ₋₁`. On within-window indices 1 through 12 fit by least squares `dᵢ,t+1=cᵢ+aᵢdᵢ,t+hᵢxᵢ,t+B₀ᵢuₜ+B₁ᵢuₜ₋₁`. Stack rows and solve `u*=argmin‖c+(B₀+B₁)u‖²`. The two command terms and previous increment capture delayed motor effects. After undoing wiring for evaluation, all twelve estimates on seeds 0–2 were within .006 of the true −1/6. Using just six windows gave one error above .09. Check split-window agreement and singular values before trusting a fit.
3. **Learn which way to correct a tilt.** For feedback keep reproducible vector coordinates from ports that start near zero throughout the set or whose vector norm stays constant across the short windows (same 10⁻⁶ tolerance). This selected rates, velocity and up without identifying their axes. Refit each row above using all selected x in place of its own x, only its own d, both command vectors and a bias. Use ridge `XᵀX+.001I` on the unaveraged sum. The cross terms learn how a rate tips the body and how tilt creates sideways motion. Independent cable signs are absorbed by the matrices.
4. **Close the loop at 50 Hz.** Form `s=[x,d,u_prev−u*]`. The fitted linear part gives `d′=Ms+Nδu`, hence `s′=[x+d′,d′,δu]=As+Bδu`, using the separate trim to cancel the constant. Compute a linear quadratic regulator by starting P=Q and iterating 180 times, `K=(.1I+BᵀPB)⁻¹BᵀPA`, `P←Q+AᵀP(A−BK)`. Q weights x, d and previous command by 1, .01 and 0. Send `clip(u*−Ks,−1,1)`, using trim alone without a previous sample. Compute gain once per accepted model change. Between gain updates, each tick needs only a matrix multiply for this reflex.

**Checks and failures.** Including every repeatable vector coordinate with a dense derivative fit failed all three development seeds. Keeping only the selected groups with the dense fit worked on one. Own derivative with ridge 10⁻⁵ still failed two. Ridge 10⁻⁴, .001 and .01 each worked on all three. I selected .001 before trying seeds 3–14. All twelve additional lives ended at nine crashes, with no further crash after the tenth launch through 120 s. Mean speed over the last 30 s was below .006 m/s on each. The controller had no target-seeking term. A level vehicle can be very far from its goal.

A follow-up on the same 15 seeds added ±.005 independent probes and a live trim correction `b←clip(b−.003Kₓx,±.04)` added to the command. All again ended at nine crashes, final heights 1.396–1.440 m. The gain was still fixed. This tests continuing excitation and drift correction only. Do not copy the exact-equality detector to noisy hardware.

**Twenty-minute follow-up.** With that bias correction and probes, all three original seeds completed 1,200 seconds with the same nine initial crashes each. From second 30 to the end, heights stayed within 1.415–1.432 m across all three runs. Peak speed over that interval was below .007 m/s. The quad reward changed during this investigation from a mixture of two closeness terms to a linear slope plus a peak. The controller never used reward. Under the revised rule, whole-life raw means were −.132, −.091 and −.114. Compare flight duration across versions and avoid pooling their valences. I did not measure target counts or test gusts and rotor faults.

### Turn the diagnostic into a lifelong controller

**First seconds.** Start ridge statistics, reward fits and small probes immediately in every body. Accumulate release windows opportunistically. Keep a second, continuously updated free-motion fit with bounded residuals. Never train the free-motion model on the jump back to rest or count 50 identical ticks as 50 independent demonstrations of motor failure. Use them to train a separate immobility detector. If no repeated condition emerges, keep ordinary planner control. Retain all learning across crashes.

**First minutes.** Update the shadow gain every few seconds using fresh valid data and retained launch examples. Validate one- and five-step predictions, compare candidate gains across split fits and reject any with growing predicted deviations on controllable modes. Blend accepted gains gradually. At saturation use the applied command in the lag state and clamp the bias correction. Increase identification only along weakly measured directions. Distinguish sustained changes in motor response from an external shove by checking residual correlation with independent probes. Treat missed samples and added delay as model inputs. This is simulation research without a hardware safety guarantee.

**Start travel as soon as stable.** Learn the task from the remaining signals. Fit P1 to each port including the invariant length of the target vector. Its direction rotates with the body, its length largely ignores that rotation. Perturb reference coordinates in small paired blocks, keeping the fast loop active. Fit request-to-displacement maps at 5, 15 and 40 ticks, rejecting target jumps. Keep directions yielding persistent displacement with little residual rotation. Plan for 1–2 s in that smaller space. A motion that merely turns the view should show little radial reward improvement. Fit a logistic predictor of impending immobility from recent sector peaks, their growth and requests, using a delayed positive label for the half-second preceding each freeze. Penalize predicted risk and keep a braking candidate. Shift to slower progress or lateral trials when blocked. Narrow passages may need a persistent local map. I have no evidence yet for doorway navigation.

**By 20 and 60 minutes**, report time to first 30 s continuous flight, crashes per minute, live longest flight including the unfinished stretch, median distance, targets reached and valence. Evaluate gusts and weakened motors after ordinary flight. Long flight with no target progress passes only the stabilization milestone.

## Part 5 · Five children, in build order

Use the same numerical settings in every life for each child. Compare with its parent on identical seeds and revised scoring. Report individual seeds and all-tick learning curves. The targets below are go/no-go judgements at 20 minutes unless otherwise specified. Keep the unseen exam for the lead after choices are fixed.

| Child and parent | Put together | If it works | Close or split if |
|---|---|---|---|
| 1. Balance · planner | P6 + P7, P1 for the slow request score. First measure the reflex alone. | All three seeds achieve 30 s continuous flight by minute 2, at least two reach a target by minute 20, cartpole ≥.65. | Close this integration if fewer than two stabilize by minute 5. If hover works but no target is reached by minute 60, keep the reflex and close the request planner. |
| 2. Fresh readings · planner | P3 + P8, with P3 operating on fixed summaries. | Hidden ≥.30, lose_sensor after ≥.10, see ≥.65, hear ≥.35. | Hidden ≤0 and both new senses <.20, or clean tracker falls below .80. If only audio fails, isolate the frequency adapter. |
| 3. Recall · planner | P4 + P5. Give the remapper first refusal on a physics alarm. | motor_flip after ≥.82, back ≥.80, two_bodies a_back ≥.65. | After <.65 or repeated false mapping changes on stationary wiring. Keep archives only if return beats a remap-only ablation. |
| 4. Reach and release · planner | P1 + P2. Measure P1 alone before enabling the veto. | Arm final ≥.40, arm_flip after ≥.40, plug_motor after_final ≥.80, wall occupancy <10% on seed 1. | Drop P2 if wall time stays above 40% or clean tracker loses .10. Drop P1 if matched arm ranking loss and final performance both fail to improve. |
| 5. Sparse events · planner with reinforcer pools | P8 + R2 timing and action library + R3 scoring. Use actual completed runs for updates. Abstain on dense tasks. | Forager final ≥.18, rule_swap after ≥.10, first informative outcomes within two minutes on most seeds. | Close if both scores stay below .05 or dense-task competence falls by .05. Separate never reaching cues from choosing the wrong ones. |

If only two builds fit, choose **Balance** for the owner's flight goal and **Fresh readings** for the biggest plausible general score gain. Do the cheap S2 diagnostic independently. R1 is a reserve test if a model-free learner is retained.
