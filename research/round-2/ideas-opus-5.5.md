# Round 2: diagnosis, improvements, verdicts (Opus 5.5)

Focus area: the mammalian brain (cortex and predictive processing, cerebellum, basal
ganglia and dopamine, hippocampus and replay, thalamus, neuromodulators, sleep,
development). Every claim below is marked as **measured** (by me, this round, numbers
given), **read in the code** (file and line given), or **my reading** (not checked).

My experiments (scripts and logs in a temp folder outside the repository; one seed each
unless stated, so they show mechanisms, not scores):

| # | run | what it settles |
|---|---|---|
| E1 | planner, `plug_motor`, seeds 0, 1, 2, full length; logged wall contact, offsets, second-thruster use per minute | why `plug_motor` stays at 0.55 |
| E2 | planner, `arm`, seed 0, 10 min; logged end-stop contact per 30 s | do the end stops cause the arm's decay? |
| E3 | the same, with the end stops removed from the arm (joints unbounded) | the same question, other direction |
| E4 | the same arm, with the valence model replaced by the true valence function (oracle) | is it the valence model or the forward model/planner? |
| E5 | the same arm, with forgetting off (`lam = lam_valence = 1`) | is it drift of the weights? |

---

## Part 1: diagnosis

### Planner (0.31)

**Root cause 1: the "flat valence trap", one seed at a time (measured).** The builder
read `plug_motor` as "the new motor is used but never gets better" and guessed fading
babble. E1 says otherwise. Per seed, mean valence per minute after the second thruster
arrives:

```
seed 0: +0.61 +0.53 +0.82 +0.90 +0.91 +0.72 +0.93 +0.87 +0.87 +0.93   (wall contact 0-3 %)
seed 1: +0.31 -0.99 -1.00 -0.92 -0.56 -1.00 -1.00 -1.00 -1.00 -1.00   (wall contact 73-100 %)
seed 2: +0.75 +0.12 +0.76 +0.87 +0.91 +0.95 +0.89 +0.86 +0.90 +0.00   (wall 0-17 %; last minute |y offset| 0.72)
```

Seed 0 learns the new motor within two minutes and tracks at expert level. Seed 1 hits
a wall one minute after the plug and stays pinned for nine minutes, with the second
thruster still busy (|u_y| 0.4-0.7, i.e. pushing into the wall). The 3-seed mean of
"0.9, 0.9, pinned" is the flat 0.55 the builder saw. The same signature explains the
tracker's own dips to ~0.55 lasting 1-2 minutes (one seed of three pinned, then
escaping): the curve in `planner.json` has plateaus at 0.50-0.68 for 12 bins in a row
around minute 11 and minute 16. Why the trap holds (read in the code and my reading):

- Far from the target, valence is flat: `closeness(d, 0.5)` is ≈ -1 for every d > 1.
  Every plan scores the same.
- With flat scores, `_plan` averages the candidates, and since the noise is symmetric
  around the previous plan, the average *is* the previous plan (`planner.py`,
  `_plan`: "the brain keeps doing what it was doing"). That plan was "push towards the
  wall", so it keeps pushing.
- At the wall the velocity is zeroed every tick, so the forward model learns "thrust
  does nothing here", which is true for thrust into the wall and false for thrust away
  from it; a model linear in `u` (with `z⊗u`) cannot represent that asymmetry. The
  motor's uncertainty `gᵀPg` shrinks (it is being exercised), so babble falls to its
  floor (0.12 logged). Nothing pushes the body out.

This is the single biggest planner loss I can find: it costs `plug_motor` ~0.35,
tracker-family lives a few hundredths each (more in any seed that is unlucky), and the
same mechanism (flat valence + perseverating plan) is the forager's 0.00. The builder's
"no curiosity" for the forager is right; the general form is "no response to being
stuck".

**Root cause 2: no inner state; zeros mean "on target" (read in the code, agree with the
builder).** `Wiring.to_brain` returns zeros for a failed sensor (`life.py`), and the
blink camera returns zeros while hidden. The valence model reads raw `z`, in which 0 on
the offset channels is the best place in the world. So `lose_sensor` after (-0.44),
`blink` (−0.45 visible as well, because the jumps to and from 0 also corrupt the forward
model) and the sonar half of `plug_sensor` (-0.57) share one cause. Worth 0.2-0.3 of
`state`, ~0.15 of `plug`.

**Root cause 3: the arm's decay is the valence model, not the end stops and not
drift (measured, E2-E5).** Seed 0, 10 minutes each, mean valence per minute / share
of ticks at an end stop:

```
normal (E2)         -0.60 +0.03 -0.43 +0.04 -0.40 -0.43 -0.42 -0.78 -0.22 -0.22   stops up to 86 %
no end stops (E3)   -0.55 -0.24 -0.75 -0.53 -0.74 -0.54 -0.17 +0.18 +0.56 -0.24   (mean -0.30)
no forgetting (E5)  -0.29 +0.24 -0.57 -0.44 -0.41 -0.19 -0.30 -0.53 -0.97 -0.86   stops 95-99 % at the end
true valence (E4)   -0.21 +0.62 -0.10 +0.56 +0.28 +0.27 +0.34 -0.05 +0.58 +0.32   stops <= 23 %
```

Means over the 10 minutes: normal −0.34, no end stops −0.30, true valence +0.26. (E2 and E3
were logged in 30-s bins and averaged in pairs. E3 changes the body, since the joints
then wrap freely; it only shows that the stops are not needed for the decay.)
Removing the end stops does not help; switching off forgetting makes it worse (so it
is not drift of unpinned weights); replacing only the learned valence model by the true
one (closeness of the norm of the hand-to-target offset, same forward model, same
planner) removes the decay and the arm rarely touches a stop. The end-stop contact the
builder suspected is a *symptom*: the planner drives the arm into postures the valence
model likes. My reading of why (not separately measured): valence is learned as a sum
of per-channel hinges over all 8 channels. The true valence is a function of the
*length* of a 2-D offset, which an additive basis can only approximate; the residual
correlates with posture, so the joint-angle channels pick up weight ("this posture
felt good"), and that preference grows the longer the arm sits in the postures it
prefers. The same shape (valence = function of the norm of a multi-channel port)
appears in the drone (target offset) and the quad (beacon). Worth ~0.25 on arm,
`arm_flip`, `two_bodies` b, i.e. ~0.05 of competence, ~0.08 of adaptation, more of
memory, and probably part of the drone.

**Root cause 4: one set of weights per body, overwritten (read in the code, agree).**
`motor_flip` kept 0.37, `two_bodies` kept 0.25/0.00: the shared bias columns and the
valence model are relearned on each change. Adaptation speed is limited by λ = 0.999
and by the ±4·rms error clip, which treats a real change as an outlier for the first
seconds. Worth ~0.2 of `memory`, ~0.15 of `adaptation`.

**Where I disagree with the builder.** (0) Arm: not the end stops and not weight drift,
but the valence model (E2-E5). (a) `plug_motor`: not fading babble, a wall trap
in one seed (E1). (b) The tracker "dips": confirmed as the wall trap. (c) Drone: the
builder blames the flat valence beyond 1.5 m and the short horizon; I agree, and add
that it is the same flat-valence perseveration as above, so the stuck-detector fixes
part of it without a value function.

### Reinforcer (0.23)

1. **The learning signal is a perturbation estimate, and it is weak by nature (agree,
   with a number).** The builder measured t ≈ 2 per 3 minutes for the sign of the right
   gradient on the tracker. A REINFORCE-type estimate's variance grows with the number
   of motors × the number of features it must credit. No tuning fixes cartpole (needs a
   reflex learned from a few hundred falls), arm (needs a Jacobian per posture) or drone
   in 20 minutes. This is the root cause of competence 0.22 and speed 0.12.
2. **The policy is overwritten, not switched (read in the code).** One weight matrix,
   so `motor_flip` after = -0.35: the old policy actively pushes the wrong way and must
   be unlearned by the same weak gradient. `kept` 0.34 is what was not yet unlearned.
   Adaptation 0.02 is entirely this.
3. **The features drift (read in the code, untested).** Inputs go through `plugs.Scaler`
   (running mean and spread, rate 1e-3 after 1/count). The planner's builder measured
   this exact normaliser costing most of the planner's score, because a model learned
   early silently changes meaning. The reinforcer never ran without it (only
   "scale-only", tested before the sign fix). I would expect a few hundredths at least,
   possibly the fragility of `linear_gain` itself, since the gain multiplies drifting
   inputs. Cheap to test.

What it does well: plug separation (`two_bodies` a_kept 1.00, the only perfect memory
number on the bench, because ports have separate weights), and blink 0.11 from 1 s
traces. The innovation-credit finding is real and general.

### Spiker (0.00)

1. **The learner credits the smooth noise, which branch 2 proved gives the wrong
   sign (read in the code).** `spiker.py`, `step`: `wiggle = self.noise / self.sigma`,
   where `noise` is an OU process with τ = 0.3 s. Branch 2 measured that crediting the
   value of smooth noise (instead of its innovation) gives the actor the wrong sign on
   the tracker (t ≈ −2 to −4). The spiker's no-core tracker (−0.17, learning that "does
   not hold") is what that bias looks like. The builder lists the innovation fix as a
   future idea; I think it is the main reason the no-core control failed, and so the
   main reason we cannot say anything about the core.
2. **The core is a noisy, non-mixing copy of the input (agree; the builder's measurement
   is good).** Neurons without direct input carry no sense information (median R² ≈
   0); 484 white-noise features reproduce the failure without spikes. The core
   currently subtracts information: 1 nA input against the owner's background noise
   (σ = 2.5) and distance-dependent wiring that does not carry activity from the input
   groups to the rest.
3. **Exploration σ = 0.6 is the score.** With no learning, every life measures what
   large OU noise does to the body: tracker and cartpole below "still". Even a perfect
   core would start 0.4 below zero on half the bench.

---

## Part 2: improvements

### Planner

#### P1. Locus-coeruleus "stuck" signal (neuromodulator)

- **Name and pitch**: When nothing the brain imagines looks better than anything else
  and things feel bad, release a "noradrenaline" signal that makes it drop its current
  plan and try bold new ones, like an animal that gives up on a dead end.
- **Fixes**: `plug_motor` +0.3, tracker family dips +0.03 each, drone +0.1, forager
  +0.05 (only with P4). Overall ≈ +0.05.
- **Mechanism**: state `n ∈ [0,1]` (tonic NE). Each tick, from `_plan`:
  `flat = 1 − clip(std(score)/unit, 0, 1)`, `low = clip((v̄_slow − v̄_fast)/std_v, 0, 1)`
  with valence averages over 60 s and 2 s; `n ← n + (dt/2 s)(flat·max(low, flat_long) − n)`,
  where `flat_long` is flat averaged over 5 s. Then `mean ← (1−n)·mean` (the previous
  plan fades towards zero), `spread ← 0.3(1+2n)`, wild plans `K/8 → K/8·(1+3n)`,
  probe `σ_j ← σ_j + 0.4n`. Hooks: `_plan` start, `step` noise line.
- **Evidence**: Aston-Jones & Cohen 2005 (adaptive gain theory: tonic LC mode for
  disengaging when utility falls). The bench mechanism is untested.
- **Risk**: false alarms on bodies where valence is legitimately flat-and-low for long
  (forager before any food), causing jerky flailing; jerk is measured.
- **Collides with**: combines freely (P4 uses the same `flat` term).

#### P2. Belief state with learned trust per channel (cortex as a Kalman filter; thalamic gating)

- **Name and pitch**: Keep an inner picture of the world that the brain predicts
  forward itself, and let each sensor correct it only as much as that sensor has
  earned; ignore a sensor that suddenly says something impossible.
- **Fixes**: `blink` hidden 0 → 0.3-0.5, visible −0.45 → 0.8; `lose_sensor` after −0.44
  → ~0; `plug_sensor` before −0.57 → ~0 (sonar). `state` +0.35, `plug` +0.15.
- **Mechanism**: per channel `i`: prior `x̂⁻ = x̂ + Wφ(x̂, d̂, u)`; innovation
  `e = z − x̂⁻`; running innovation variance `s_i`. Gate:
  `g_i = 1` if `e_i² < 9 s_i` else 0 (a reading 3σ off is treated as missing; a failed
  sensor's zero is exactly that). Gain `k_i ∈ [0.02, 1]` learned by the innovation
  autocorrelation rule `k_i ← clip(k_i + η e_{t,i} e_{t−1,i}/s_i, 0.02, 1)`
  (positively correlated innovations: trust the sensor more; negative: less).
  Update `x̂ = x̂⁻ + g·k·e`. Forward and valence models train on `x̂` (target: `z` where
  gated in). Planning starts from `x̂`. Learned gates also reopen: if a channel is gated
  out for > 3 s, reset `s_i` up ×4 per second.
- **Evidence**: Mehra 1970 (adaptive Kalman gain from innovation correlations); Rao &
  Ballard 1999 (cortex as predictive coding). Untested here.
- **Risk**: a forward model that is wrong becomes self-confirming (low-gain channels
  drift); the target's own motion is not predictable from commands, so hidden tracking
  decays to "last velocity" extrapolation.
- **Collides with**: combines freely; P3's models each need their own innovation stats.

#### P3. A library of body models chosen by surprise (cerebellar modules, MOSAIC)

- **Name and pitch**: Instead of one model that is overwritten when the body changes,
  keep a few, and let the one that currently predicts best drive; a new one is born when
  none fits.
- **Fixes**: `memory` 0.20 → 0.5 (`motor_flip` kept, `two_bodies` back), `adaptation`
  +0.15 (flip back to a stored model, new model born in seconds), and the drone/cartpole
  "frozen on the floor" second becomes its own context instead of poisoning the flight
  model (quad: essential, Part 4).
- **Mechanism**: up to M = 6 pairs (forward RLS, valence RLS), each with error average
  `ε_m` (τ = 0.5 s). Responsibility `r_m ∝ exp(−ε_m/(2s̄))·prior_m`. All models predict
  every tick; only the best (or r > 0.3) learn. If min ε > 4× its long-run average for
  1 s, clone the best into a free slot with `P` reset to p0 and λ = 0.99 for 10 s
  (fast relearning). Plan with the responsibility-weighted `W`. Unused slots are
  recycled least-recently-used.
- **Evidence**: Wolpert & Kawato 1998; Haruno, Wolpert & Kawato 2001 (MOSAIC). Untested
  in a living RLS planner.
- **Risk**: chattering between two similar models; memory cost M × P (235² × 6 is fine;
  the forager's is not).
- **Collides with**: the builder's "adaptive forgetting" is subsumed (do not build both).

#### P4. Valence of what I did, and a novelty bonus (dopamine novelty, basal ganglia)

- **Name and pitch**: Learn which *actions in which situations* felt good (eating
  happens the instant food vanishes), and be drawn to situations whose feeling is still
  unknown.
- **Fixes**: forager 0 → 0.2, `rule_swap` 0 → 0.15, drone +0.05. Overall +0.05.
- **Mechanism**: valence features `ψ' = [ψ(z_{t+1}), ψ(z_t) − ψ(z_{t+1})]` (state, and the
  change that just happened). Plan score adds a UCB bonus from the valence RLS's own
  `P_v`: `S += β Σ_k γ^k sqrt(ψ'ᵀ P_v ψ')`, with `β = 0.3 · n_LC` from P1, so curiosity
  is switched on by being stuck, off when things are going well.
- **Evidence**: Kakade & Dayan 2002 (dopamine novelty bonuses); UCB is textbook.
  Untested here.
- **Risk**: on the forager the 49-pixel `P_v` is large and the bonus may favour poison
  as much as food (the first taste of poison fixes that; the score then depends on
  remembering it).
- **Collides with**: combines freely.

#### P0. Valence of whole ports, with shrinkage (fixes the arm, measured cause)

- **Name and pitch**: Let the feeling model see "how far" a whole sensor reads (the
  length of its vector), not only each number on its own, and make it prove that a
  channel matters before it may use it.
- **Fixes**: arm final 0.22 → ~0.5, `arm_flip` +0.25, `two_bodies` b, drone +0.1.
  Overall ≈ +0.06. (E4: the true norm-based valence turned −0.34 into +0.26 mean
  valence over 10 minutes.)
- **Mechanism**: add to `valence_values`, per plugged port `p` of size > 1:
  `r_p = ‖z_p‖` and `|r_p − c|` for c ∈ (0.25, 0.5, 1). Generic: it uses only the
  port boundaries. Shrinkage: per feature `j`, an ARD-style prior in RLS: add
  `α_j w_j` decay per tick with `α_j = 1e-4 / (w_j² + 1e-4)` (weights that stay small are
  pulled to zero, large ones are free). Hook: `valence_names`/`valence_values`, `RLS.update`.
- **Evidence**: measured cause (E4); ARD is MacKay 1994 / Tipping 2001.
- **Risk**: ports that mix unrelated quantities (the arm's `joints`: sin, cos, speed)
  get a meaningless norm; shrinkage must then remove it.
- **Collides with**: combines freely with P4 (both extend ψ).

#### P5. Two-speed memory with sleep (hippocampus → cortex, complementary learning systems)

- **Name and pitch**: A fast memory learns the last 20 seconds; a slow memory, trained on
  a varied album of past moments every few minutes ("sleep" without stopping), keeps
  what the arm has learned about all its postures.
- **Fixes**: `two_bodies` and `kept` (`memory` +0.1). Not the arm decay: E5 shows
  that is not forgetting (P0 is the arm fix).
- **Mechanism**: reservoir buffer of 20 000 (φ, target) pairs, stratified by granule
  activation pattern (hash of the sign of 8 granules → 256 bins, equal share). Slow model
  `W_s` refit every 2 simulated minutes by ridge on the buffer (one solve, ~235² × 20 000
  flops, spread over 500 ticks). Fast RLS fits the residual `y − W_s φ` with λ = 0.999.
  Predict `W_s φ + W_f φ`. Same for the valence model.
- **Evidence**: McClelland, McNaughton & O'Reilly 1995 (CLS); replay in Wilson &
  McNaughton 1994. Untested here.
- **Risk**: after a real change (flip), the slow model is wrong until the next "sleep"
  and the fast residual must cancel it; with P3 the slow model belongs per context.
- **Collides with**: with P3 it must be per-context (one buffer per model), otherwise
  sleep mixes bodies.

#### P6. Action synergies from the learned body (development, motor primitives)

- **Name and pitch**: Learn which *combinations* of motors do distinct things (all four
  rotors together lift; opposite pairs tilt) and explore along those combinations
  instead of wiggling each motor on its own.
- **Fixes**: quad (Part 4) is the target; arm +0.05; no change elsewhere.
- **Mechanism**: every 5 s, `B = ∂ẑ_{t+1}/∂u` from the forward model, averaged over the
  last 200 states; SVD `B = USVᵀ`. MPPI samples noise `ε' ~ N(0, I)` and uses
  `ε = V diag(1/max(s, s̄/10)) ε'` normalised to the old total variance, so each
  effect direction gets equal exploration. The probe noise uses the same V.
- **Evidence**: muscle synergies (d'Avella, Saltiel & Bizzi 2003); the whitening trick is
  standard in control (unverified as applied to MPPI).
- **Risk**: a wrong early B whitens the wrong way; keep 30 % of the noise isotropic.
- **Collides with**: combines freely.

#### P7. [WILD] Stillness as a first preference (homeostatic drive before valence)

- **Name and pitch**: Before the brain knows what feels good, let it prefer that its
  senses stop racing; for an unstable body (quadcopter, pole) "make the world calm" is
  already most of the skill, for a stable body it costs nothing.
- **Fixes**: quad first minutes (time to the first 5 s flight), cartpole +0.1; risk to
  forager (see below).
- **Mechanism**: intrinsic valence `v_i = −‖d̂‖²/s_d` (predicted sense change, from the
  forward model, normalised by its running scale), added to the plan score with weight
  `w_i = w0 · c_v`, where `c_v = val_err/var(v)` is how *poorly* the valence model
  explains valence (1 at birth → 0 when the true valence is learned). So it fades by
  itself once the real feeling is understood.
- **Evidence**: untested. It sounds wrong because of the "dark room problem" (Friston's
  free-energy critics): a brain that wants calm sits still. Here that is the point for
  an unstable body, and the fade-out is the answer to the dark room.
- **Risk**: on the forager it reinforces standing still, which is already the failure;
  must be gated by P1 (stuck → curiosity wins).
- **Collides with**: P4's novelty bonus pulls the other way; they must share one weight
  (`w_i` vs `β`), or they fight.

#### P8. [WILD] Plan a few steps with time stretched ("thalamic clock")

- **Name and pitch**: Look 2.5 seconds ahead by imagining in coarse steps for the far
  part, fine steps for the near part.
- **Fixes**: drone +0.2 (distant targets), cartpole +0.05, quad obstacle avoidance.
- **Mechanism**: horizon of 25 imagined steps: first 10 at 1 tick, then 15 at 5 ticks,
  using a second forward model fitted by RLS on `z_{t+5} − z_t` given `u` held for 5
  ticks (its own features, same code). Score weights by real time.
- **Evidence**: the builder proposed coarse steps; multi-timescale models (Sutton,
  Precup & Singh 1999, options) exist; this exact two-rate rollout is untested.
- **Risk**: the 5-tick model is less accurate than the 1-tick one; plans that rely on
  it overshoot.
- **Collides with**: P3 (each context needs both models: doubles memory).

### Reinforcer

#### R1. Frozen-at-birth scale instead of a running normaliser

- **Name and pitch**: Stop the brain's inputs from slowly changing meaning: measure each
  sensor's scale once, at the start, then hold it.
- **Fixes**: unknown, a few hundredths to 0.1 overall; mainly stability across seeds.
- **Mechanism**: per channel, median |x| over the first 5 s of the port's life, then
  fixed (`z = x / max(scale, 1e-3)`); `change_scaler` the same.
- **Evidence**: planner branch measured the running `Scaler` at 0.03 against 0.34 raw.
- **Risk**: a sensor that is idle at birth gets a bad scale (re-measure if |x| > 10×).
- **Collides with**: combines freely.

#### R2. The actor learns from the planner (habits in the dorsal striatum)

- **Name and pitch**: Turn the reinforcer into the planner's habit system: it copies
  what the planner does, then it can act when the planner is unsure, and its critic
  gives the planner a value for what lies beyond its horizon.
- **Fixes**: in the planner: drone +0.15, forager with P4; speed (habit is instant after
  a plug-back). Alone: nothing.
- **Mechanism**: actor `μ = tanh(Wφ)` trained by LMS towards the planner's command
  `u_plan` (`W += α (atanh(clip(u_plan,±0.99)) − Wφ) φᵀ`). Arbitration as in Daw, Niv &
  Dayan 2005: use `μ` when its recent imitation error < planner's predicted-score spread,
  else plan. Critic V (TD(λ) on the sparse cells, unchanged) is the planner's terminal
  value, weight `0.1 · gain`, where `gain` is learned by checking whether it improved
  realised valence (off if not).
- **Evidence**: Daw, Niv & Dayan 2005; Dyna (Sutton 1990). Untested here.
- **Risk**: a sparse-cell value is still too crude (as the hinge value was).
- **Collides with**: this is a merge; it does not live in the reinforcer root.

#### R3. Model-based actor gradient (cerebellum hands the gradient to the striatum)

- **Name and pitch**: Replace the slow trial-and-error estimate with the direction the
  body model says improves things, for a 10-100× stronger learning signal.
- **Fixes**: cartpole, arm, drone (alone: competence 0.22 → 0.4); this is the SVG(1)
  idea.
- **Mechanism**: with a forward model `ẑ' = z + Wφ(z,u)`, actor update
  `W_a += α (∂v̂/∂z' · ∂ẑ'/∂u) ⊙ (1 − μ²) φᵀ`, where `v̂` is the valence model or critic.
- **Evidence**: Heess et al. 2015 (stochastic value gradients); Nguyen & Widrow 1990
  (truck backer-upper, emulator networks).
- **Risk**: needs the planner's model; at that point it is the planner with a habit.
- **Collides with**: R2 (both shape the same actor; pick one target: R2 for imitation).

#### R4. Per-group adaptive step sizes (builder's idea 1; endorsed)

IDBD (Sutton 1992) per feature group (linear, |·|, cells, per motor). Fixes the
`linear_gain` fragility; gain ~ +0.05 overall in this root. Combines freely.

### Spiker

#### S1. Port the reinforcer's learner (innovation credit, bounded steps, sparse direct path)

- **Name and pitch**: Fix the learner first, otherwise the core can never be judged.
- **Fixes**: no-core control −0.17 → ≈ reinforcer level (+0.8 tracker); a fair test of
  the core.
- **Mechanism**: `wiggle = (a − clip(μ + ρ n_{t−1})) / σ`; ObGD step; σ 0.3 band-pass;
  readout sees `[direct channels, |x| features, core traces]`.
- **Evidence**: branch 2's measured sign fix.
- **Risk**: none for the control arm; the core part may still add nothing.
- **Collides with**: combines freely.

#### S2. Assembly readout and clustered wiring (cortical assemblies)

- **Name and pitch**: Read out groups of neurons rather than single noisy ones, and wire
  the network in clusters so that activity spreads within a group instead of dying.
- **Fixes**: replaces 500 noisy features by ~60 clean ones; expected to make the core
  equal to the direct path, and better only on `blink` if the clusters hold activity.
- **Mechanism**: 25 clusters of 16 E neurons, within-cluster weight ×3 (as in
  Litwin-Kumar & Doiron 2012); features = mean trace per cluster and per input group.
- **Evidence**: Litwin-Kumar & Doiron 2012 (clustered balanced networks give slow,
  switching assembly dynamics: a seconds-long memory).
- **Risk**: it changes the owner's wiring; homeostasis may undo clustering.
- **Collides with**: S3 uses the raw, unclustered chaos.

#### S3. [WILD] The spiking network as the planner's babble generator (songbird LMAN)

- **Name and pitch**: Use the living network not to think but to *vary*: its spikes
  become the exploration noise of the planner, structured and state-dependent, like the
  song-variability circuit of a young songbird.
- **Fixes**: possibly forager and quad exploration (correlated, body-scale wiggles);
  honestly expected: ±0.02.
- **Mechanism**: 4-8 readout directions of the core's cluster rates, high-passed,
  normalised to unit variance, replace `standard_normal` in the probe and MPPI noise.
  Dopamine-gated: STDP in the core only when δ > 0 (reinforce patterns that preceded
  good surprises).
- **Evidence**: Ölveczky, Andalman & Fee 2005 (LMAN drives song variability needed for
  learning). Applied to a planner: untested.
- **Risk**: noise from a 13-20 Hz network is too slow or too fast for a given body.
- **Collides with**: S2's clustering changes the noise statistics; P6 synergies shape the
  noise too (apply P6's V after).

---

## Part 3: verdict per brain

**Planner: continue. It is the trunk.** Its failures are now mostly explained by three
things: the stuck trap (E1), no belief state, and one overwritten model per body. All
three have concrete fixes from the round-1 families (G, I, D). The quad depends on it.

**Reinforcer: close as a root, merge two things.** What carries over: (1) the innovation
credit rule, as a law for any brain that explores with smooth noise; (2) the separate
critic on sparse cells, as the planner's beyond-horizon value and habit (R2), tried
once, with a measured gate that switches it off if it hurts. Its own lesson: a
perturbation learner at 50 Hz gets ~t = 2 per 3 minutes of evidence, too little for any
body that needs a posture-dependent controller.

**Spiker: close as a core, keep one experiment.** What was learned: the owner's network,
as configured, carries its input unmixed plus noise; dense noisy features stop a
three-factor rule; homeostasis halves the information in sustained inputs; and (my
addition) the spiker's own learner had the smooth-noise bias, so no measured result
says anything about spiking itself.

Is there any role in which a living spiking network earns its place? Honestly: as a
*memory of the recent past* for blink-like states (a seconds-long trace that a linear
readout cannot get from the current senses), or as a source of structured exploration
(S3). Nothing in the measurements so far shows either. **Cheapest experiment** (about
15 CPU-minutes, no learning loop needed): run the tracker with `blink`, actor replaced
by the expert plus 0.3 noise, log per tick (a) the current sense channels and their 1 s
traces, (b) the core's cluster-mean traces, (c) the true hidden offset. Fit ridge
regressions to the hidden offset during hidden ticks: senses+traces vs.
senses+traces+core. If the core adds less than 0.05 R² (frozen and living core both),
close it for good. If it adds ≥ 0.1, build S1 + S2 and test only `blink`.

---

## Part 4: senses and flight

### One brain, any port: a sensory front end per modality

The lesson to carry over from the planner: **anything upstream of an RLS model must not
change meaning**, or the model learned on it is silently wrong (running normaliser:
0.34 → 0.03). So the front end is mostly fixed, and the one learned part learns slowly
and is frozen in stages. Per port, by `modality` and `shape` (allowed: generic):

1. **Vector**: as now (raw, scale frozen at birth).
2. **Image** (`shape = (h, w, c)`), a fixed retina-to-colliculus stage, cost O(pixels):
   per channel `c`: total mass `m_c = Σ x`, centroid `(Σ x·i, Σ x·j)/m_c` relative to the
   centre, spread, and the location of the max (soft-argmax with τ = 0.1). That is 5
   numbers per channel whatever the resolution: 10 for the 9×9×2 retina, and the
   target's position is a centroid. Plus a "what" stage: 3 × 3 average pooling to a
   fixed 3 × 3 × c grid (18 numbers). Total ≤ 32 per image port. The quad's 3 × 8 lidar
   becomes centroid of nearness + max nearness + its bearing: the "where is the
   nearest wall" signal.
3. **Audio** (`shape = (mics, samples)`), a fixed cochlea: per microphone, a bank of 8
   band-pass filters (log-spaced, implemented as 2-pole IIR per band, carried across
   ticks), then log energy per band, low-passed at 50 ms. 4 × 8 = 32 numbers. The target
   pitch becomes "energy in band k at microphone m", and the direction is the difference
   between microphones, which the forward model (with `z⊗u`) and the hinge valence can
   use.
4. **Pretrained encoder** (future): the encoder replaces stage 2/3 and outputs an
   embedding `e ∈ R^D` (say 512). Then a fixed random projection to 32 dims (Johnson-
   Lindenstrauss: never drifts), scales frozen at birth. Online PCA (Sanger 1989) is
   tempting but drifts; if used, re-anchor: freeze PCA after 2 minutes and only replace
   it in a sleep phase (P5), refitting the slow models on the new basis from the buffer.

Each front end outputs ≤ 32 numbers, so the planner's cost grows with the number of
ports, not pixels. The brain still does not know what anything means: it only knows
"this is an image" and computes the same moments for any image. The step that *selects*
what matters is the valence and forward models' weights, as today; P2's per-channel
trust handles the decoy (a decoy channel is not predictable from own commands and gets
no valence weight).

Limitation: centroids assume something blob-like matters. For textures or many objects
this is wrong, and only the learned/pretrained path will do.

### Learning to fly the raw quadcopter from nothing

Facts from `lab/worlds/quad.py`: zero command = half thrust = 0.6 g, so the drone falls
1.3 m in ~0.8 s; hover is command ≈ −0.17 on all four rotors; full differential thrust
tilts it by 30° in ~0.2 s; valence while flying is 0.5·closeness(d,1) +
0.5·closeness(d,5) ≈ −0.5 far from the target, and −1 for a crash and for the second on
the floor. 20 minutes gives up to ~600 short flights.

What it needs, in the order it should learn it, and from which signal:

1. **Rotor → spin (gyro) and rotor → climb (flow z)**: linear in the commands (`MIX` is a
   constant matrix plus a 60 ms lag). Signal: the forward model's prediction error, on
   every flying tick, crash or not. ~200 ticks of babble = 4 flights. This needs no
   valence at all, which is why a model learner can fly and a trial-and-error learner
   cannot.
2. **Spin → tilt**: `d level/dt = −ω × level`, a product of two senses. The planner's
   `z⊗u` does not contain it and the builder found unbounded `z⊗z` explodes in
   rollouts. Needed: a small set of **bounded products** `clip(z_i z_j, ±1)` chosen by
   how much they explain the residual (score each candidate pair by the correlation of
   its product with the RLS residual over 10 s; keep the best 30; structural plasticity
   of granule synapses). ~1 minute.
3. **Floor and wall = crash**: the valence model learns that high `updown`/lidar
   nearness readings precede −1 (hinge basis on the image front end's "max nearness").
   First 10-20 crashes.
4. **Separate the floor second** from flight (P3): during the 50 ticks on the floor the
   commands do nothing, and a single model learns "rotors do nothing" from 50 % of its
   data. A context library (or at least: do not update the forward model while the
   prediction of "any change" is falsified by complete stillness) is essential.
5. **Stabilise before navigating**: P7 (stillness drive) and P6 (explore in synergy
   space: collective, roll, pitch, yaw). The planner's MPPI with a 0.5 s horizon is
   enough to keep it level once 1-2 are learned (MPPI flies quadrotors with known
   models; Williams et al. 2017 "Information theoretic MPC", real).
6. **Then the beacon**: closeness gives a gradient only within ~2 m; P1/P4 move it when
   it hovers far away and nothing improves.

Expected timeline if 1-5 work: first 3-s flight at 2-4 minutes, crashes/minute falling
from ~30 to < 3 by minute 15, reaching targets in open course by minute 30-60. If item 2
is missing, it will hover for ~1 s longer per attempt and never stabilise.

---

## Part 5: build plan (5 children)

| child | parent | improvements | should score if it works | close it if |
|---|---|---|---|---|
| **C1 planner-unstuck** | planner | P0 + P1 + P4 | `plug_motor` after_final ≥ 0.85 on all 3 seeds; arm final ≥ 0.45; forager ≥ 0.1; overall ≥ 0.39 | any seed still pinned at a wall > 60 s in tracker-family lives, or jerk ×2 with no score gain |
| **C2 planner-belief** | C1 | P2 | `state` ≥ 0.3, `lose_sensor` after ≥ 0, blink visible ≥ 0.8; overall ≥ 0.43 | blink hidden < 0.1 after 20 min |
| **C3 planner-library** | C1 | P3 + P5 (per context) | `memory` ≥ 0.5, `adaptation` ≥ 0.45 | `motor_flip` kept < 0.6 and `two_bodies` kept < 0.5 |
| **C4 planner-flight** | C1 (then C3) | P6 + P7 + bounded products + front ends (Part 4) + P8 | quad: median flight time ≥ 10 s by minute 20; see/hear ≥ 0.5 of tracker | no flight longer than 3 s after 20 minutes on 3 seeds |
| **C5 spiker-last-test** | spiker | S1, then the decoding experiment (Part 3), then S2 only if it passes | core adds ≥ 0.1 R² on hidden offset | core adds < 0.05 R²: close the branch |

C1 comes first because the two faults it fixes (the stuck trap and the posture-loving
valence model) are measured, cheap, and contaminate every other measurement (a pinned
seed makes any comparison noise). The reinforcer gets no child; R2 is tried inside C3 or
C4 only if the drone stays below 0.5.
