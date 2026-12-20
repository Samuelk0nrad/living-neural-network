# Branch 1: planner (learn a model of the body online, then plan with it)

Code: `lab/brains/planner.py`. Bench: `uv run -m lab.bench planner --jobs 9`.

## Idea

The brain learns, every tick and for its whole life, two small models: a forward model
that predicts how its senses will change given what it sends to the motors, and a
valence model that predicts how good the next moment will feel. Every tick it imagines
64 short command sequences, rolls each one out in the forward model, scores them by
the valence they predict, and sends the first command of the best ones. Motors the
model does not yet understand get extra random probes (babbling).

## What was built

Everything is NumPy, every model is linear in a fixed list of features, and every
model is fitted by recursive least squares (RLS) after every tick. Senses are used in
their own units (no normalisation, see Dead ends) and clipped to ±5.

**Notation.** `z` is all sense values laid out by `Plugboard` (unplugged slots are 0),
`d = z_t - z_{t-1}`, `u` all motor commands. A "channel" is one number of one port.

**Granule layer** (a fixed random expansion, cerebellum style). Each unit `k` reads
`fan = 4` channels of `[z, u]` with fixed random weights `w ~ N(0, 0.75²)` and bias
`b ~ U(-1, 1)` and outputs `g_k = clip(Σ w·v + b, -1, 1)` (a hard tanh; `np.tanh` was 20×
slower). Each new channel gets 20 units, each reading that channel plus three partners
drawn from the channels plugged in at that moment; channels that arrive together share
a budget of 200 units, so the forager (51 channels) gets 3 units per channel (153), the
tracker and cartpole 120, the arm and drone 200. Existing units never change.

**Forward model.** Predicts the change of the senses:

```
z_{t+1} - z_t ≈ W φ(z_t, d_t, u_t)
φ = [1, z, d, u, z⊗u (every sense times every command), g(z, u)]
```

(Tracker: 19 + 120 = 139 features; arm: 35 + 200 = 235.)

**Valence model.** Predicts the valence that arrives with the senses `z`:

```
v ≈ w · ψ(z),   ψ = [1, z, |z - c| for c in (-0.5, 0, 0.5)]
```

That is a piecewise-linear shape per channel ("hinge" basis), able to make a cone
(tracker, arm, drone: valence falls with distance to the target) or a bowl (cartpole).

**RLS** (shared by both models), for features `f`, target `y`:

```
k = P f / (λ + fᵀ P f)
e = y - W f, clipped to ±4·rms(e) (running per output, rate 0.01)
W ← W + e kᵀ
P ← (P - k fᵀ P) / λ, then each feature's variance capped at p0
```

`λ = 0.999` (memory ≈ 1000 ticks = 20 s), `p0 = 10`. The cap is applied as a
congruence `P ← D P D` with `D = diag(min(1, sqrt(p0 / P_ii)))`, so P stays positive
definite. Only the columns whose channels are all plugged in are updated or forgotten,
so the weights of an unplugged device stay as they were.

**Planner** (MPPI-style, 1 iteration per tick). Horizon `H = 25` ticks (0.5 s),
`K = 64` candidate plans:

- the previous plan shifted by one tick (the "mean"),
- the all-zero plan,
- 8 "wild" plans that hold one uniform-random command for the whole horizon,
- the rest: mean + 0.3 · Gaussian noise, piecewise constant in blocks of 5 ticks.

Each plan is rolled out (vectorised over the 64 plans) with the forward model and
scored `S = Σ_{k<H} 0.98^k · v̂(ẑ_{k+1})`. The new plan is the softmax-weighted average
`Σ w_i plan_i`, `w_i ∝ exp((S_i - max S) / T)` with an absolute temperature
`T = 0.05 · Σ_k 0.98^k · std(valence)` (std tracked with rate 0.001, starting at 1).
The first command of the new plan is sent.

**Exploration.** Probe noise on every command, per motor `j`:
`σ_j = 0.05 + 0.6 · sqrt(u_j)`, where `u_j = gᵀ P g / (p0 · gᵀ g)` and `g` is the
change of the forward model's features caused by moving motor `j` by one unit from the
current state. `u_j` is 1 at birth (or when a motor is plugged in) and shrinks as RLS
pins the motor's effect down, so babbling fades by itself; forgetting makes it grow
back if a motor is left unexercised.

**Plugs.** New ports get new slots, new feature columns (appended, nothing moves), new
granules and fresh P entries; an unplugged port's channels are 0 and its columns are
neither updated nor forgotten.

**Prediction for the bench.** `self.prediction = x + W φ(z, d, u)` with the command
actually sent.

**Optional, off by default:** a value function learned by TD on the valence basis and
added at the end of a plan (`value=1.0`). It made things worse (see Dead ends).

Cost in the final full run (shared, busy machine): 1.7–4.1 ms per tick for the
tracker, arm, drone and cartpole, 8.7–9.7 ms for the forager.

## Results

Final full suite (`uv run -m lab.bench planner --jobs 9`, 3 seeds, scale 1.0, 1432 s
on the shared machine; saved in `research/results/planner.json`):

```
planner   (seeds [0, 1, 2], scale 1.0)
  tracker      learn +0.95  final +0.98  [2.78 ms/tick, prediction +0.32]
  cartpole     learn +0.51  final +0.55  [1.73 ms/tick, prediction +0.07]
  drone        learn +0.37  final +0.38  [4.11 ms/tick, prediction +0.26]
  forager      learn -0.00  final +0.00  [8.73 ms/tick, prediction -0.00]
  arm          learn +0.36  final +0.22  [3.63 ms/tick, prediction +0.48]
  motor_flip   before +1.09  after +0.51  after_final +0.92  back +0.35  kept +0.37  [2.43 ms/tick, prediction +0.30]
  arm_flip     before +0.32  after +0.30  after_final +0.21  [2.65 ms/tick, prediction +0.50]
  rule_swap    before +0.00  after -0.01  after_final -0.04  [9.73 ms/tick, prediction -0.00]
  plug_sensor  before -0.57  after +0.54  gain +0.54  [1.79 ms/tick, prediction -0.01]
  lose_sensor  before +1.06  after -0.44  [2.72 ms/tick, prediction -0.01]
  plug_motor   before +1.08  after +0.55  after_final +0.52  [2.56 ms/tick, prediction +0.25]
  junk         final +1.07  [2.59 ms/tick, prediction +0.41]
  two_bodies   a_trained +0.54  a_back +0.38  a_kept +0.25  b_trained +0.26  b_back +0.10  b_kept +0.00  [5.28 ms/tick, prediction +0.44]
  blink        visible -0.45  hidden -0.47  [2.26 ms/tick, prediction +0.01]
  competence 0.43  speed 0.44  adaptation 0.27  plug 0.51  memory 0.20  state 0.00  overall 0.31
```

| score | value |
|---|---|
| competence | 0.43 |
| speed | 0.44 |
| adaptation | 0.27 |
| plug | 0.51 |
| memory | 0.20 |
| state | 0.00 |
| **overall** | **0.31** |

The code in `lab/brains/planner.py` was tidied after this run (unused valence-basis
options removed); a check on three lives (tracker, plug_sensor, two_bodies, scale
0.03) gave bit-identical valence traces for the run's code and the final code.

Learning curves (performance per 10 s bin, every 12th bin = every 2 minutes, mean of 3
seeds), from the same run:

```
tracker      0.03 0.91 1.08 0.92 1.08 1.06 0.55 1.09 0.56 1.07
cartpole     0.10 0.37 0.46 0.72 0.59 0.32 0.58 0.59 0.47 0.61
drone        0.11 0.12 0.52 0.68 0.47 0.04 0.67 0.62 0.34 0.38
arm          0.93 0.57 0.43 0.53 -0.09 0.54 0.85 0.05 0.09 -0.02
forager      0.00 everywhere (it never ate and never bumped)
lose_sensor  -0.05 0.90 1.05 1.11 1.08 | camera dies: -0.12 -0.44 -0.45 -0.44 -0.45
plug_sensor  -0.46 -0.55 -0.54 -0.59 -0.56 | camera plugged: -0.41 0.07 0.58 0.52 0.56
plug_motor   0.63 0.49 0.66 1.57 1.12 | second thruster plugged: 0.89 0.56 0.57 0.57 0.55
blink        -0.32 -0.50 -0.26 -0.50 -0.46 0.03 -0.51 -0.51 0.10 -0.51
```

## What worked and what did not

All comparisons below are from `--scale 0.25` (5 simulated minutes), 3 seeds, on
tracker / arm / drone / cartpole, unless stated otherwise. The run-to-run noise is
large: a single world moves by ±0.1–0.2 between configurations that should not matter,
so only differences in the mean of the four worlds, or very large single-world
changes, are worth anything. "Mean" is the bench's competence over those four worlds
(each clipped to [0, 1] first).

1. **The planner itself works once the models are right.** Test: the expert (plus
   0.3 noise) drives the body for 2 minutes while the models learn, then the planner
   takes over. Tracker: the planner holds a valence of 0.60–0.85 per 10 s window
   (the noisy expert got 0.71–0.87). Cartpole (with the square valence basis): 0.24
   rising to 0.92. So the failures are almost all about *learning from the brain's own
   early behaviour*, not about the search.

2. **No normalisation of the senses.** A running normaliser (`plugs.Scaler`, which
   adapts with rate 1/count early on) made every model learned in the first seconds
   silently wrong as the statistics moved. Four-world mean: `Scaler` (rate 1e-4) about
   0.03; my own slow normaliser starting at mean 0 and spread 1, rate 1e-3: 0.03, 1e-4:
   0.25, 1e-5: 0.30; no normalisation: 0.34. All bodies here deliver numbers of order 1, so
   raw units are fine; a robot with sensors in millimetres would need a one-off scale
   estimate (see Next ideas).

3. **An absolute temperature (and a prior that valence is of order 1).** With a
   temperature relative to the spread of the plan scores (first version), or tied to a
   valence-spread estimate that started at 0 (second version), the planner picked the
   "best" plan decisively even when the valence model knew nothing, so the puck went
   bang-bang into the walls within 2 s and stayed there. Tracing the first 300 ticks
   of the second version showed this directly (commands ±1 from tick 100, puck at the
   wall by tick 120, valence -1.00 for the next minute). I fixed it in the same step
   as the normaliser (2), so its gain is not measured on its own.

4. **The valence basis decides which worlds work.** Raw units, no granules:

   | basis | tracker | arm | drone | cartpole | mean |
   |---|---|---|---|---|---|
   | square `z, z²` | 0.68 | 0.25 | 0.00 | 0.45 | 0.34 |
   | abs `z, |z|` | 1.04 | 0.57 | 0.24 | -0.39 | 0.45 |
   | both | 0.88 | 0.30 | 0.10 | 0.28 | 0.39 |
   | hinge (kept) | 0.89 | 0.21 | 0.16 | 0.26 | 0.38 (after the RLS change in 6) |

   Cones are right for "be at the target" (closeness falls like distance near the
   target and saturates far away; a bowl fitted to that is pulled flat by the far,
   saturated points). The cone fails on the cartpole even with expert-trained models
   (valence -0.58 against +0.24–0.92 with squares). The hinge basis can make either
   shape and was the best compromise.

5. **Granule layer in the forward model.** Offline study (online RLS on 15 000 ticks of
   expert+noise and random commands; skill of a 25-tick open-loop rollout against "nothing
   changes", excluding the 5 % of windows with resets or target jumps):

   | features | arm | drone | cartpole | tracker |
   |---|---|---|---|---|
   | linear `[1, z, d, u]` | 0.52 | 0.23 | -0.05 | 0.75 |
   | + `z⊗u` | 0.81 | 0.35 | 0.29 | 0.74 |
   | + `z⊗u` + `z⊗z` | 0.85 | 0.17 | -17.3 | 0.73 |
   | + `z⊗u` + 200 granules | **0.88** | **0.43** | **0.54** | 0.77 |

   Sense×command products are the big step for the arm; pairwise sense products
   predict one step well but explode in rollouts; bounded granules are the best and
   stay stable. In closed loop: four-world mean 0.38 → 0.40 with tanh granules (at 5–10
   ms/tick), 0.52 with hard-tanh granules (1.3–3 ms/tick).

6. **Motor uncertainty from the predicted effect, not the weight variance.** The first
   babble measure (the P diagonal of the motor's own feature) stayed at its maximum on
   the cartpole forever, because `cos(angle) ≈ 1` makes the features `u` and
   `cos·u` collinear (babble still 0.27–0.57 two minutes into the expert-teaching
   test). Measuring `gᵀ P g` for the actual effect of a unit motor change fixed that:
   at the end of the full-suite cartpole life the babble level is 0.07.

## Dead ends

- **Running normalisation** (see 2): four-world mean 0.03–0.30 against 0.34 with
  raw senses.
- **Temperature relative to the score spread**: drove the body into walls (see 3).
- **Cone-only or soft-cone valence** (`sqrt(z² + 0.1)`): soft cone 0.13 mean, cone
  -0.39 on the cartpole.
- **Pairwise sense products in the forward model**: 25-step rollouts blow up
  (cartpole skill -17).
- **`np.tanh` granules**: same quality, 5–10 ms/tick; hard tanh is 20× cheaper.
- **Value function as terminal cost** (TD(0) by RLS on the hinge basis, γ = 0.98,
  weight 1): four-world mean 0.52 → 0.34 (tracker 0.88 → 0.48, cartpole 0.45 → 0.18,
  drone 0.31 → 0.36). The bootstrapped value on a per-channel basis is too crude and
  its errors dominate the plan score (it is ~50× a single tick's valence).
- **Trace-limited forgetting** in RLS (forget only while trace(P) < p0·n) was
  replaced by the per-feature cap, on the argument that one unexcited direction could
  soak up the whole trace and stop forgetting everywhere. That argument was not tested
  on its own: it went in together with the new babble measure (6), and across that
  change the square basis went from 0.34 to 0.18 (hinge: 0.38 after). So this change
  is unproven and may have cost something.

## Weak spots and why

- **Tracker (and junk, motor_flip before the flip, plug_motor before the plug):
  solved.** 0.98 final, above the expert, reached within the first 2 minutes. The
  curve has dips to ~0.55 (in a 3-seed mean). I did not trace them; the likely cause
  is the wall trap seen in the early versions: at a wall the thrust has no effect on
  the speed, so the forward model learns nonsense there and the plan that would leave
  the wall looks no better than staying.
- **Arm: gets worse with age** (0.93 in the first 10 s, ~0.5 after a few minutes,
  ~0 at the end; final 0.22 < learn 0.36; `arm_flip` before = 0.32 shows the same).
  The early success comes from a model fitted to the few configurations seen so
  far. I did not have time to find the cause; the suspects, in order: the joints'
  end stops (speed is zeroed at a limit, a hard nonlinearity like the tracker's
  walls, and the planner happily pushes into them because the model says the hand
  will keep moving), and slow drift of the RLS weights in directions the data no
  longer pins down. A run with the end-stop ticks excluded from learning would
  separate the two.
- **Cartpole: 0.55.** The 0.5 s horizon is about two time constants of the falling
  pole (≈0.26 s), so there is little margin, and the forward model is the weak link
  (25-tick rollout skill 0.54 offline, against 0.88 for the arm). The frozen second on the floor and the teleport back up are learned as
  "nothing moves" and as a clipped outlier respectively.
- **Drone: 0.38.** Targets are up to ~3 m away and the valence (`closeness` with
  scale 0.7) is flat beyond ~1.5 m, so a 0.5 s plan sees no difference between
  plans and drifts; the best 10 s bins reach 0.6–0.7, presumably the stretches where
  the target is close. The value
  beyond the horizon that should fix this hurt in my version (see Dead ends).
- **Forager and rule_swap: 0.00 (it never ate and never bumped in 20 or 40 minutes).**
  The valence model only ever saw 0, so every plan scores the same; the probes are
  white noise around a standstill, which moves a two-wheeled body almost nowhere.
  There is no drive to explore (curiosity), and even if it ate, eating is visible in
  the senses *before* the valence arrives (the item vanishes that very tick), which
  a valence model on the next senses cannot attribute. It is also the slowest world
  (8.7 ms/tick, 153 granules and 49 predicted pixels).
- **Sonar only (plug_sensor before = -0.57, lose_sensor after = -0.44): worse than
  doing nothing.** The sonar reports 5× a second with noise σ = 0.3 (the closeness
  scale is 0.5). My reading, not traced: a forward model on the raw reading should
  learn that thrust changes the sonar by about a tenth of its real effect (the reading
  changes on 1 tick in 10), and a valence model on a noisy reading is weak, so the
  planner chases noise. After the camera dies the camera reads a constant 0, which the old
  valence model reads as "on target", and nothing pulls the planner back. The camera
  itself is picked up well: plug_sensor goes from -0.56 before the plug to 0.07 two
  minutes and 0.58 four minutes after it.
- **Blink: below zero even while the target is visible (-0.45).** While hidden, the
  camera reads 0 (offset 0 and visibility flag 0), which the valence model has learned
  means "on target", and the forward model sees jumps to and from 0 that it cannot
  predict. Without an inner estimate of where the target is there is nothing to act
  on while it is hidden, and the corrupted models hurt the visible time too.
- **Flips: adapts, slowly.** motor_flip: -0.29 in the first 10 s after the flip,
  0.57 averaged over the 10 minutes, 0.92 in the last 3. One set of weights with a
  20 s memory must be overwritten; the ±4·rms error clip, useful against resets,
  also slows that down. `kept` = 0.37 and the second shock is as deep as the first
  (-0.25): nothing of the first wiring is remembered beyond what forgetting has not
  yet erased.
- **two_bodies: partial memory.** The tracker comes back at 0.38 after 0.54 trained
  (kept 0.25): its columns are untouched while the arm is active, but the shared bias
  and the valence model's bias are overwritten. The arm (b) trains only to 0.26 in 10
  minutes and returns at 0.10.
- **plug_motor: 0.52 after the second thruster arrives.** The curve is 0.89 in the
  first 10 s after the plug and then ~0.55 from two minutes on, flat for the rest of
  the life: the new motor is used, but the brain does not get better at it. I did
  not trace why; a guess is that the new motor's babble fades within seconds (its
  `unsure` drops as soon as P shrinks) and the plan then moves along the new axis
  mostly through the MPPI noise.

## Next ideas

Ranked by how much of the score I expect them to move. All stay inside the
"model + planner" root.

1. **A belief state instead of raw senses** (fixes `blink`, the sonar half of
   `plug_sensor` / `lose_sensor`). Keep an estimate `ẑ` that is carried forward by the
   forward model every tick and pulled towards the senses by a gain that the brain
   learns per channel (large where the senses usually agree with the prediction,
   small where they do not: a sonar that only updates 5× a second with 0.3 noise, a
   camera that reads 0 while the target is hidden). Plan from `ẑ`. This is the
   Kalman-filter half of a model-based controller, and the planner has none today.
2. **Adaptive forgetting** (fixes the speed of `motor_flip` / `arm_flip`). Lower `λ`
   for a few seconds when the forward model's error jumps well above its running
   level ("variable forgetting factor RLS"), and relax the ±4·rms error clip at the
   same time, because the clip also slows re-learning after a real change.
3. **A value that helps.** The TD value on the per-channel hinge basis hurt. Try it
   on the granule features with a smaller weight (0.1–0.3) and only once its TD
   error has settled, or plan further with a coarser imagined time step (5 ticks
   per step, so 25 steps = 2.5 s) for the drone's distant targets.
4. **Forager: valence of events, not states.** Eating shows up in the senses *before*
   the valence (the item vanishes the tick it is eaten). Predict valence from
   `[ψ(z_t), z_t⊗u_t]` (what I saw and what I did) instead of `ψ(z_{t+1})`, and add an
   optimism bonus for actions whose valence is uncertain so the creature drives at
   things it has not tasted yet.
5. **CEM/MPPI with 2–3 refinement iterations**, and a candidate that follows the
   valence gradient through the model, for sharper plans on the arm and drone.
6. **Per-port scale fixed once at birth** (median absolute value over the first
   seconds of a port's life, then frozen), so the brain is not limited to bodies whose
   numbers are of order 1, without the drift that sank the running normaliser.

Noted for the later branches (deliberately not built here): `two_bodies` and
`motor_flip` "kept" are exactly what a library of forward models switched by
prediction error would fix (one model per body/wiring instead of overwriting);
`motor_flip` adaptation would also gain from motor tagging; the early-life wall trap
of the first version would be softened by replaying the first seconds.
